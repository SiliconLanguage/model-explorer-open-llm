"""
capacity_tester.py
==================
Benchmarking script that measures Throughput (tokens-per-second, TPS) and
Time-To-First-Token (TTFT) latency for a running vLLM-compatible OpenAI
endpoint across different hardware backends.

Usage
-----
    python src/capacity_tester.py --config configs/local_vllm_config.yaml
    python src/capacity_tester.py --config configs/aws_distributed_config.yaml \\
        --base-url http://<node>:8000 --concurrency 32 --num-requests 200

The script sends a configurable number of chat-completion requests at a
given concurrency level, records per-request latency metrics, and prints a
summary table.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class RequestResult:
    """Holds timing information for a single inference request."""

    request_id: int
    prompt_tokens: int
    completion_tokens: int
    ttft_seconds: float        # Time to first token
    total_seconds: float       # End-to-end latency
    success: bool
    error: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def generation_tps(self) -> float:
        """Completion tokens per second (generation throughput)."""
        elapsed = self.total_seconds - self.ttft_seconds
        if elapsed <= 0 or self.completion_tokens == 0:
            return 0.0
        return self.completion_tokens / elapsed


@dataclass
class BenchmarkSummary:
    """Aggregated statistics for a completed benchmark run."""

    total_requests: int
    successful_requests: int
    failed_requests: int
    total_elapsed_seconds: float
    prompt_tokens_total: int
    completion_tokens_total: int

    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float

    e2e_p50_ms: float
    e2e_p95_ms: float
    e2e_p99_ms: float

    throughput_rps: float          # Requests per second
    throughput_tps: float          # Output tokens per second (system-level)

    results: list[RequestResult] = field(default_factory=list)

    def print(self) -> None:
        sep = "=" * 64
        print(sep)
        print("  LLM Capacity Benchmark Results")
        print(sep)
        print(f"  Total requests      : {self.total_requests}")
        print(f"  Successful          : {self.successful_requests}")
        print(f"  Failed              : {self.failed_requests}")
        print(f"  Wall-clock time     : {self.total_elapsed_seconds:.2f} s")
        print(f"  Throughput (req/s)  : {self.throughput_rps:.2f}")
        print(f"  Throughput (tok/s)  : {self.throughput_tps:.1f}")
        print(f"  Prompt tokens total : {self.prompt_tokens_total}")
        print(f"  Completion tok total: {self.completion_tokens_total}")
        print(sep)
        print("  TTFT latency")
        print(f"    p50  : {self.ttft_p50_ms:.1f} ms")
        print(f"    p95  : {self.ttft_p95_ms:.1f} ms")
        print(f"    p99  : {self.ttft_p99_ms:.1f} ms")
        print(sep)
        print("  End-to-end latency")
        print(f"    p50  : {self.e2e_p50_ms:.1f} ms")
        print(f"    p95  : {self.e2e_p95_ms:.1f} ms")
        print(f"    p99  : {self.e2e_p99_ms:.1f} ms")
        print(sep)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "total_elapsed_seconds": round(self.total_elapsed_seconds, 3),
            "throughput_rps": round(self.throughput_rps, 3),
            "throughput_tps": round(self.throughput_tps, 1),
            "ttft_p50_ms": round(self.ttft_p50_ms, 1),
            "ttft_p95_ms": round(self.ttft_p95_ms, 1),
            "ttft_p99_ms": round(self.ttft_p99_ms, 1),
            "e2e_p50_ms": round(self.e2e_p50_ms, 1),
            "e2e_p95_ms": round(self.e2e_p95_ms, 1),
            "e2e_p99_ms": round(self.e2e_p99_ms, 1),
        }


# ---------------------------------------------------------------------------
# Default prompts
# ---------------------------------------------------------------------------

DEFAULT_PROMPTS: list[str] = [
    "Explain the difference between transformer attention and linear attention.",
    "What are the key trade-offs between FP8 and FP16 quantisation for LLM inference?",
    "Describe how paged attention improves GPU memory efficiency in vLLM.",
    "Summarise the main architectural differences between Llama 3 and GPT-4.",
    "How does speculative decoding reduce time-to-first-token latency?",
]


# ---------------------------------------------------------------------------
# HTTP streaming helpers
# ---------------------------------------------------------------------------


async def _send_streaming_request(
    client: httpx.AsyncClient,
    base_url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    request_id: int,
    timeout: float,
) -> RequestResult:
    """Send a single streaming chat-completion request and record timing."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    # payload = {
    #     "model": model_name,
    #     "messages": [{"role": "user", "content": prompt}],
    #     "max_tokens": max_tokens,
    #     "temperature": temperature,
    #     "stream": True,
    # }

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True}  # Enforces token counting on the stream
    }

    t_start = time.perf_counter()
    ttft: float | None = None
    completion_tokens = 0
    prompt_tokens = 0

    try:
        async with client.stream(
            "POST",
            url,
            json=payload,
            timeout=timeout,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                # Record TTFT on first content chunk.
                choices = chunk.get("choices", [])
                if ttft is None and choices:
                    delta = choices[0].get("delta", {})
                    if delta.get("content"):
                        ttft = time.perf_counter() - t_start

                # Accumulate usage if provided in final chunk
                usage = chunk.get("usage")
                if usage:
                    prompt_tokens = usage.get("prompt_tokens", 0)
                    completion_tokens = usage.get("completion_tokens", 0)

        t_end = time.perf_counter()
        return RequestResult(
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_seconds=ttft if ttft is not None else (t_end - t_start),
            total_seconds=t_end - t_start,
            success=True,
        )

    except Exception as exc:  # noqa: BLE001
        t_end = time.perf_counter()
        return RequestResult(
            request_id=request_id,
            prompt_tokens=0,
            completion_tokens=0,
            ttft_seconds=t_end - t_start,
            total_seconds=t_end - t_start,
            success=False,
            error=str(exc),
        )


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


async def run_benchmark(
    base_url: str,
    model_name: str,
    prompts: list[str],
    num_requests: int,
    concurrency: int,
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> BenchmarkSummary:
    """Dispatch *num_requests* requests at *concurrency* and collect results."""
    semaphore = asyncio.Semaphore(concurrency)
    results: list[RequestResult] = []

    async def bounded_request(rid: int) -> RequestResult:
        prompt = prompts[rid % len(prompts)]
        async with semaphore:
            async with httpx.AsyncClient() as client:
                return await _send_streaming_request(
                    client=client,
                    base_url=base_url,
                    model_name=model_name,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    request_id=rid,
                    timeout=timeout,
                )

    wall_start = time.perf_counter()
    tasks = [asyncio.create_task(bounded_request(i)) for i in range(num_requests)]
    for coro in asyncio.as_completed(tasks):
        result = await coro
        results.append(result)
        status = "OK" if result.success else f"ERR({result.error[:40]})"
        print(
            f"  req {result.request_id:>4d} | ttft={result.ttft_seconds * 1000:6.1f} ms"
            f" | e2e={result.total_seconds * 1000:7.1f} ms | {status}"
        )
    wall_elapsed = time.perf_counter() - wall_start

    successful = [r for r in results if r.success]
    failed = [r for r in results if not r.success]

    def _percentile(data: list[float], pct: float) -> float:
        if not data:
            return 0.0
        sorted_data = sorted(data)
        idx = max(0, int(len(sorted_data) * pct / 100) - 1)
        return sorted_data[idx]

    ttfts_ms = [r.ttft_seconds * 1000 for r in successful]
    e2es_ms = [r.total_seconds * 1000 for r in successful]

    completion_tokens_total = sum(r.completion_tokens for r in successful)

    return BenchmarkSummary(
        total_requests=num_requests,
        successful_requests=len(successful),
        failed_requests=len(failed),
        total_elapsed_seconds=wall_elapsed,
        prompt_tokens_total=sum(r.prompt_tokens for r in successful),
        completion_tokens_total=completion_tokens_total,
        ttft_p50_ms=_percentile(ttfts_ms, 50),
        ttft_p95_ms=_percentile(ttfts_ms, 95),
        ttft_p99_ms=_percentile(ttfts_ms, 99),
        e2e_p50_ms=_percentile(e2es_ms, 50),
        e2e_p95_ms=_percentile(e2es_ms, 95),
        e2e_p99_ms=_percentile(e2es_ms, 99),
        throughput_rps=len(successful) / wall_elapsed if wall_elapsed > 0 else 0.0,
        throughput_tps=completion_tokens_total / wall_elapsed if wall_elapsed > 0 else 0.0,
        results=results,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open() as fh:
        return yaml.safe_load(fh) or {}


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark TPS and TTFT of a vLLM-compatible endpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a YAML config file (local_vllm_config.yaml or aws_distributed_config.yaml).",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Base URL of the vLLM OpenAI-compatible API.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name to pass in the API request. Defaults to config value.",
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=50,
        help="Total number of requests to send.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Maximum number of in-flight requests.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum completion tokens per request. Defaults to config value.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature. Defaults to config value.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request timeout in seconds.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="If provided, write the summary as JSON to this path.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    config: dict[str, Any] = {}
    if args.config:
        config = _load_config(args.config)

    model_cfg = config.get("model", {})
    config_model_name: str | None = None
    if isinstance(model_cfg, dict):
        # Support both config schemas used in this repo:
        # - local_vllm_config.yaml: model.model
        # - aws_distributed_config.yaml: model.name
        config_model_name = model_cfg.get("name") or model_cfg.get("model")
    elif isinstance(model_cfg, str):
        config_model_name = model_cfg

    model_name: str = (
        args.model
        or config_model_name
        or "meta-llama/Llama-3.2-3B-Instruct"
    )
    quantization: str = config.get("quantization", {}).get("method", "auto")
    max_tokens: int = (
        args.max_tokens
        if args.max_tokens is not None
        else config.get("sampling", {}).get("max_tokens", 256)
    )
    temperature: float = (
        args.temperature
        if args.temperature is not None
        else config.get("sampling", {}).get("temperature", 0.7)
    )

    print(f"\n  Model      : {model_name}")
    print(f"  Endpoint   : {args.base_url}")
    print(f"  Quant      : {quantization}")
    print(f"  Requests   : {args.num_requests}  (concurrency={args.concurrency})")
    print(f"  Max tokens : {max_tokens}")
    print(f"  Temperature: {temperature}\n")

    summary = asyncio.run(
        run_benchmark(
            base_url=args.base_url,
            model_name=model_name,
            prompts=DEFAULT_PROMPTS,
            num_requests=args.num_requests,
            concurrency=args.concurrency,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=args.timeout,
        )
    )

    summary.print()

    if args.output_json:
        args.output_json.write_text(json.dumps(summary.to_dict(), indent=2))
        print(f"\n  Results written to {args.output_json}")

    return 0 if summary.failed_requests == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
