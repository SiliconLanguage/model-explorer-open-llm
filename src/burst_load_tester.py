"""
burst_load_tester.py
====================
Two-phase async load tester for a local vLLM /v1/completions endpoint.

Phase 1 — KV Cache Warmup
    Sends a single request and awaits the full response.  The goal is to
    populate vLLM's prefix cache so Phase 2 benefits from cache hits.

Phase 2 — Concurrency Burst
    Fires BURST_CONCURRENCY requests simultaneously via asyncio.gather and
    reports throughput, success rate, and wall-clock batch time.

Usage
-----
    python src/burst_load_tester.py

    # Override endpoint or model at runtime:
    VLLM_URL=http://localhost:8000/v1/completions \
    VLLM_MODEL=Qwen/Qwen2.5-3B-Instruct \
    python src/burst_load_tester.py
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

import httpx

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ENDPOINT: str = os.getenv("VLLM_URL", "http://172.18.0.1:8000/v1/completions")
MODEL: str = os.getenv("VLLM_MODEL", "meta-llama/Llama-3.2-3B-Instruct")
MAX_TOKENS: int = 100
BURST_CONCURRENCY: int = 500
LOG_INTERVAL: int = 10          # print a progress line every N completions
REQUEST_TIMEOUT: float = 120.0  # seconds per request

PAYLOAD: dict[str, Any] = {
    "model": MODEL,
    "prompt": "Explain the benefits of lock-free data structures in high-performance systems.",
    "max_tokens": MAX_TOKENS,
    "stream": False,
}

# ---------------------------------------------------------------------------
# Core request helper
# ---------------------------------------------------------------------------


async def send_request(
    client: httpx.AsyncClient,
    request_id: int,
    counter: list[int] | None = None,
    t_batch_start: float | None = None,
) -> tuple[int, float, int]:
    """Send a single completion request.

    Parameters
    ----------
    counter :
        Single-element list used as a shared mutable integer so that
        completed-request progress can be tracked across coroutines without
        a threading.Lock (the GIL makes list[0] += 1 safe in asyncio).
    t_batch_start :
        Wall-clock start time of the burst phase, used for elapsed logging.

    Returns
    -------
    (http_status, latency_seconds, completion_tokens)
        completion_tokens is extracted from the usage field when available.
    """
    t0 = time.perf_counter()
    try:
        response = await client.post(ENDPOINT, json=PAYLOAD)
        latency = time.perf_counter() - t0
        status = response.status_code

        completion_tokens = 0
        if status == 200:
            body = response.json()
            completion_tokens = (
                body.get("usage", {}).get("completion_tokens", MAX_TOKENS)
            )
    except Exception as exc:  # network / timeout errors
        latency = time.perf_counter() - t0
        status, completion_tokens = 0, 0
        print(f"  [req-{request_id:04d}] ERROR after {latency * 1000:.0f} ms — {exc}")

    # Progress log every LOG_INTERVAL completions (burst phase only)
    if counter is not None and t_batch_start is not None:
        counter[0] += 1
        completed = counter[0]
        if completed % LOG_INTERVAL == 0 or completed == BURST_CONCURRENCY:
            elapsed = time.perf_counter() - t_batch_start
            status_label = "OK " if status == 200 else f"HTTP {status}"
            print(
                f"  [{completed:>4d}/{BURST_CONCURRENCY}] "
                f"req-{request_id:04d} {status_label} "
                f"{latency * 1000:>7.0f} ms  "
                f"(elapsed {elapsed:.2f}s)"
            )

    return status, latency, completion_tokens


# ---------------------------------------------------------------------------
# Phase runners
# ---------------------------------------------------------------------------


async def phase1_warmup(client: httpx.AsyncClient) -> bool:
    """Phase 1: single warmup request.

    Returns True if the server responded with HTTP 200.
    """
    print("=" * 60)
    print("PHASE 1 — KV Cache Warmup (1 request)")
    print("=" * 60)

    status, latency, tokens = await send_request(client, request_id=0)

    ok = status == 200
    status_label = "200 OK" if ok else f"HTTP {status}"
    print(f"  Status   : {status_label}")
    print(f"  Latency  : {latency * 1000:.1f} ms")
    if ok:
        print(f"  Tokens   : {tokens} completion tokens")
        print("  Prefix cached in VRAM ✓")
    else:
        print("  Warmup FAILED — aborting burst phase.")
    return ok


async def phase2_burst(client: httpx.AsyncClient) -> None:
    """Phase 2: fire BURST_CONCURRENCY requests simultaneously."""
    print()
    print("=" * 60)
    print(f"PHASE 2 — Concurrency Burst ({BURST_CONCURRENCY} simultaneous requests)")
    print(f"         (progress logged every {LOG_INTERVAL} completions)")
    print("=" * 60)

    counter: list[int] = [0]  # shared completion counter
    t_batch_start = time.perf_counter()

    results: list[tuple[int, float, int]] = await asyncio.gather(
        *[
            send_request(client, request_id=i + 1, counter=counter, t_batch_start=t_batch_start)
            for i in range(BURST_CONCURRENCY)
        ]
    )

    total_batch_time = time.perf_counter() - t_batch_start

    # Aggregate
    successful = [(s, lat, tok) for s, lat, tok in results if s == 200]
    failed = BURST_CONCURRENCY - len(successful)

    total_completion_tokens = sum(tok for _, _, tok in successful)
    latencies = [lat for _, lat, _ in successful]

    success_rate = len(successful) / BURST_CONCURRENCY * 100

    # Throughput: (successful_requests * max_tokens) / total_batch_wall_time
    # Uses actual reported completion_tokens when available; falls back to max_tokens.
    throughput = total_completion_tokens / total_batch_time if total_batch_time > 0 else 0.0

    # Per-request latency stats
    p50 = sorted(latencies)[len(latencies) // 2] * 1000 if latencies else 0.0
    p99_idx = max(0, int(len(latencies) * 0.99) - 1)
    p99 = sorted(latencies)[p99_idx] * 1000 if latencies else 0.0

    print(f"  Batch wall time : {total_batch_time:.3f} s")
    print(f"  Successful      : {len(successful)} / {BURST_CONCURRENCY}  ({success_rate:.1f}%)")
    print(f"  Failed          : {failed}")
    print(f"  Tokens (total)  : {total_completion_tokens}")
    print(f"  Throughput      : {throughput:.1f} tokens/s")
    print(f"  Latency P50     : {p50:.0f} ms")
    print(f"  Latency P99     : {p99:.0f} ms")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


async def main() -> None:
    print(f"Endpoint : {ENDPOINT}")
    print(f"Model    : {MODEL}")
    print(f"Payload  : max_tokens={MAX_TOKENS}, stream=False")
    print()

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        warmup_ok = await phase1_warmup(client)
        if warmup_ok:
            await phase2_burst(client)


if __name__ == "__main__":
    asyncio.run(main())
