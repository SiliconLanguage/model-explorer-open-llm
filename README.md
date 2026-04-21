# model-explorer-open-llm

A hybrid testbed for evaluating top open-source LLMs (such as GPT-OSS-20B and Llama 3.3) on local consumer GPUs, cloud GPUs, and AWS Inferentia2/Trainium instances. The project focuses on vLLM optimization, capacity management, kernel bypass, hardware-software co-design, and the supporting storage and networking infrastructure (NCCL, RDMA, AWS SRD (EFA), NVMe-oF, DPDK, SPDK).

---

## Objectives

- **Throughput & latency benchmarking** – measure tokens-per-second (TPS) and time-to-first-token (TTFT) across hardware backends.
- **Memory efficiency** – evaluate FP8 KV-caching and MXFP4 weight quantization within 12 GB VRAM budgets.
- **Distributed inference** – validate multi-node deployments on AWS Trainium (TRN1) and Inferentia2 (INF2) using vLLM's tensor-parallel engine.
- **Custom kernels** – experiment with zero-copy, lock-free Triton attention kernels for kernel-bypass workloads.
- **Infrastructure-as-code** – provision cloud resources repeatably via Terraform and configure high-speed networking (RoCE v2, NVMeoF).

---

## Repository Structure

```
model-explorer-open-llm/
├── README.md
├── requirements.txt
├── start_vllm_server.sh              # Config-driven vLLM server launcher
├── configs/
│   ├── local_vllm_config.yaml        # 12 GB VRAM local inference settings
│   └── aws_distributed_config.yaml   # Multi-node AWS deployment settings
├── src/
│   ├── capacity_tester.py            # TPS / TTFT benchmarking script
│   ├── burst_load_tester.py          # Two-phase async burst load tester
│   └── memory_manager.py             # VRAM allocation & resource isolation
├── kernels/
│   └── custom_attention.py           # Triton zero-copy attention kernel
├── infrastructure/
│   ├── aws_trn1_provisioning.tf      # Terraform – TRN1 / INF2 instances
│   ├── network_setup.sh              # RoCE v2 & NVMeoF initialisation
│   └── local/
│       └── kind-config.yaml          # Kind cluster definition (local K8s)
├── scripts/
│   ├── setup_local_env.sh            # Bootstrap local Kind + Prometheus stack
│   └── teardown_local_env.sh         # Clean teardown of local cluster
├── tests/
│   └── verify_control_plane.sh       # Automated health check for local stack
├── docs/
│   ├── engineering-design-document.md  # Full system architecture & EDD
│   └── local_kubernetes.md           # Local K8s runbook (this guide)
└── docker/
    └── Dockerfile.distributed        # Distributed-inference Docker image
```

---

## Environment Setup

### Prerequisites

| Requirement | Version |
|---|---|
| Python | ≥ 3.10 |
| CUDA Toolkit | ≥ 12.1 (local GPU) |
| Docker | ≥ 24.0 |
| Terraform | ≥ 1.6 (AWS deployments) |
| AWS CLI | ≥ 2.x (AWS deployments) |

## Local Execution (Consumer GPU, 12 GB VRAM Budget)

Due to memory constraints, the `gpt-oss-20b` model (~13.7 GiB footprint) is reserved for the AWS cloud pipeline. For local development, testing FP8 KV-caching, and validating metrics on consumer hardware, this testbed defaults to `Qwen/Qwen2.5-3B-Instruct`.

```bash
# 1. Create and activate a clean virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install base dependencies
pip install -r requirements-local.txt

# 3. Install the custom vLLM build with MXFP4 / native Triton kernels
uv pip install --pre vllm==0.10.1+gptoss \
    --extra-index-url [https://wheels.vllm.ai/gpt-oss/](https://wheels.vllm.ai/gpt-oss/) \
    --extra-index-url [https://download.pytorch.org/whl/nightly/cu128](https://download.pytorch.org/whl/nightly/cu128) \
    --index-strategy unsafe-best-match

# 4. Launch the local API server (Terminal 1)
./start_vllm_server.sh --config configs/local_vllm_config.yaml

# 5. Execute the capacity benchmark (Terminal 2)
python src/capacity_tester.py --config configs/local_vllm_config.yaml

# 6. Run the two-phase burst load test (Terminal 2)
python3 src/burst_load_tester.py
```

#### Burst load tester

`src/burst_load_tester.py` is a standalone async script that stress-tests the `/v1/completions` endpoint in two strict sequential phases:

1. **Phase 1 — KV Cache Warmup:** sends a single request and waits for the full response, seeding vLLM's prefix cache in VRAM.
2. **Phase 2 — Concurrency Burst:** only after a `200 OK` warmup, fires **500 simultaneous requests** via `asyncio.gather` and reports wall-clock batch time, success rate, tokens/s throughput, and P50/P99 per-request latency. A progress line is printed every 10 completions.

```bash
# Default target: http://172.18.0.1:8000/v1/completions
python3 src/burst_load_tester.py

# Override endpoint or model at runtime (no file edits needed)
VLLM_URL=http://localhost:8000/v1/completions \
VLLM_MODEL=Qwen/Qwen2.5-3B-Instruct \
python3 src/burst_load_tester.py
```

Expected output (idle server, 500 req burst, 100 max_tokens):

```
PHASE 1 — KV Cache Warmup (1 request)
  Status   : 200 OK
  Latency  : ~2700 ms
  Prefix cached in VRAM ✓

PHASE 2 — Concurrency Burst (500 simultaneous requests)
         (progress logged every 10 completions)
  [  10/500] req-0017 OK     6422 ms  (elapsed 6.43s)
  [  20/500] req-0013 OK     6423 ms  (elapsed 6.43s)
  ... (one line per 10 completions) ...
  [ 500/500] req-0497 OK    27351 ms  (elapsed 27.39s)
  Batch wall time : 27.389 s
  Successful      : 500 / 500  (100.0%)
  Throughput      : 1825.5 tokens/s
  Latency P50     : 17048 ms
  Latency P99     : 27354 ms
```

The local config (`configs/local_vllm_config.yaml`) enables FP8 KV-caching and MXFP4 weight quantization so that models fit within a 12 GB VRAM budget.

### API Server Startup

The `start_vllm_server.sh` script simplifies server deployment by reading configuration from YAML files:

```bash
# Start with default local config
./start_vllm_server.sh

# Use specific config file
./start_vllm_server.sh --config configs/local_vllm_config.yaml

# Override specific parameters
./start_vllm_server.sh --config configs/local_vllm_config.yaml \
    --gpu-memory-utilization 0.75 \
    --port 8001

# See all options
./start_vllm_server.sh --help
```

The script automatically loads model name, quantization settings, memory limits, and serving parameters from the config file, with support for command-line overrides.

### Cloud Execution (AWS TRN1 / INF2)

#### Step 1 – Provision infrastructure

```bash
cd infrastructure/
terraform init
terraform plan -out=tfplan
terraform apply tfplan
```

#### Step 2 – Configure high-speed networking

```bash
# Run on every node in the cluster
bash infrastructure/network_setup.sh
```

#### Step 3 – Build and push the Docker image

```bash
docker build -f docker/Dockerfile.distributed -t llm-distributed:latest .
# Push to your container registry, e.g.:
# docker tag llm-distributed:latest <ecr-uri>/llm-distributed:latest
# docker push <ecr-uri>/llm-distributed:latest
```

#### Step 4 – Launch distributed inference

```bash
python src/capacity_tester.py --config configs/aws_distributed_config.yaml
```

---

## Configuration

| File | Purpose |
|---|---|
| `configs/local_vllm_config.yaml` | Single-node, 12 GB VRAM; FP8 KV-cache + MXFP4 quantization |
| `configs/aws_distributed_config.yaml` | Multi-node tensor-parallel deployment on TRN1/INF2 |

---

## Key Components

| Module | Description |
|---|---|
| `start_vllm_server.sh` | Config-driven vLLM server launcher with YAML parameter loading and CLI overrides |
| `src/capacity_tester.py` | Sends configurable prompt loads to a vLLM server and reports TPS and TTFT statistics |
| `src/burst_load_tester.py` | Two-phase async burst tester: single KV-cache warmup request followed by 500 concurrent `/v1/completions` requests; reports throughput, success rate, P50/P99 latency, and per-10-request progress |
| `src/memory_manager.py` | Monitors and enforces VRAM budgets; exposes helpers for process-level GPU memory isolation |
| `kernels/custom_attention.py` | Triton-based attention kernel stubs for zero-copy, lock-free experimentation |
| `infrastructure/aws_trn1_provisioning.tf` | Terraform resources for TRN1/INF2 instances, placement groups, and EFA networking |
| `infrastructure/network_setup.sh` | Shell script to bring up RoCE v2 interfaces and configure NVMeoF targets |
| `docker/Dockerfile.distributed` | Multi-stage Docker image with vLLM, NCCL tuning variables, and AWS Neuron SDK |

---

## Local Development & Testing

**All routing logic and continuous batching queue behavior must be validated locally on the WSL2/Kind stack before any workload is promoted to AWS Trainium (TRN1) or EKS.** This is a hard requirement. Cloud compute on TRN1/INF2 is metered and scarce; submitting unvalidated code wastes both quota and wall-clock time.

The local stack is a full-fidelity simulation of the cloud EKS control plane: same Prometheus scrape configuration, same Grafana dashboards, same vLLM engine with FP8 KV-caching — the only differences are single-node execution and consumer GPU memory limits.

**Full runbook:** [docs/local_kubernetes.md](docs/local_kubernetes.md)

### What to validate locally

Before pushing to cloud:

| Concern | Local signal |
|---|---|
| Continuous batching queue depth | P99 TTFT panel in the vLLM Capacity Dashboard must remain below your target SLO under the expected concurrency level |
| Routing logic (request dispatch, model selection) | Confirm `up{job="vllm-local"}` stays `1` in Prometheus; no 5xx errors in the vLLM logs |
| KV-cache pressure | VRAM Fragmentation panel must not sustain above 90 % — if it does, tune `gpu_memory_utilization` or reduce batch size before cloud deployment |
| Custom kernel correctness | Run `verify_control_plane.sh` end-to-end; benchmark with `capacity_tester.py` at target concurrency |
| Continuous batching under burst load | Run `burst_load_tester.py`; all 500 requests must return `200 OK` and throughput must meet your tokens/s floor |

### Quick start (3 commands)

```bash
# Terminal 1 – start the vLLM server bound to all interfaces
./start_vllm_server.sh --config configs/local_vllm_config.yaml --host 0.0.0.0

# Terminal 2 – bootstrap Kind cluster + Prometheus + Grafana + dashboard (~3–6 min)
bash scripts/setup_local_env.sh

# Terminal 2 – verify everything is healthy
bash tests/verify_control_plane.sh
```

The setup script is idempotent (`set -euo pipefail`). Re-running it after a config change is safe.

| Service | URL | Credentials |
|---|---|---|
| Grafana — vLLM Capacity Dashboard | http://localhost:30300/d/vllm-local-capacity | admin / admin |
| Grafana — home | http://localhost:30300 | admin / admin |
| Prometheus UI | http://localhost:30900 | — |

![vLLM Capacity Dashboard — Global Throughput, P99 TTFT, and KV Cache VRAM panels captured during a 500-request burst load test](docs/images/grafana-vllm-dashboard.png)

> **Dashboard as Code:** The vLLM Capacity Dashboard (TPS, P99 TTFT, KV-cache fragmentation) is automatically injected into Grafana via the `grafana-sc-dashboard` sidecar. No manual import is required. See [docs/local_kubernetes.md — Observability & Dashboards](docs/local_kubernetes.md#observability--dashboards) for full details.

To tear down the cluster:

```bash
bash scripts/teardown_local_env.sh
```

> **WSL2 networking note:** vLLM must be started with `--host 0.0.0.0` (not `127.0.0.1`) so that Prometheus pods inside Kind can reach it via the Docker bridge gateway. See [docs/local_kubernetes.md](docs/local_kubernetes.md) for the full explanation.

---

## Contributing

1. Fork the repository and create a feature branch.
2. Run linting: `ruff check . && ruff format --check .`
3. Open a pull request describing your change.

---

## License

See [LICENSE](LICENSE).
