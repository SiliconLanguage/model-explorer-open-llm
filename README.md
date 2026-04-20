# model-explorer-open-llm

A hybrid testbed for evaluating top open-source LLMs (such as GPT-OSS-20B and Llama 3.3) on local consumer GPUs, cloud GPUs, and AWS Inferentia2/Trainium instances. The project focuses on vLLM optimization, capacity management, kernel bypass, hardware-software co-design, and the supporting networking infrastructure (NCCL, RDMA, NVMeoF).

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
├── configs/
│   ├── local_vllm_config.yaml        # 12 GB VRAM local inference settings
│   └── aws_distributed_config.yaml   # Multi-node AWS deployment settings
├── src/
│   ├── capacity_tester.py            # TPS / TTFT benchmarking script
│   └── memory_manager.py             # VRAM allocation & resource isolation
├── kernels/
│   └── custom_attention.py           # Triton zero-copy attention kernel
├── infrastructure/
│   ├── aws_trn1_provisioning.tf      # Terraform – TRN1 / INF2 instances
│   └── network_setup.sh              # RoCE v2 & NVMeoF initialisation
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

### Local Execution (Consumer GPU, ≥ 12 GB VRAM)

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the capacity benchmarking script with the local config
python src/capacity_tester.py --config configs/local_vllm_config.yaml
```

The local config (`configs/local_vllm_config.yaml`) enables FP8 KV-caching and MXFP4 weight quantization so that models fit within a 12 GB VRAM budget.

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
| `src/capacity_tester.py` | Sends configurable prompt loads to a vLLM server and reports TPS and TTFT statistics |
| `src/memory_manager.py` | Monitors and enforces VRAM budgets; exposes helpers for process-level GPU memory isolation |
| `kernels/custom_attention.py` | Triton-based attention kernel stubs for zero-copy, lock-free experimentation |
| `infrastructure/aws_trn1_provisioning.tf` | Terraform resources for TRN1/INF2 instances, placement groups, and EFA networking |
| `infrastructure/network_setup.sh` | Shell script to bring up RoCE v2 interfaces and configure NVMeoF targets |
| `docker/Dockerfile.distributed` | Multi-stage Docker image with vLLM, NCCL tuning variables, and AWS Neuron SDK |

---

## Contributing

1. Fork the repository and create a feature branch.
2. Run linting: `ruff check . && ruff format --check .`
3. Open a pull request describing your change.

---

## License

See [LICENSE](LICENSE).
