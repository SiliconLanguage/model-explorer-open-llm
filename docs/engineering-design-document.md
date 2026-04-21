# model-explorer-open-llm — Engineering Design Document

**Status:** Internal Draft — Senior Engineering Review  
**Revision:** 1.0  
**Date:** 2026-04-21  
**Scope:** Hybrid Hyperscale LLM Inference Testbed — `model-explorer-open-llm`

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)  
2. [System Overview & Design Goals](#2-system-overview--design-goals)  
3. [Dual-Environment Topology](#3-dual-environment-topology)  
4. [Kubernetes Orchestration & Auto-Scaling](#4-kubernetes-orchestration--auto-scaling)  
5. [Disaggregated Serving Architecture](#5-disaggregated-serving-architecture)  
6. [High-Speed Data Plane: NIXL over RoCE v2](#6-high-speed-data-plane-nixl-over-roce-v2)  
7. [Fleet-Wide Observability](#7-fleet-wide-observability)  
8. [Failure Modes & Resilience](#8-failure-modes--resilience)  
9. [Open Questions & Future Work](#9-open-questions--future-work)  
10. [Architecture Diagram](#10-architecture-diagram)  

---

## 1. Executive Summary

`model-explorer-open-llm` is a production-grade Inference Platform as a Service (PaaS) built to characterise the cost/latency/throughput trade-space of open-source frontier models — principally `meta-llama/Llama-3.3-70B-Instruct`, `openai/gpt-oss-20b`, and `Qwen/Qwen2.5-3B-Instruct` — across heterogeneous hardware. The platform operates across two physically distinct tiers:

| Tier | Kubernetes Runtime | Target Accelerator | Model Size Budget |
|---|---|---|---|
| **Local Edge** | Kind / Minikube | RTX 3080–4090 (12 GB VRAM) | ≤ 3B params (FP8 / MXFP4) |
| **Cloud Hyperscale** | Amazon EKS | `trn1.32xlarge` (Trainium×32) / `p5.48xlarge` (H100×8) | 70B params (FP8, TP=64) |

The system is designed around three non-negotiable performance pillars:

1. **Kernel bypass in the data plane** — KV-cache state transfers between disaggregated Prefill and Decode nodes bypass the Linux TCP/IP stack entirely, using NVIDIA's NIXL over a RoCE v2 / NVMeoF fabric.
2. **Zero-copy throughout** — Triton-based custom attention kernels (`kernels/custom_attention.py`) write directly into caller-supplied output buffers. No intermediate allocation occurs in the hot path.
3. **Hardware-software co-design** — Quantisation policy (`FP8` weights, `FP8` KV-cache), block sizes (`block_size: 16` local / `block_size: 32` cloud), and VRAM utilisation ceilings (`gpu_memory_utilization: 0.85` local / `0.95` cloud) are tuned per hardware generation, not shared as global defaults.

---

## 2. System Overview & Design Goals

### 2.1 Primary Goals

- **Disaggregated Prefill/Decode serving**: physically route compute-bound prefill work and memory-bandwidth-bound decode work to separate node pools, preventing resource contention.
- **KV-cache-aware routing**: the ingress gateway must inspect an internal state map to route continuation requests to the node already holding the highest proportion of the relevant system prompt in VRAM, reducing redundant recomputation.
- **VRAM budget discipline**: local inference must fit within 12 GB VRAM. The `memory_manager.py` `VRAMBudget` abstraction and `MemoryMonitor` enforce soft and hard budget thresholds.
- **Reproducible capacity baselines**: `capacity_tester.py` provides a concurrency-configurable benchmark harness that drives the OpenAI-compatible vLLM endpoint and records per-request TTFT, generation TPS, and end-to-end latency.

### 2.2 Non-Goals

- This document does not cover training, fine-tuning, or RLHF pipelines.
- It does not describe application-layer prompt engineering or evaluation harnesses.
- Multi-region failover and global DNS-based traffic steering are deferred to a follow-on infrastructure document.

---

## 3. Dual-Environment Topology

### 3.1 Local Edge Tier

**Purpose:** Rapid iteration, quantisation validation, and gateway simulation under a strict 12 GB VRAM constraint. Acts as a low-cost pre-production gate before committing cloud compute.

**Kubernetes Runtime:** `kind` (Kubernetes IN Docker) or `minikube` with the NVIDIA device plugin, exposed via a `HostNetwork` NodePort service to grant the vLLM engine direct GPU access without CNI overlay overhead.

**Hardware Target:** NVIDIA RTX 3080 / 3090 / 4070 / 4080 — all 12 GB GDDR6X variants.

**Model Deployment:**

- Default: `meta-llama/Llama-3.2-3B-Instruct` with FP8 weight quantisation (`method: fp8`).
- KV-cache is stored in `fp8` dtype, cutting cache memory roughly in half compared to BF16, freeing headroom for larger batch sizes.
- `max_model_len: 4096`, `max_num_seqs: 32`, `block_size: 16`.
- `gpu_memory_utilization: 0.85` — intentionally conservative to leave headroom for the operating system, CUDA context, and `memory_manager.py` monitoring overhead.
- MXFP4 weight quantisation is architecturally targeted but gated behind a compatible Triton / Cutlass backend build; configuration is present (`method: mxfp4`) and will activate automatically once that kernel is available.

**Scaling:** No horizontal pod auto-scaling. A single vLLM `AsyncLLMEngine` process handles all concurrency via continuous batching. `max_num_seqs: 32` serves as the local concurrency ceiling.

**Disaggregation simulation:** On hardware with a single GPU, the Prefill and Decode phases run within the same process but are logically separated: the zero-copy attention kernel (`zero_copy_attention`) handles the prefill write path, while the lock-free `paged_attention_decode` kernel handles decoding — avoiding GPU synchronisation between the two phases where possible.

### 3.2 Cloud Hyperscale Tier

**Purpose:** Production-representative serving of large models (70B parameter class) at fleet scale, with full Prefill/Decode disaggregation and a high-speed inter-node KV-cache data plane.

**Kubernetes Runtime:** Amazon EKS on dedicated managed node groups. Control plane is AWS-managed; data-plane nodes are provisioned via the Terraform configuration in `infrastructure/aws_trn1_provisioning.tf`, targeting a `cluster` placement group for minimum inter-node latency.

**Node Types:**

| Pool | Instance | Accelerator | vLLM TP Degree | Role |
|---|---|---|---|---|
| Real-Time API | `p5.48xlarge` | 8× H100 SXM5 80 GB | 8 | Low-latency, interactive inference |
| Async Batch | `trn1.32xlarge` | 32× NeuronCore-v2 | 32 | High-throughput, offline / async workloads |
| Prefill | `trn1.32xlarge` / `p5.48xlarge` | Neuron / H100 | 32 / 8 | Compute-bound prompt processing only |
| Decode | `trn1.32xlarge` / `p5.48xlarge` | Neuron / H100 | 32 / 8 | Memory-bw-bound token generation only |

**Model Deployment (Cloud):**

- `meta-llama/Llama-3.3-70B-Instruct` with FP8 quantisation, `safetensors` load format.
- `tensor_parallel_size: 64` spans 2 × `trn1.32xlarge` nodes (32 NeuronCores per node).
- `max_model_len: 8192`, `max_num_seqs: 256`, `block_size: 32`.
- `gpu_memory_utilization: 0.95` — high watermark justified by the deterministic Neuron memory allocator; no CPU swap (`swap_space: 0`) since Neuron does not support it.
- `enforce_eager: true` on Neuron (CUDA graphs unavailable); `enforce_eager: false` on H100 nodes (CUDA graphs enabled for reduced kernel launch overhead).

**Networking:** AWS EFA (Elastic Fabric Adapter) is enabled on all data-plane nodes. NCCL is configured to prefer EFA interfaces (`nccl_socket_ifname: "^lo,docker"`) and the ring algorithm is forced (`nccl_tree_threshold: 0`) for predictable inter-node all-reduce latency during tensor-parallel forward passes.

---

## 4. Kubernetes Orchestration & Auto-Scaling

### 4.1 Control Plane: llm-d Inference Gateway

`llm-d` (LLM Distribution) serves as the primary ingress router and is deployed as a Kubernetes `Deployment` behind an AWS ALB (cloud) or a NodePort service (local). Its responsibilities span two planes:

**Request routing plane:**
- Accepts OpenAI-compatible `/v1/chat/completions` and `/v1/completions` requests over HTTPS/gRPC.
- For each incoming request, consults the internal **KV-cache state map** (described in Section 5.3) to select the optimal backend node.
- Enforces request-level timeout SLAs and routes TTFT-sensitive real-time requests exclusively to the Real-Time API node pool.
- Fans async batch requests to the Batch node pool without latency guarantees.

**Health and capacity plane:**
- Exposes `/healthz` and `/readyz` liveness and readiness probes consumed by the Kubernetes `kubelet` and the ALB health checker.
- Publishes per-backend `queue_depth`, `vram_fragmentation_pct`, and `active_request_count` metrics to Prometheus via a `/metrics` endpoint.

### 4.2 Node Pool Separation

Two dedicated EKS managed node groups are provisioned:

| Node Group | Label | Taint | Traffic Class |
|---|---|---|---|
| `llm-rt` | `serving-class: realtime` | `llm-serving=rt:NoSchedule` | Interactive API requests, strict p99 TTFT SLA |
| `llm-batch` | `serving-class: batch` | `llm-serving=batch:NoSchedule` | Offline evaluation runs, `capacity_tester.py` harness |

Pods are placed via `nodeSelector` or `nodeAffinity` rules keyed on these labels. This prevents batch workloads (which may saturate memory bandwidth for extended periods) from sharing nodes with real-time serving pods and injecting TTFT tail latency.

### 4.3 Auto-Scaling Policy

**Horizontal Pod Autoscaler (HPA) + KEDA:**

The standard Kubernetes HPA cannot natively consume GPU-level metrics. KEDA (`v2`) is deployed as a supplement and drives scaling decisions based on two custom metric feeds exported by `llm-d` and the `MemoryMonitor` component:

**Scale-Up Triggers:**

| Metric | Threshold | Action |
|---|---|---|
| `vram_fragmentation_pct` | ≥ 85 % across ≥ 50 % of nodes in a pool | Add 1 node to the affected pool (respect maximum node group ceiling) |
| `continuous_batch_queue_p99_latency_ms` | ≥ configured TTFT SLA × 0.8 (early warning at 80 % of SLA headroom) | Add 1 node to the RT pool |
| `queue_depth` | ≥ 10 requests waiting for more than 500 ms | Add 1 batch node |

**Scale-Down Triggers:**

Scale-down is deliberately conservative: a node is eligible for removal only after it has been idle (zero active sequences, zero queued requests) for a stabilisation window of **10 minutes**. This prevents KV-cache thrashing caused by rapid scale-down cycles that would evict cached system prompts and force recomputation.

**vLLM Engine-Level KV-Cache Eviction:**

Within an individual vLLM engine, the internal block allocator evicts KV-cache blocks in LRU order when `vram_fragmentation_pct` exceeds the engine's internal watermark. The `memory_manager.py` `MemoryMonitor` surfaces these evictions as Prometheus counters so the HPA can observe block eviction rates directly and trigger scale-out before client-visible latency degrades.

---

## 5. Disaggregated Serving Architecture

### 5.1 Prefill / Decode Split

Standard monolithic vLLM deployment runs both Prefill and Decode phases on the same GPU. This conflates two fundamentally different computational bottlenecks:

- **Prefill** is **compute-bound**: it performs a full forward pass over the entire prompt in parallel, saturating FLOP throughput on matrix multiplication units (Tensor Cores / NeuronCores). The dominant cost is arithmetic throughput per byte of model weights.
- **Decode** is **memory-bandwidth-bound**: it generates tokens autoregressively, reading the full model weight set for each output token while producing only a small number of FLOPs. The dominant cost is HBM bandwidth.

By routing these phases to physically separate node pools, each pool can be independently scaled and tuned:

- **Prefill nodes** run at maximum arithmetic intensity (`enforce_eager: false` on H100 to use CUDA graphs; FP8 weights for maximum FLOP density per watt).
- **Decode nodes** run with MXFP4 weight quantisation where available (halving the effective memory bandwidth requirement) and use the lock-free `paged_attention_decode` Triton kernel from `kernels/custom_attention.py` to avoid synchronisation stalls between independent decode requests.

### 5.2 Ray Serve Orchestration

Ray Serve is deployed as a persistent actor-based serving layer that owns the lifecycle of all vLLM `AsyncLLMEngine` worker processes. The deployment graph is as follows:

```
llm-d Gateway
    │
    ▼ HTTP / gRPC
Ray Serve Ingress Actor (Head Node)
    │
    ├─── [Real-Time Router]  ────▶  RT Pool Replica Group
    │                                 └── vLLM AsyncLLMEngine × N (p5/H100)
    │
    └─── [Batch Router]  ──────▶  Batch Pool Replica Group
                                    └── vLLM AsyncLLMEngine × M (trn1/Trainium)
```

Each Ray Serve replica wraps a single `vLLM.AsyncLLMEngine` instance. The Ray placement strategy pins replicas to specific node groups using `ray.util.placement_group` with `STRICT_PACK` strategy — ensuring that a 64-way tensor-parallel group's 64 Ray actors land on exactly 2 `trn1.32xlarge` nodes within the same placement group (and thus within the same cluster networking domain).

**Prefill/Decode Router Actor:** A dedicated Ray actor maintains the current assignment of active sequences to Decode nodes. When `llm-d` dispatches a request:

1. The Prefill router actor allocates a Prefill node, runs the forward pass, and produces a KV-cache block set.
2. The KV-cache block set is transferred to a Decode node via NIXL (Section 6).
3. The Prefill router actor registers this transfer in the state map and signals the Decode node to begin generation.
4. All subsequent continuation tokens for this sequence are routed directly to the assigned Decode node, bypassing the Prefill pool entirely.

### 5.3 KV-Cache-Aware Routing

`llm-d` maintains a distributed in-memory **KV-cache state map** — a Redis-backed hash that maps `(model_id, system_prompt_hash, request_session_id)` tuples to `(decode_node_id, kv_block_ids[], vram_resident_pct)`.

**Routing Decision Logic (per incoming request):**

1. **Hash the system prompt** (SHA-256 of token IDs, truncated to 64 bits for map key efficiency).
2. **Query the state map**: look up all Decode nodes holding blocks for this hash.
3. **Select the node** with the highest `vram_resident_pct` — the node where the system prompt KV blocks are most complete in VRAM.
4. If `vram_resident_pct` is below a configurable threshold (default: 50 %), treat as a cache miss and initiate a full Prefill on the lowest-loaded Prefill node.
5. **Route the request** to the selected Decode node. Skip the Prefill phase for cache hits.

This routing strategy converts what would be repeated Prefill compute (O(prompt_len²) attention operations) into a single RDMA read from the state map — a near-zero-cost operation on the hot path.

---

## 6. High-Speed Data Plane: NIXL over RoCE v2

### 6.1 Transfer Architecture

The KV-cache block transfers between Prefill nodes and Decode nodes are the single most latency-sensitive inter-process communication in the entire system. These transfers must satisfy two hard constraints:

1. **Kernel bypass**: the transfer must not traverse the Linux TCP/IP stack. Network interrupt processing, socket buffer copies, and kernel scheduling jitter would add milliseconds of tail latency — unacceptable given sub-10 ms TTFT SLAs on real-time requests.
2. **Zero-copy semantics**: the KV-cache blocks allocated by the Prefill node's vLLM block allocator (pinned HBM memory) must be written directly into the corresponding HBM slots of the Decode node — without staging through system RAM.

**NVIDIA Inference Transfer Library (NIXL)** satisfies both constraints. NIXL is a peer-to-peer, RDMA-capable transport layer purpose-built for inter-GPU KV-cache block transfers in disaggregated inference architectures. It operates over:

- **RoCE v2 (RDMA over Converged Ethernet v2)**: provides RDMA semantics over a standard 400 GbE / 100 GbE Ethernet fabric. In the EKS cluster, the underlying transport is the EFA (Elastic Fabric Adapter) network, which presents a RoCE v2-compatible interface with hardware offloaded congestion control (DCQCN).
- **NVMeoF (NVM Express over Fabrics)**: for spill-to-NVMe paths when VRAM capacity is exhausted and blocks must be staged to NVMe SSDs (relevant on `trn1.32xlarge` where local NVMe is available via the instance store).

### 6.2 Zero-Copy State Transfer Protocol

The following sequence describes a single KV-cache block transfer for a cache-miss prefill that feeds into a Decode node:

```
Step 1 — Prefill Completion
  Prefill Node (vLLM worker)
    └── Runs forward pass; KV blocks allocated in pinned HBM
    └── Calls NIXL::register_mr(block_ptr, block_size_bytes)
        → Registers the HBM region with the RDMA NIC's Memory Region table

Step 2 — Transfer Initiation
  NIXL Transfer Engine (Prefill side)
    └── Receives block_ids[] and target Decode node endpoint from state map
    └── Issues NIXL::send_kv_blocks(block_ids, dest_node_id, dest_mr_key)
        → Translates to one or more RDMA WRITE WITH IMMEDIATE operations
        → NIC DMA-reads directly from HBM; no CPU involvement post-initiation

Step 3 — Receive on Decode Node
  NIXL Transfer Engine (Decode side)
    └── NIC DMA-writes blocks directly into pre-registered Decode node HBM slots
    └── Completion Queue Entry (CQE) is polled by a dedicated NIXL completion thread
    └── On completion, NIXL::notify_ready(block_ids) signals the vLLM Decode worker

Step 4 — Decode Begins
  Decode Node (vLLM worker)
    └── Resumes paged_attention_decode from the freshly received KV blocks
    └── No page fault, no DMA staging, no kernel involvement
```

**Effective bandwidth target:** On a 400 GbE EFA fabric, a single NIXL stream achieves ~380 Gbps unidirectional throughput. A single H100 80 GB KV-cache block set for a 70B model at FP8 (roughly 2–4 GB depending on sequence length and head count) transfers in under 100 ms — well within the prefill-to-first-decode-token window for sequences up to 8 K tokens.

**RoCE v2 Congestion Control:** EFA implements DCQCN (Data Center Quantized Congestion Notification) in hardware. Pause-frame-based flow control is disabled; instead, ECN marking triggers NIC-side rate reduction without CPU involvement, ensuring that NIXL transfers do not stall behind batch NCCL traffic on the same fabric.

---

## 7. Fleet-Wide Observability

### 7.1 Instrumentation Stack

| Component | Deployment | Scrape Target |
|---|---|---|
| Prometheus Operator | EKS namespace `monitoring` | All `ServiceMonitor` resources |
| Grafana | EKS, co-located with Prometheus | Prometheus remote_write endpoint |
| vLLM `/metrics` | Per-worker pod, port `:9090` | `metrics.prometheus_port: 9090` in both configs |
| `llm-d` gateway `/metrics` | Gateway Deployment, port `:9091` | Queue depth, routing decisions, state map hit/miss |
| NIXL stats endpoint | NIXL sidecar, port `:9092` | RDMA transfer bandwidth, CQE completion latency |
| `memory_manager.py` exporter | Per-worker sidecar | VRAM utilisation, fragmentation %, block eviction counts |

All workloads in both the local and cloud tier expose Prometheus-scrapeable metrics at the configured `prometheus_port`. The local tier runs a standalone Prometheus instance (no Operator) with a static scrape config pointing at `127.0.0.1:9090`.

### 7.2 Service Level Indicators

The following SLIs define the fleet's contractual performance baseline:

#### TTFT (Time-To-First-Token)

| SLI | Target | Breach Action |
|---|---|---|
| `p50_ttft_ms` — Real-Time pool | ≤ 150 ms | Alert only |
| `p99_ttft_ms` — Real-Time pool | ≤ 500 ms | Page on-call; trigger HPA scale-up |
| `p99_ttft_ms` — Batch pool | ≤ 5 000 ms | Alert only (batch SLA is relaxed) |

**Prometheus query for p99 TTFT:**
```promql
histogram_quantile(0.99,
  sum(rate(vllm:time_to_first_token_seconds_bucket[5m])) by (le, node_pool)
) * 1000
```

#### TPS (Tokens Per Second) — Cluster-Wide

| SLI | Target |
|---|---|
| Aggregate generation TPS — Real-Time pool | ≥ 5 000 tok/s per H100 node |
| Aggregate generation TPS — Batch pool | ≥ 2 000 tok/s per Trainium node |

**Prometheus query for cluster-wide TPS:**
```promql
sum(rate(vllm:generation_tokens_total[1m])) by (node_pool)
```

#### KV-Cache Hit Rate & Eviction

| SLI | Target | Breach Action |
|---|---|---|
| `kv_cache_hit_rate` — system prompt hits | ≥ 70 % | Investigate routing logic; check state map staleness |
| `kv_cache_block_eviction_rate` | ≤ 5 evictions/s per node | Alert if sustained; consider scale-out |
| `vram_fragmentation_pct` | ≤ 80 % steady-state | HPA scale-up trigger at 85 % |

**Prometheus query for KV-cache hit rate:**
```promql
rate(vllm:cache_hit_tokens_total[5m]) /
rate(vllm:cache_query_tokens_total[5m])
```

### 7.3 Alerting Policy

Alerts are routed via Alertmanager with two severity levels:

- **`warning`**: fires at 80 % of any hard threshold. Pages no one; creates a GitHub issue via the alerting webhook.
- **`critical`**: fires at the hard threshold. Pages the on-call engineer via PagerDuty. Auto-triggers HPA evaluation on the affected pool.

Silences are disallowed during business hours unless countersigned by the incident commander.

---

## 8. Failure Modes & Resilience

### 8.1 NIXL Transfer Failure

If a NIXL RDMA transfer fails (CQE error, link flap, or destination node eviction), the transfer engine returns an error to the Prefill node. The fallback path:

1. The Prefill node re-runs the forward pass locally (treating the Decode node as unavailable).
2. The NIXL transfer is retried up to 3 times with exponential backoff (100 ms, 200 ms, 400 ms).
3. If all retries fail, the request is escalated to `llm-d`, which selects a different Decode node from the state map and initiates a fresh Prefill.

This fallback guarantees correctness at the cost of one full Prefill RTT of additional latency. It does not cause request failure.

### 8.2 Decode Node OOM

If a Decode node runs out of VRAM (fragmentation reaches 100 %), the vLLM block allocator triggers a LRU eviction sweep. If the eviction sweep cannot free sufficient blocks (all blocks are actively referenced by in-flight sequences), the engine suspends new sequence allocation and signals `llm-d` to stop routing to that node. `llm-d` marks the node as `degraded` in the state map and reroutes new requests. HPA detects the high `vram_fragmentation_pct` metric and schedules a new Decode node within 2 minutes (subject to EC2 provisioning time).

### 8.3 Ray Serve Head Node Failure

The Ray Serve head node is a single point of coordination failure. In production, this must be mitigated by:

- **GCS (Global Control Store) HA**: Ray's GCS should be configured with Redis-backed HA (`redis_address` set to an ElastiCache Redis Multi-AZ cluster).
- **Head node restart**: Ray head nodes are deployed as a Kubernetes `Deployment` with `replicas: 1` and a PodDisruptionBudget ensuring zero voluntary disruptions. On involuntary failure, Kubernetes restarts the pod within the same node group; Ray workers reconnect automatically.

### 8.4 Local Tier GPU OOM

The `MemoryMonitor` in `memory_manager.py` enforces a hard budget ceiling. If VRAM utilisation crosses the hard ceiling, the monitor raises a `RuntimeError` that is caught by the vLLM engine wrapper, which gracefully rejects new requests with HTTP 503 until the monitor signals headroom is available again. This prevents CUDA OOM kills that would crash the entire worker process.

---

## 9. Open Questions & Future Work

| Item | Priority | Notes |
|---|---|---|
| MXFP4 kernel availability | High | Gated on a Triton / Cutlass backend build; config is ready (`method: mxfp4`) |
| Multi-node `trn1.32xlarge` Ray placement stability | High | EFA link flap events during heavy NCCL all-reduce need characterisation |
| NIXL throughput under concurrent batch NCCL traffic | High | Fabric congestion between NIXL and NCCL has not been stress-tested at 400 GbE saturation |
| Ray GCS HA with ElastiCache | Medium | Currently single-node GCS in dev; needs HA config before production promotion |
| State map eviction policy for long-running sessions | Medium | Redis TTL for `(model_id, session_id)` KV-state entries is not yet defined |
| `p5.48xlarge` (H100) Prefill / Decode pool integration | Medium | Current TF provisioning targets `trn1.32xlarge` only; `p5` node group TF module pending |
| `FIS` chaos injection harness | Low | `fis_plugin_enabled: true` is present in config but no fault injection test suite exists |
| Cross-tier shadow traffic pipeline | Low | Local tier is not yet wired to receive production shadow traffic from the cloud tier |

---

## 10. Architecture Diagram

> Requires Mermaid v9.3+ for subgraph-to-node edge rendering.

```mermaid
graph TD
    CLIENT([API Consumer / CI Harness])

    subgraph LOCAL["LOCAL EDGE TIER  ·  Kind / Minikube  ·  12 GB VRAM"]
        subgraph L_CP["Control Plane"]
            L_GW["llm-d Inference Gateway\nNodePort / HostNetwork"]
            L_RAY["Ray Serve Head\nlocal cluster"]
            L_PROM["Prometheus :9090\n+ Grafana"]
        end
        subgraph L_DP["Data Plane  ·  FP8 / MXFP4  ·  block_size=16"]
            L_PF["Prefill Worker\nFP8  ·  zero_copy_attention kernel\nmax_model_len=4096"]
            L_DE["Decode Worker\nMXFP4  ·  paged_attention_decode kernel\nmax_num_seqs=32"]
            L_KVC[("KV-Cache VRAM Store\nfp8 dtype  ·  block_size=16\ngpu_mem_util=0.85")]
        end

        L_GW -->|"route + KV state lookup"| L_RAY
        L_RAY -->|"dispatch prefill"| L_PF
        L_RAY -->|"dispatch decode"| L_DE
        L_PF -->|"KV blocks via PCIe"| L_KVC
        L_KVC -->|"state handoff"| L_DE
        L_PROM -.->|"scrape :9090"| L_PF
        L_PROM -.->|"scrape :9090"| L_DE
    end

    subgraph CLOUD["CLOUD HYPERSCALE TIER  ·  Amazon EKS  ·  trn1.32xlarge  ·  TP=64"]
        subgraph C_CP["EKS Control Plane"]
            C_GW["llm-d Gateway\nAWS ALB Ingress"]
            C_RAY["Ray Serve Head\np5.48xlarge"]
            C_HPA["HPA / KEDA\nVRAM-frag >= 85%  ·  TTFT SLA"]
            C_OBS["Prometheus Operator\n+ Grafana Fleet Dashboard"]
            C_REDIS[("Redis\nKV-Cache State Map\nTTFT routing index")]
        end

        subgraph C_RT["Real-Time API Pool  ·  p5.48xlarge  /  H100x8"]
            RT1["vLLM RT Worker A\nTP=8  ·  max_num_seqs=256\nCUDA graphs enabled"]
            RT2["vLLM RT Worker B\nTP=8  ·  max_num_seqs=256\nCUDA graphs enabled"]
        end

        subgraph C_BATCH["Async Batch Pool  ·  trn1.32xlarge  /  Trainium x32"]
            BA1["vLLM Batch Worker A\nTP=32  ·  device=neuron\nblock_size=32"]
            BA2["vLLM Batch Worker B\nTP=32  ·  device=neuron\nblock_size=32"]
        end

        subgraph C_PF["Prefill Disaggregation Pool  ·  compute-bound"]
            PF1["Prefill Node 1\nFP8  ·  zero_copy_attention\nNIXL RDMA send"]
            PF2["Prefill Node 2\nFP8  ·  zero_copy_attention\nNIXL RDMA send"]
        end

        subgraph C_DE["Decode Disaggregation Pool  ·  memory-bandwidth-bound"]
            DE1["Decode Node 1\nMXFP4  ·  paged_attention_decode\nNIXL RDMA recv"]
            DE2["Decode Node 2\nMXFP4  ·  paged_attention_decode\nNIXL RDMA recv"]
        end

        subgraph NIXL_FABRIC["High-Speed Data Plane  ·  NIXL  /  RoCE v2  /  NVMeoF  ·  400 GbE EFA"]
            NIXL_ENG["NIXL Transfer Engine\nZero-Copy RDMA  ·  Kernel-Bypass\nDCQCN congestion control\nHBM-to-HBM direct DMA"]
        end

        C_GW -->|"KV-cache state map lookup\nsha256 system-prompt hash"| C_REDIS
        C_REDIS -->|"node_id + vram_resident_pct"| C_GW
        C_GW -->|"selected backend route"| C_RAY
        C_RAY -->|"orchestrate RT replicas"| RT1
        C_RAY -->|"orchestrate RT replicas"| RT2
        C_RAY -->|"orchestrate batch replicas"| BA1
        C_RAY -->|"orchestrate batch replicas"| BA2
        C_HPA -->|"scale out / in RT pool"| C_RT
        C_HPA -->|"scale out / in batch pool"| C_BATCH
        PF1 -->|"NIXL::send_kv_blocks\nRDMA WRITE WITH IMMEDIATE"| NIXL_ENG
        PF2 -->|"NIXL::send_kv_blocks\nRDMA WRITE WITH IMMEDIATE"| NIXL_ENG
        NIXL_ENG -->|"RDMA write  zero-copy\nHBM -> HBM  no CPU"| DE1
        NIXL_ENG -->|"RDMA write  zero-copy\nHBM -> HBM  no CPU"| DE2
        NIXL_ENG -->|"NIXL::notify_ready"| C_REDIS
        C_OBS -.->|"p99 TTFT  TPS  KV hit-rate"| C_RT
        C_OBS -.->|"TPS  queue depth  evictions"| C_BATCH
        C_OBS -.->|"RDMA bandwidth  CQE latency"| NIXL_FABRIC
        C_OBS -.->|"VRAM frag%  block alloc"| C_PF
        C_OBS -.->|"VRAM frag%  block alloc"| C_DE
    end

    CLIENT -->|"HTTPS / gRPC\nOpenAI-compat API"| L_GW
    CLIENT -->|"HTTPS / gRPC\nOpenAI-compat API"| C_GW
    L_GW -.->|"shadow traffic\nmodel weight sync\nconfig drift detection"| C_GW
    C_GW -.->|"graduated load\nA/B test traffic mirror"| L_GW
```

---

### Diagram Legend

| Symbol | Meaning |
|---|---|
| `──►` (solid arrow) | Active data / control flow |
| `-.->` (dashed arrow) | Observability / async scrape |
| `[rectangle]` | Compute process / service |
| `[(cylinder)]` | Persistent state store |
| `([rounded rect])` | External actor |
| Subgraph border | Logical isolation boundary (K8s namespace / node pool / network segment) |
