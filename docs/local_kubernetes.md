# Local Kubernetes Control Plane (WSL2)

This document describes how to stand up the local observability and control-plane stack for `model-explorer-open-llm` inside WSL2 using **Kind** (Kubernetes IN Docker) and the **kube-prometheus-stack** (Prometheus + Grafana).

The local stack is a "shift-left" simulation of the cloud EKS control plane described in [engineering-design-document.md](engineering-design-document.md). It lets you validate vLLM metrics, Prometheus scrape configs, and Grafana dashboards on a consumer GPU before committing cloud compute.

---

## Architecture Overview

```
WSL2 Host
├── vLLM server          (:8000, must bind to 0.0.0.0)
│
└── Docker Engine
    └── Kind cluster: llm-local
        ├── control-plane node  (extraPortMappings: 30300, 30900 → host)
        └── worker node         (label: serving-class=realtime)
            └── Kubernetes pods
                ├── Prometheus  (NodePort 30900)  scrapes → host-IP:8000
                └── Grafana     (NodePort 30300)
```

The critical networking boundary: Kind pods are Docker containers. They reach the WSL2 host via the **Kind Docker-network gateway** (typically `172.18.0.1`). For this to work, **vLLM must listen on `0.0.0.0`**, not `127.0.0.1`.

---

## Prerequisites

| Requirement | Notes |
|---|---|
| WSL2 (Ubuntu 22.04+) | Any modern distro |
| Docker Engine ≥ 24.0 | Daemon must be running; `docker info` should succeed |
| Internet access | To download `kind`, `kubectl`, `helm`, and Helm chart |
| Python 3.10+ | Already required by the project; used by `verify_control_plane.sh` |

`kind`, `kubectl`, and `helm` are **automatically installed** to `~/.local/bin` by `setup_local_env.sh` if they are not already on your `PATH`. You do not need to install them manually.

---

## Quick Start

### 1. Start the vLLM server (Terminal 1)

The server **must** bind to `0.0.0.0` so Kind pods can reach it:

```bash
# Activate the project virtualenv
source .venv/bin/activate

# Start vLLM — override the host binding for local K8s scraping
./start_vllm_server.sh --config configs/local_vllm_config.yaml --host 0.0.0.0
```

Wait for the log line `INFO:     Application startup complete.` before proceeding.

### 2. Bootstrap the cluster (Terminal 2)

```bash
bash scripts/setup_local_env.sh
```

This single command:
- Installs `kind`, `kubectl`, `helm` to `~/.local/bin` if missing
- Creates the `llm-local` Kind cluster (2 nodes)
- Deploys `kube-prometheus-stack` via Helm with Grafana on NodePort 30300 and Prometheus on NodePort 30900
- Configures Prometheus to scrape `<kind-gateway>:8000` (your vLLM instance)
- Waits for all pods to be Ready

Typical runtime: **3–6 minutes** (first run; subsequent runs are faster due to Docker image caching).

To use a custom Grafana admin password:

```bash
GRAFANA_ADMIN_PASSWORD=mysecretpassword bash scripts/setup_local_env.sh
```

### 3. Verify the stack

```bash
bash tests/verify_control_plane.sh
```

Expected output (when vLLM is running):

```
── 1 / 3  Kubernetes Node Health ──
  [PASS] Node: llm-local-control-plane   Ready   v1.30.0
  [PASS] Node: llm-local-worker          Ready   v1.30.0

── 2 / 3  Observability Stack Pod Health ──
  [PASS] Prometheus: Ready  (prometheus-kube-prometheus-stack-prometheus-0)
  [PASS] Grafana: Ready     (kube-prometheus-stack-grafana-...)
  [PASS] Alertmanager: Ready

── 3 / 3  vLLM Scrape Target (Prometheus API) ──
  [PASS] vLLM target is UP
         URL          : http://172.18.0.1:8000/metrics
         Last scrape  : 2026-04-21T...

All checks passed.
```

If vLLM is not yet running, Check 3 shows `[WARN]` (not `[FAIL]`) — the cluster setup is valid, the target is just waiting for the server.

---

## Accessing Grafana

| Field | Value |
|---|---|
| URL | [http://localhost:30300](http://localhost:30300) |
| Username | `admin` |
| Default password | `admin` (or `$GRAFANA_ADMIN_PASSWORD` if set at setup time) |

> **Change the password immediately** in a shared environment: Grafana → Profile → Change Password.

### Recommended dashboards to import

After logging in, go to **Dashboards → Import** and add these by ID:

| Dashboard | Grafana ID | What it shows |
|---|---|---|
| Kubernetes Cluster Overview | `7249` | Node CPU, memory, pod counts |
| vLLM (custom) | — | TTFT p50/p99, TPS, KV-cache hit rate |

The vLLM dashboard must be built manually (Prometheus metrics are under the `vllm:` namespace — see the SLI queries in `docs/engineering-design-document.md`).

---

## Accessing Prometheus

| Field | Value |
|---|---|
| URL | [http://localhost:30900](http://localhost:30900) |

Useful PromQL queries to run directly in the Prometheus UI:

```promql
# Check vLLM is being scraped
up{job="vllm-local"}

# p99 TTFT (milliseconds)
histogram_quantile(0.99,
  sum(rate(vllm:time_to_first_token_seconds_bucket[5m])) by (le)
) * 1000

# Cluster-wide generation TPS
sum(rate(vllm:generation_tokens_total[1m]))

# KV-cache hit rate
rate(vllm:cache_hit_tokens_total[5m]) /
rate(vllm:cache_query_tokens_total[5m])
```

---

## Observability & Dashboards

### Dashboard as Code

The vLLM Capacity Dashboard is fully codified as IaC — no manual Grafana configuration is required. The pipeline is:

```
infrastructure/local/vllm-dashboard.json
        │  (source JSON, canonical artifact)
        ▼
infrastructure/local/grafana-dashboard-configmap.yaml
        │  (Kubernetes ConfigMap, label: grafana_dashboard=1)
        ▼  kubectl apply (via setup_local_env.sh Step 6 / 6)
grafana-sc-dashboard sidecar
        │  (watches monitoring namespace for labelled ConfigMaps)
        ▼
Grafana provisioned dashboard (no restart required)
```

`setup_local_env.sh` applies the ConfigMap automatically. If you re-run the setup, `kubectl apply` is idempotent.

To regenerate the ConfigMap after editing the raw JSON:

```bash
kubectl create configmap vllm-capacity-dashboard \
  --from-file=vllm-dashboard.json=infrastructure/local/vllm-dashboard.json \
  --namespace monitoring \
  --dry-run=client -o yaml \
  | kubectl annotate --local -f - \
      k8s-sidecar-target-directory=/tmp/dashboards/vllm -o yaml \
  > infrastructure/local/grafana-dashboard-configmap.yaml
```

### Accessing Grafana

**Via NodePort (default — no extra command required):**

| Field | Value |
|---|---|
| URL | [http://localhost:30300](http://localhost:30300) |
| Username | `admin` |
| Default password | `admin` (setup script default) or `$GRAFANA_ADMIN_PASSWORD` if overridden at bootstrap time |

> **Upstream Helm chart default:** `kube-prometheus-stack` ships with password `prom-operator`. The `setup_local_env.sh` script overrides this to `admin` via `grafana.adminPassword`. When in doubt, check the value you passed to `GRAFANA_ADMIN_PASSWORD`.

**Via `kubectl port-forward` (alternative — useful when NodePort is blocked):**

```bash
# Forward Grafana service to localhost:3000
kubectl port-forward \
  --namespace monitoring \
  svc/kube-prometheus-stack-grafana \
  3000:80

# Then open: http://localhost:3000
```

**Via `kubectl port-forward` for Prometheus:**

```bash
kubectl port-forward \
  --namespace monitoring \
  svc/prometheus-operated \
  9090:9090

# Then open: http://localhost:9090
```

### The vLLM Capacity Dashboard

The pre-provisioned dashboard (`uid: vllm-local-capacity`) is available immediately after `setup_local_env.sh` completes:

```
http://localhost:30300/d/vllm-local-capacity
```

It contains three time-series panels:

#### Panel 1 — Global Throughput (Tokens/sec)

| | |
|---|---|
| **PromQL** | `sum(rate(vllm:generation_tokens_total[1m]))` |
| **Y-axis** | Tokens/s |
| **Purpose** | Aggregate token generation rate across all active inference workers over a 1-minute sliding window. This is the primary throughput SLI. Rising values indicate the engine is serving load; a plateau or drop under constant concurrency indicates a resource bottleneck (GPU compute, KV-cache eviction, or scheduling latency). |

#### Panel 2 — P99 Time-To-First-Token (TTFT)

| | |
|---|---|
| **PromQL** | `histogram_quantile(0.99, sum(rate(vllm:time_to_first_token_seconds_bucket[1m])) by (le))` |
| **Y-axis** | Seconds |
| **Thresholds** | Yellow ≥ 1 s, Red ≥ 3 s |
| **Purpose** | 99th-percentile latency from request receipt to emission of the first output token. Directly reflects continuous batching queue depth and prefill scheduling pressure. Sustained values above 1 s signal queue saturation; above 3 s indicates a broken SLO that would be unacceptable on cloud EKS. |

#### Panel 3 — KV Cache VRAM Fragmentation (%)

| | |
|---|---|
| **PromQL** | `vllm:gpu_cache_usage_perc{job="vllm-local"}` |
| **Y-axis** | Percent (0–100%) |
| **Thresholds** | Yellow ≥ 70%, Red ≥ 90% |
| **Purpose** | Fraction of the GPU KV-cache block pool currently occupied (metric emits 0.0–1.0). As utilization approaches 100 %, vLLM begins evicting in-flight sequences to swap storage, causing step-function latency increases. Sustained values above 90 % indicate that the model's KV footprint has exceeded the available VRAM budget — either reduce concurrency, enable more aggressive quantization, or increase the block pool size. |

---

## Running the Capacity Benchmark

With the cluster and vLLM both running, run the benchmarking harness against the local endpoint:

```bash
# Activate venv if not already active
source .venv/bin/activate

python src/capacity_tester.py \
  --config configs/local_vllm_config.yaml \
  --concurrency 8 \
  --num-requests 50
```

Metrics will appear in Prometheus within 15 seconds (the configured `scrape_interval`).

---

## Teardown

```bash
bash scripts/teardown_local_env.sh
```

This removes the Helm release, deletes the Kind cluster, cleans up the `kubectl` context, and removes temp files. The vLLM server process (in Terminal 1) must be stopped separately with `Ctrl+C`.

---

## WSL2 Networking — Key Notes

### Why `--host 0.0.0.0` is required

The default `local_vllm_config.yaml` binds vLLM to `127.0.0.1`. That loopback address is only reachable from the WSL2 VM itself. Kind pods are Docker containers running in a separate network namespace; they cannot reach `127.0.0.1` on the host.

By binding to `0.0.0.0`, vLLM listens on all interfaces, including the Docker bridge interface (`172.18.0.1` from the pod's perspective).

### Detecting the host IP

`setup_local_env.sh` automatically detects the correct IP by inspecting the `kind` Docker network after cluster creation:

```bash
docker network inspect kind \
  --format '{{range .IPAM.Config}}{{.Gateway}}{{end}}'
```

This IP is injected into the Prometheus `additionalScrapeConfigs` at deploy time. If you recreate the cluster, re-run `setup_local_env.sh` — it will redeploy Prometheus with the (potentially new) gateway IP.

### Docker Desktop vs. Docker Engine

| Runtime | `host.docker.internal` | Approach used by setup script |
|---|---|---|
| Docker Desktop (WSL2 backend) | Automatically set | Kind gateway IP (more reliable) |
| Docker Engine (native WSL2) | Not set by default | Kind gateway IP |

The setup script uses the Kind gateway IP in both cases, making it runtime-agnostic.

---

## Troubleshooting

### `docker info` fails

```
Error response from daemon: ...
```

The Docker daemon is not running. In WSL2 with Docker Engine:

```bash
sudo service docker start
```

In WSL2 with Docker Desktop: ensure Docker Desktop is running on Windows.

---

### `kind create cluster` hangs

This usually means Docker is pulling the Kind node image for the first time (~700 MB). Wait for the pull to complete, or pre-pull manually:

```bash
docker pull kindest/node:v1.30.0
```

---

### Prometheus target is DOWN after setup

1. Confirm vLLM is running:
   ```bash
   curl http://localhost:8000/metrics | head -5
   ```
2. Confirm vLLM is bound to `0.0.0.0` (not `127.0.0.1`):
   ```bash
   ss -tlnp | grep 8000
   # Expected: 0.0.0.0:8000
   ```
3. Check the Prometheus target page: [http://localhost:30900/targets](http://localhost:30900/targets)
4. If the IP in the target URL looks wrong, re-run `setup_local_env.sh` to refresh the detected gateway IP.

---

### Grafana shows no data

- Confirm Prometheus is scraping successfully (step above).
- In Grafana, go to **Configuration → Data Sources** and verify the Prometheus data source URL is set to `http://prometheus-kube-prometheus-stack-prometheus.monitoring.svc:9090`.
- Click **Save & Test** — it should return "Data source is working".

---

### Helm deployment fails with `context deadline exceeded`

The Kind cluster's nodes may be under memory pressure. Try:

```bash
# Check available memory
free -h

# Reduce Prometheus memory limits before re-running setup
# Edit the limits in scripts/setup_local_env.sh:
#   prometheus.prometheusSpec.resources.limits.memory: 512Mi
```

---

## File Reference

| File | Purpose |
|---|---|
| `infrastructure/local/kind-config.yaml` | Kind cluster definition (2 nodes, NodePort mappings) |
| `infrastructure/local/vllm-dashboard.json` | Canonical Grafana dashboard JSON (3 panels: TPS, TTFT, KV-cache) |
| `infrastructure/local/grafana-dashboard-configmap.yaml` | Kubernetes ConfigMap wrapping the dashboard JSON; applied by `setup_local_env.sh` via the Grafana sidecar |
| `scripts/setup_local_env.sh` | Master bootstrap script (6 steps, including dashboard injection) |
| `scripts/teardown_local_env.sh` | Clean teardown |
| `tests/verify_control_plane.sh` | Automated health check |
| `configs/local_vllm_config.yaml` | vLLM server config (set `serving.host: "0.0.0.0"` for K8s) |
