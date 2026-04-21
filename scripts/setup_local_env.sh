#!/usr/bin/env bash
# =============================================================================
# scripts/setup_local_env.sh
#
# Bootstrap the local Kind cluster + kube-prometheus-stack for
# model-explorer-open-llm.
#
# Idempotent: safe to run multiple times without side-effects.
#
# What this script does:
#   1. Checks / installs prerequisites (kind, kubectl, helm) to ~/.local/bin.
#   2. Creates a Kind cluster using infrastructure/local/kind-config.yaml.
#   3. Labels the worker node to mirror the EKS node-pool design.
#   4. Detects the Kind Docker-network gateway – the IP that pods inside the
#      cluster can use to reach processes on the WSL2 host.
#   5. Deploys kube-prometheus-stack (Prometheus + Grafana) via Helm with:
#        - Grafana exposed as NodePort 30300
#        - Prometheus exposed as NodePort 30900
#        - A static additionalScrapeConfig targeting vLLM on the host
#        - Grafana sidecar enabled for ConfigMap-driven dashboard injection
#   6. Waits for all components to become Ready.
#   7. Injects the vLLM Capacity Dashboard JSON into Grafana via the labelled
#      ConfigMap at infrastructure/local/grafana-dashboard-configmap.yaml,
#      consumed by the grafana-sc-dashboard sidecar.
#
# Prerequisites (must be installed before running):
#   - Docker Engine (daemon must be running)
#   - Internet access (to pull Kind, kubectl, helm, and Helm chart)
#
# Important – WSL2 networking:
#   The vLLM server MUST listen on 0.0.0.0, not 127.0.0.1, so that
#   Kind pods (Docker containers) can reach it via the Docker bridge IP.
#   Start vLLM with:
#     ./start_vllm_server.sh --host 0.0.0.0
#
# Usage:
#   bash scripts/setup_local_env.sh
#   GRAFANA_ADMIN_PASSWORD=mysecret bash scripts/setup_local_env.sh
# =============================================================================
set -euo pipefail

# ── Configurable constants ────────────────────────────────────────────────────
readonly CLUSTER_NAME="llm-local"
readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
readonly KIND_CONFIG="${REPO_ROOT}/infrastructure/local/kind-config.yaml"
readonly DASHBOARD_CONFIGMAP="${REPO_ROOT}/infrastructure/local/grafana-dashboard-configmap.yaml"
readonly HELM_RELEASE="kube-prometheus-stack"
readonly HELM_NAMESPACE="monitoring"
readonly GRAFANA_NODEPORT=30300
readonly PROMETHEUS_NODEPORT=30900
readonly VLLM_METRICS_PORT=8000
readonly LOCAL_BIN="${HOME}/.local/bin"

# Tool versions (pinned for reproducibility)
readonly KIND_VERSION="v0.23.0"
readonly KUBECTL_VERSION="v1.30.0"
readonly HELM_VERSION="v3.15.2"

# Grafana admin password – override via env var
readonly GRAFANA_PASSWORD="${GRAFANA_ADMIN_PASSWORD:-admin}"

# ── Logging ───────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'

log_info()    { echo -e "${CYAN}[INFO]${NC}  $*" >&2; }
log_ok()      { echo -e "${GREEN}[OK]${NC}    $*" >&2; }
log_warn()    { echo -e "${YELLOW}[WARN]${NC}  $*" >&2; }
log_error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; }
log_section() { echo -e "\n${BOLD}${CYAN}══════════  $*  ══════════${NC}" >&2; }

# ── Helper: ensure ~/.local/bin is on PATH ───────────────────────────────────
ensure_local_bin() {
  mkdir -p "${LOCAL_BIN}"
  if [[ ":${PATH}:" != *":${LOCAL_BIN}:"* ]]; then
    export PATH="${LOCAL_BIN}:${PATH}"
    log_warn "Added ${LOCAL_BIN} to PATH for this session."
    log_warn "To persist: echo 'export PATH=\"\${HOME}/.local/bin:\${PATH}\"' >> ~/.bashrc"
  fi
}

# ── Helper: check command exists, install if a function is provided ───────────
require_cmd() {
  local cmd="$1"
  local install_fn="${2:-}"
  if command -v "${cmd}" &>/dev/null; then
    log_ok "${cmd}: $(command -v "${cmd}") ($(${cmd} --version 2>&1 | head -1))"
    return 0
  fi
  if [[ -n "${install_fn}" ]]; then
    log_warn "${cmd} not found – installing to ${LOCAL_BIN} ..."
    "${install_fn}"
  else
    log_error "${cmd} is required but not installed. Please install it and re-run."
    exit 1
  fi
}

# ── Install functions ─────────────────────────────────────────────────────────
install_kind() {
  curl -fsSL \
    "https://kind.sigs.k8s.io/dl/${KIND_VERSION}/kind-linux-amd64" \
    -o "${LOCAL_BIN}/kind"
  chmod +x "${LOCAL_BIN}/kind"
  log_ok "kind ${KIND_VERSION} installed to ${LOCAL_BIN}/kind"
}

install_kubectl() {
  curl -fsSL \
    "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/amd64/kubectl" \
    -o "${LOCAL_BIN}/kubectl"
  chmod +x "${LOCAL_BIN}/kubectl"
  log_ok "kubectl ${KUBECTL_VERSION} installed to ${LOCAL_BIN}/kubectl"
}

install_helm() {
  local tmpdir
  tmpdir=$(mktemp -d)
  curl -fsSL \
    "https://get.helm.sh/helm-${HELM_VERSION}-linux-amd64.tar.gz" \
    | tar xz --strip-components=1 -C "${tmpdir}" linux-amd64/helm
  mv "${tmpdir}/helm" "${LOCAL_BIN}/helm"
  chmod +x "${LOCAL_BIN}/helm"
  rm -rf "${tmpdir}"
  log_ok "helm ${HELM_VERSION} installed to ${LOCAL_BIN}/helm"
}

# ── Step 1: Prerequisites ─────────────────────────────────────────────────────
check_prerequisites() {
  log_section "Step 1 / 6  Prerequisites"
  ensure_local_bin

  if ! command -v docker &>/dev/null; then
    log_error "Docker is not installed. Install Docker Engine and re-run."
    exit 1
  fi
  if ! docker info &>/dev/null 2>&1; then
    log_error "Docker daemon is not running. Start it and re-run."
    exit 1
  fi
  log_ok "Docker daemon: running"

  require_cmd kind    install_kind
  require_cmd kubectl install_kubectl
  require_cmd helm    install_helm
}

# ── Step 2: Create Kind cluster (idempotent) ──────────────────────────────────
create_cluster() {
  log_section "Step 2 / 6  Kind Cluster"

  if kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
    log_ok "Cluster '${CLUSTER_NAME}' already exists – skipping creation."
  else
    log_info "Creating cluster from ${KIND_CONFIG} ..."
    kind create cluster \
      --name "${CLUSTER_NAME}" \
      --config "${KIND_CONFIG}"
    log_ok "Cluster '${CLUSTER_NAME}' created."
  fi

  kubectl config use-context "kind-${CLUSTER_NAME}"
  log_ok "kubectl context: kind-${CLUSTER_NAME}"

  # Wait for control-plane to be ready
  kubectl wait --for=condition=Ready node \
    --selector='node-role.kubernetes.io/control-plane' \
    --timeout=120s \
    &>/dev/null
  log_ok "Control-plane node is Ready."

  # Apply serving-class label to worker node (mirrors EKS node-pool design)
  local worker_node
  worker_node=$(kubectl get nodes --no-headers \
    -o custom-columns='NAME:.metadata.name' \
    | grep "worker" | head -1 || true)
  if [[ -n "${worker_node}" ]]; then
    kubectl label node "${worker_node}" \
      serving-class=realtime --overwrite &>/dev/null
    log_ok "Worker node '${worker_node}' labeled: serving-class=realtime"
  fi
}

# ── Step 3: Detect WSL2 host IP accessible from Kind pods ────────────────────
detect_host_ip() {
  log_section "Step 3 / 6  WSL2 Host IP Detection"

  # Kind creates a Docker network named 'kind' for inter-node and pod-to-host
  # communication. The gateway of this network is an IP on the WSL2 VM that
  # is directly routable from within any Kind pod.
  #
  # NOTE: vLLM MUST listen on 0.0.0.0 (not 127.0.0.1) for this to work.
  local kind_gateway
  # Extract only the IPv4 gateway (e.g. 172.18.0.1) from the Kind network.
  # docker inspect may return IPv4 + IPv6 gateways on the same line with no
  # separator, so we use grep -oE to pull out the first dotted-quad address.
  kind_gateway=$(docker network inspect kind \
    --format '{{range .IPAM.Config}}{{.Gateway}}{{end}}' 2>/dev/null \
    | grep -oE '([0-9]{1,3}\.){3}[0-9]{1,3}' | head -1 || true)

  if [[ -z "${kind_gateway}" ]]; then
    log_warn "Could not read Kind network gateway; defaulting to 172.18.0.1"
    kind_gateway="172.18.0.1"
  fi
  log_ok "Kind network gateway (host IP from pods): ${kind_gateway}"

  # Warn if the local vLLM config binds only to 127.0.0.1
  local vllm_config="${REPO_ROOT}/configs/local_vllm_config.yaml"
  if [[ -f "${vllm_config}" ]]; then
    local vllm_host
    vllm_host=$(grep -E '^\s+host:' "${vllm_config}" \
      | awk '{print $2}' | tr -d '"' | head -1 || true)
    if [[ "${vllm_host}" == "127.0.0.1" ]]; then
      log_warn "configs/local_vllm_config.yaml binds vLLM to 127.0.0.1."
      log_warn "Kind pods CANNOT reach 127.0.0.1 on the host."
      log_warn "Start vLLM with:  ./start_vllm_server.sh --host 0.0.0.0"
      log_warn "The Prometheus target will remain DOWN until this is done."
    fi
  fi

  echo "${kind_gateway}"
}

# ── Step 4: Deploy kube-prometheus-stack via Helm ────────────────────────────
deploy_prometheus_stack() {
  local host_ip="$1"
  log_section "Step 4 / 6  kube-prometheus-stack (Prometheus + Grafana)"

  helm repo add prometheus-community \
    https://prometheus-community.github.io/helm-charts 2>/dev/null || true
  helm repo update prometheus-community
  log_ok "Helm repo: prometheus-community up to date."

  # Write Helm values to a temp file (the host IP is dynamic)
  # _PROM_VALUES_FILE is global so the EXIT trap can always reference it.
  _PROM_VALUES_FILE=$(mktemp /tmp/prom-values-XXXXXX.yaml)
  trap '[[ -n "${_PROM_VALUES_FILE:-}" ]] && rm -f "${_PROM_VALUES_FILE}" || true' EXIT
  local values_file="${_PROM_VALUES_FILE}"

  cat > "${values_file}" <<EOF
# Auto-generated by scripts/setup_local_env.sh  (do not commit)
# vLLM host IP: ${host_ip}

# ── Grafana ──────────────────────────────────────────────────────────────────
grafana:
  adminPassword: "${GRAFANA_PASSWORD}"
  service:
    type: NodePort
    nodePort: ${GRAFANA_NODEPORT}
  resources:
    requests: { memory: 128Mi, cpu: 100m }
    limits:   { memory: 256Mi, cpu: 200m }
  # Grafana sidecar: watches for ConfigMaps labelled grafana_dashboard=1 in
  # the monitoring namespace and hot-loads the embedded JSON into Grafana.
  sidecar:
    dashboards:
      enabled: true
      label: grafana_dashboard
      labelValue: "1"
      searchNamespace: monitoring
      resource: configmap

# ── Prometheus ───────────────────────────────────────────────────────────────
prometheus:
  service:
    type: NodePort
    nodePort: ${PROMETHEUS_NODEPORT}
  prometheusSpec:
    # Allow Prometheus to discover ServiceMonitors in ALL namespaces,
    # not only those deployed by this Helm chart.
    serviceMonitorSelectorNilUsesHelmValues: false
    podMonitorSelectorNilUsesHelmValues:     false
    serviceMonitorSelector:          {}
    serviceMonitorNamespaceSelector: {}
    retention: 24h
    resources:
      requests: { memory: 512Mi, cpu: 250m }
      limits:   { memory: 1Gi,   cpu: 500m }

    # ── vLLM scrape target ─────────────────────────────────────────────────
    # Targets the vLLM /metrics endpoint running on the WSL2 host, reached
    # via the Kind Docker-network gateway (${host_ip}).
    # Requirement: vLLM must be started with --host 0.0.0.0
    additionalScrapeConfigs:
      - job_name: vllm-local
        scrape_interval: 15s
        scrape_timeout:  10s
        metrics_path:    /metrics
        static_configs:
          - targets:
              - "${host_ip}:${VLLM_METRICS_PORT}"
            labels:
              env:   local
              model: llm-inference

# ── Alertmanager ─────────────────────────────────────────────────────────────
alertmanager:
  alertmanagerSpec:
    resources:
      requests: { memory: 64Mi, cpu: 50m }
      limits:   { memory: 128Mi, cpu: 100m }
EOF

  # Disable internal Kind components that bind to 127.0.0.1 and are
  # unreachable from Prometheus pods via the Docker bridge IP.  These targets
  # are irrelevant for a vLLM-focused testbed and only produce false-positive
  # "connection refused" alerts.
  helm upgrade --install "${HELM_RELEASE}" \
    prometheus-community/kube-prometheus-stack \
    --namespace  "${HELM_NAMESPACE}" \
    --create-namespace \
    --values     "${values_file}" \
    --set kubeControllerManager.enabled=false \
    --set kubeScheduler.enabled=false \
    --set kubeEtcd.enabled=false \
    --set kubeProxy.enabled=false \
    --wait \
    --timeout    10m \
    --atomic
  rm -f "${values_file}" && _PROM_VALUES_FILE=""

  log_ok "kube-prometheus-stack deployed to namespace '${HELM_NAMESPACE}'."
}

# ── Step 5: Verify rollout ────────────────────────────────────────────────────
wait_for_stack() {
  log_section "Step 5 / 6  Rollout Verification"

  kubectl rollout status deployment \
    "${HELM_RELEASE}-grafana" \
    -n "${HELM_NAMESPACE}" \
    --timeout=5m
  log_ok "Grafana: Ready"

  kubectl rollout status statefulset \
    "prometheus-${HELM_RELEASE}-prometheus" \
    -n "${HELM_NAMESPACE}" \
    --timeout=5m
  log_ok "Prometheus: Ready"
}

# ── Step 6: Inject vLLM Capacity Dashboard via Grafana ConfigMap sidecar ──────
inject_grafana_dashboard() {
  log_section "Step 6 / 6  Grafana Dashboard Injection"

  if [[ ! -f "${DASHBOARD_CONFIGMAP}" ]]; then
    log_warn "Dashboard ConfigMap not found at ${DASHBOARD_CONFIGMAP} – skipping injection."
    log_warn "To enable: ensure infrastructure/local/grafana-dashboard-configmap.yaml exists."
    return 0
  fi

  # kubectl apply is idempotent: safe to re-run on every setup invocation.
  kubectl apply -f "${DASHBOARD_CONFIGMAP}" \
    --namespace "${HELM_NAMESPACE}"
  log_ok "ConfigMap 'vllm-capacity-dashboard' applied to namespace '${HELM_NAMESPACE}'."
  log_info "The grafana-sc-dashboard sidecar will detect label grafana_dashboard=1"
  log_info "and hot-load the vLLM Capacity Dashboard within ~30 s."
  log_info "Direct URL: http://localhost:${GRAFANA_NODEPORT}/d/vllm-local-capacity"
}

# ── Summary ───────────────────────────────────────────────────────────────────
print_summary() {
  local host_ip="$1"
  echo ""
  echo -e "${BOLD}${GREEN}╔══════════════════════════════════════════════════════════╗${NC}"
  echo -e "${BOLD}${GREEN}║   Local control plane is UP                              ║${NC}"
  echo -e "${BOLD}${GREEN}╚══════════════════════════════════════════════════════════╝${NC}"
  echo ""
  echo -e "  Grafana dashboard  →  ${CYAN}http://localhost:${GRAFANA_NODEPORT}${NC}"
  echo -e "  Credentials        →  admin / ${GRAFANA_PASSWORD}"
  echo -e "  vLLM dashboard     →  ${CYAN}http://localhost:${GRAFANA_NODEPORT}/d/vllm-local-capacity${NC}"
  echo ""
  echo -e "  Prometheus UI      →  ${CYAN}http://localhost:${PROMETHEUS_NODEPORT}${NC}"
  echo ""
  echo -e "  vLLM scrape target →  ${CYAN}${host_ip}:${VLLM_METRICS_PORT}${NC}"
  echo -e "  ${YELLOW}Start vLLM with:   ./start_vllm_server.sh --host 0.0.0.0${NC}"
  echo ""
  echo -e "  Verify stack       →  ${CYAN}bash tests/verify_control_plane.sh${NC}"
  echo -e "  Tear down          →  ${CYAN}bash scripts/teardown_local_env.sh${NC}"
  echo -e "  Full docs          →  ${CYAN}docs/local_kubernetes.md${NC}"
  echo ""
}

# ── Entrypoint ────────────────────────────────────────────────────────────────
main() {
  check_prerequisites
  create_cluster
  local host_ip
  host_ip=$(detect_host_ip)
  deploy_prometheus_stack "${host_ip}"
  wait_for_stack
  inject_grafana_dashboard
  print_summary "${host_ip}"
}

main "$@"
