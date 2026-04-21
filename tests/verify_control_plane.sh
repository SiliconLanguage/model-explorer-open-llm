#!/usr/bin/env bash
# =============================================================================
# tests/verify_control_plane.sh
#
# Automated health-check for the local Kind + kube-prometheus-stack.
# Run this after setup_local_env.sh completes.
#
# Checks performed:
#   1. All Kubernetes nodes are Ready.
#   2. Prometheus, Grafana, and Alertmanager pods are Running.
#   3. The vLLM scrape target exists in Prometheus and reports its health.
#
# Exit codes:
#   0 – All hard checks passed (vLLM DOWN is a WARNING, not a failure,
#       because the cluster can be healthy before vLLM is started).
#   1 – One or more hard checks failed.
#
# Usage:
#   bash tests/verify_control_plane.sh
# =============================================================================
set -euo pipefail

readonly CLUSTER_NAME="llm-local"
readonly HELM_NAMESPACE="monitoring"
readonly PROMETHEUS_NODEPORT=30900
readonly PROMETHEUS_URL="http://localhost:${PROMETHEUS_NODEPORT}"
readonly LOCAL_BIN="${HOME}/.local/bin"
readonly NODE_READY_TIMEOUT=120   # seconds
readonly POD_READY_TIMEOUT=120    # seconds
readonly PROM_MAX_RETRIES=8
readonly PROM_RETRY_INTERVAL=5    # seconds

export PATH="${LOCAL_BIN}:${PATH}"

# ── Logging ───────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'

log_pass()    { echo -e "  ${GREEN}[PASS]${NC} $*"; }
log_fail()    { echo -e "  ${RED}[FAIL]${NC} $*"; }
log_warn()    { echo -e "  ${YELLOW}[WARN]${NC} $*"; }
log_info()    { echo -e "  ${CYAN}[INFO]${NC} $*"; }
log_section() { echo -e "\n${BOLD}${CYAN}── $* ──${NC}"; }

FAILURES=0
fail() { log_fail "$*"; (( FAILURES++ )) || true; }

# ═══════════════════════════════════════════════════════════════════════════════
# CHECK 1 – Kubernetes Node Health
# ═══════════════════════════════════════════════════════════════════════════════
log_section "1 / 3  Kubernetes Node Health"

if ! kubectl config use-context "kind-${CLUSTER_NAME}" &>/dev/null 2>&1; then
  fail "kubectl context 'kind-${CLUSTER_NAME}' not found. Run: bash scripts/setup_local_env.sh"
  echo -e "\n${RED}Cannot continue without a reachable cluster. Exiting.${NC}"
  exit 1
fi
log_info "kubectl context: kind-${CLUSTER_NAME}"

log_info "Waiting up to ${NODE_READY_TIMEOUT}s for all nodes to be Ready ..."
if kubectl wait \
     --for=condition=Ready \
     node --all \
     --timeout="${NODE_READY_TIMEOUT}s" \
     &>/dev/null; then

  while IFS= read -r line; do
    log_pass "Node: ${line}"
  done < <(kubectl get nodes --no-headers \
    -o custom-columns='NAME:.metadata.name,ROLE:.metadata.labels.node-role\.kubernetes\.io/control-plane,STATUS:.status.conditions[-1].type,VERSION:.status.nodeInfo.kubeletVersion' \
    2>/dev/null)
else
  fail "One or more nodes did not become Ready within ${NODE_READY_TIMEOUT}s."
  kubectl get nodes
fi

# ═══════════════════════════════════════════════════════════════════════════════
# CHECK 2 – Observability Stack Pods
# ═══════════════════════════════════════════════════════════════════════════════
log_section "2 / 3  Observability Stack Pod Health"

check_pod() {
  local label="$1"
  local display_name="$2"

  log_info "Waiting up to ${POD_READY_TIMEOUT}s for ${display_name} ..."
  if kubectl wait pod \
       --for=condition=Ready \
       -n "${HELM_NAMESPACE}" \
       -l "${label}" \
       --timeout="${POD_READY_TIMEOUT}s" \
       &>/dev/null; then

    local pod_name
    pod_name=$(kubectl get pods -n "${HELM_NAMESPACE}" \
      -l "${label}" --no-headers \
      -o custom-columns='NAME:.metadata.name' \
      | head -1)
    log_pass "${display_name}: Ready  (${pod_name})"
  else
    fail "${display_name} pod did not become Ready within ${POD_READY_TIMEOUT}s."
    kubectl get pods -n "${HELM_NAMESPACE}" -l "${label}" || true
  fi
}

check_pod "app.kubernetes.io/name=prometheus"   "Prometheus"
check_pod "app.kubernetes.io/name=grafana"      "Grafana"
check_pod "app.kubernetes.io/name=alertmanager" "Alertmanager"

# ═══════════════════════════════════════════════════════════════════════════════
# CHECK 3 – vLLM Scrape Target in Prometheus
# ═══════════════════════════════════════════════════════════════════════════════
log_section "3 / 3  vLLM Scrape Target (Prometheus API)"

log_info "Querying ${PROMETHEUS_URL}/api/v1/targets ..."

targets_json=""
for attempt in $(seq 1 "${PROM_MAX_RETRIES}"); do
  if targets_json=$(curl -sf \
       --connect-timeout 5 \
       --max-time 10 \
       "${PROMETHEUS_URL}/api/v1/targets" 2>/dev/null); then
    break
  fi
  log_info "Prometheus not yet reachable (attempt ${attempt}/${PROM_MAX_RETRIES}) – retrying in ${PROM_RETRY_INTERVAL}s ..."
  sleep "${PROM_RETRY_INTERVAL}"
  targets_json=""
done

if [[ -z "${targets_json}" ]]; then
  fail "Cannot reach Prometheus at ${PROMETHEUS_URL}."
  fail "Ensure NodePort ${PROMETHEUS_NODEPORT} is mapped and Prometheus is Running."
  # Still report final totals below
else
  # Write to temp file so Python can read it without heredoc/pipe conflicts
  tmpjson=$(mktemp /tmp/prom-targets-XXXXXX.json)
  trap 'rm -f "${tmpjson}"' EXIT
  printf '%s' "${targets_json}" > "${tmpjson}"

  python3 - "${tmpjson}" <<'PYEOF'
import sys, json

with open(sys.argv[1]) as fh:
    data = json.load(fh)

active = data.get("data", {}).get("activeTargets", [])
vllm_targets = [
    t for t in active
    if "vllm" in t.get("labels", {}).get("job", "")
]

GREEN  = "\033[0;32m"
YELLOW = "\033[1;33m"
RED    = "\033[0;31m"
CYAN   = "\033[0;36m"
NC     = "\033[0m"

if not vllm_targets:
    print(f"  {RED}[FAIL]{NC} No vLLM scrape target found in Prometheus.")
    print(f"         Did setup_local_env.sh complete without errors?")
    sys.exit(1)

for t in vllm_targets:
    health     = t.get("health", "unknown")
    scrape_url = t.get("scrapeUrl", "?")
    last_err   = t.get("lastError", "")
    last_scrape = t.get("lastScrape", "never")

    if health == "up":
        print(f"  {GREEN}[PASS]{NC} vLLM target is UP")
        print(f"         URL          : {scrape_url}")
        print(f"         Last scrape  : {last_scrape}")
    else:
        print(f"  {YELLOW}[WARN]{NC} vLLM target is '{health}'")
        print(f"         URL          : {scrape_url}")
        if last_err:
            print(f"         Last error   : {last_err}")
        print(f"  {CYAN}[INFO]{NC} Is vLLM running with --host 0.0.0.0?")
        print(f"         Run: ./start_vllm_server.sh --host 0.0.0.0")
        # Health = DOWN is a WARNING (cluster is configured correctly;
        # vLLM just isn't running yet). Do NOT exit with code 1.

sys.exit(0)
PYEOF
fi

# ═══════════════════════════════════════════════════════════════════════════════
# Final report
# ═══════════════════════════════════════════════════════════════════════════════
echo ""
if [[ "${FAILURES}" -eq 0 ]]; then
  echo -e "${GREEN}${BOLD}All checks passed.${NC}"
  echo -e "Grafana   → http://localhost:30300  (admin / admin)"
  echo -e "Prometheus→ http://localhost:30900"
  exit 0
else
  echo -e "${RED}${BOLD}${FAILURES} check(s) failed. Review output above.${NC}"
  exit 1
fi
