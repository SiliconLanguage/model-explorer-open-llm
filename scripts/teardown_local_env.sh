#!/usr/bin/env bash
# =============================================================================
# scripts/teardown_local_env.sh
#
# Cleanly removes the local Kind cluster and all associated Helm releases.
# Idempotent: safe to run even if the cluster does not exist.
#
# Usage:
#   bash scripts/teardown_local_env.sh
# =============================================================================
set -euo pipefail

readonly CLUSTER_NAME="llm-local"
readonly HELM_RELEASE="kube-prometheus-stack"
readonly HELM_NAMESPACE="monitoring"
readonly LOCAL_BIN="${HOME}/.local/bin"

CYAN='\033[0;36m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BOLD='\033[1m'; NC='\033[0m'

log_info() { echo -e "${CYAN}[INFO]${NC}  $*"; }
log_ok()   { echo -e "${GREEN}[OK]${NC}    $*"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC}  $*"; }

export PATH="${LOCAL_BIN}:${PATH}"

echo -e "\n${BOLD}${CYAN}══════════  Teardown: ${CLUSTER_NAME}  ══════════${NC}\n"

# ── 1. Uninstall Helm release (while cluster is still reachable) ──────────────
if kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
  if kubectl config use-context "kind-${CLUSTER_NAME}" &>/dev/null 2>&1; then
    if helm status "${HELM_RELEASE}" -n "${HELM_NAMESPACE}" &>/dev/null 2>&1; then
      log_info "Uninstalling Helm release '${HELM_RELEASE}' ..."
      helm uninstall "${HELM_RELEASE}" \
        -n "${HELM_NAMESPACE}" \
        --wait \
        --timeout 3m \
        || true
      log_ok "Helm release '${HELM_RELEASE}' removed."
    else
      log_warn "Helm release '${HELM_RELEASE}' not found – skipping."
    fi
  fi
fi

# ── 2. Delete the Kind cluster ────────────────────────────────────────────────
if kind get clusters 2>/dev/null | grep -qx "${CLUSTER_NAME}"; then
  log_info "Deleting Kind cluster '${CLUSTER_NAME}' ..."
  kind delete cluster --name "${CLUSTER_NAME}"
  log_ok "Cluster '${CLUSTER_NAME}' deleted."
else
  log_warn "Cluster '${CLUSTER_NAME}' does not exist – nothing to delete."
fi

# ── 3. Remove stale kubectl context ──────────────────────────────────────────
if kubectl config get-contexts "kind-${CLUSTER_NAME}" &>/dev/null 2>&1; then
  kubectl config delete-context "kind-${CLUSTER_NAME}" || true
  log_ok "kubectl context 'kind-${CLUSTER_NAME}' removed."
fi

# ── 4. Clean up temp files ────────────────────────────────────────────────────
rm -f /tmp/prom-values-*.yaml 2>/dev/null || true

echo ""
echo -e "${GREEN}Teardown complete.${NC}"
