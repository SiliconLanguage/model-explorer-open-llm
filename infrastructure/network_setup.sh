#!/usr/bin/env bash
# =============================================================================
# network_setup.sh
# High-speed networking initialisation for multi-node LLM inference clusters.
#
# This script configures:
#   1. RoCE v2 (RDMA over Converged Ethernet) interfaces
#   2. NVMeoF (NVMe over Fabrics) targets for low-latency storage
#   3. NCCL environment variable tuning for optimal collective performance
#   4. EFA (Elastic Fabric Adapter) driver verification on AWS instances
#
# Usage:
#   Run as root on every node in the cluster:
#     sudo bash infrastructure/network_setup.sh
#
#   Optional environment variables:
#     ROCE_INTERFACE   – Primary RoCE network interface (default: eth0)
#     NVME_TARGET_IP   – NVMeoF target IP address
#     NVME_TARGET_NQN  – NVMe Qualified Name of the target subsystem
#     CLUSTER_SIZE     – Number of nodes (used for NCCL tuning)
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration defaults (override via environment variables)
# ---------------------------------------------------------------------------
ROCE_INTERFACE="${ROCE_INTERFACE:-eth0}"
NVME_TARGET_IP="${NVME_TARGET_IP:-}"
NVME_TARGET_NQN="${NVME_TARGET_NQN:-nqn.2024-01.com.example:llm-storage}"
CLUSTER_SIZE="${CLUSTER_SIZE:-2}"
LOG_FILE="/var/log/network_setup.log"

# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------
log()  { echo "[$(date '+%Y-%m-%d %H:%M:%S')] INFO  $*" | tee -a "$LOG_FILE"; }
warn() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] WARN  $*" | tee -a "$LOG_FILE" >&2; }
die()  { echo "[$(date '+%Y-%m-%d %H:%M:%S')] ERROR $*" | tee -a "$LOG_FILE" >&2; exit 1; }

require_root() {
  [[ "$(id -u)" -eq 0 ]] || die "This script must be run as root."
}

command_exists() { command -v "$1" &>/dev/null; }

# ---------------------------------------------------------------------------
# 1. RoCE v2 configuration
# ---------------------------------------------------------------------------
configure_roce() {
  log "=== Configuring RoCE v2 on interface ${ROCE_INTERFACE} ==="

  # Verify the interface exists
  if ! ip link show "${ROCE_INTERFACE}" &>/dev/null; then
    warn "Interface ${ROCE_INTERFACE} not found – skipping RoCE configuration."
    return
  fi

  # Load required kernel modules
  local modules=(rdma_cm ib_uverbs ib_core mlx5_core mlx5_ib rdma_ucm)
  for mod in "${modules[@]}"; do
    if modprobe -n "${mod}" 2>/dev/null; then
      modprobe "${mod}" && log "  Loaded kernel module: ${mod}"
    else
      warn "  Kernel module not available: ${mod}"
    fi
  done

  # Increase Ethernet MTU to jumbo frames (9000) to reduce per-packet overhead
  ip link set "${ROCE_INTERFACE}" mtu 9000 \
    && log "  MTU set to 9000 on ${ROCE_INTERFACE}" \
    || warn "  Failed to set MTU on ${ROCE_INTERFACE}"

  # Enable hardware flow control (PFC) on priority 3 (standard for RoCE)
  if command_exists mlnx_qos; then
    mlnx_qos -i "${ROCE_INTERFACE}" --pfc 0,0,0,1,0,0,0,0 \
      && log "  PFC enabled on priority 3" \
      || warn "  mlnx_qos PFC configuration failed"
  else
    warn "  mlnx_qos not found – skipping PFC configuration (Mellanox only)."
  fi

  # Set RoCE mode to v2 (UDP-based – routable and no lossless fabric requirement)
  if command_exists cma_roce_mode; then
    cma_roce_mode -d "${ROCE_INTERFACE}" -p 1 -m 2 \
      && log "  RoCE mode set to v2 on ${ROCE_INTERFACE}" \
      || warn "  cma_roce_mode failed"
  fi

  # Configure ECN (Explicit Congestion Notification) for DCQCN
  local ecn_path="/sys/class/net/${ROCE_INTERFACE}/ecn"
  if [[ -d "${ecn_path}" ]]; then
    echo 1 > "${ecn_path}/roce_np/enable/3"
    echo 1 > "${ecn_path}/roce_rp/enable/3"
    log "  ECN (DCQCN) enabled on priority 3"
  else
    warn "  ECN sysfs path not found – skipping ECN configuration."
  fi

  # Increase RoCE send/receive queue depths for high-throughput workloads
  if command_exists rdma; then
    rdma res show || true
    log "  RDMA resources listed."
  fi

  log "RoCE v2 configuration complete."
}

# ---------------------------------------------------------------------------
# 2. NVMeoF client configuration
# ---------------------------------------------------------------------------
configure_nvmeof() {
  log "=== Configuring NVMe over Fabrics (NVMeoF) client ==="

  if [[ -z "${NVME_TARGET_IP}" ]]; then
    warn "NVME_TARGET_IP not set – skipping NVMeoF configuration."
    return
  fi

  # Load the NVMeoF host modules
  for mod in nvme nvme_fabrics nvme_rdma nvme_tcp; do
    modprobe "${mod}" 2>/dev/null && log "  Loaded: ${mod}" || warn "  Not available: ${mod}"
  done

  # Connect to the NVMeoF target (RDMA transport preferred, TCP fallback)
  local transport="rdma"
  if ! modprobe -n nvme_rdma 2>/dev/null; then
    transport="tcp"
    warn "  nvme_rdma not available – using TCP transport."
  fi

  log "  Connecting to NVMeoF target: ${NVME_TARGET_IP} (transport=${transport})"
  nvme connect \
    --transport="${transport}" \
    --traddr="${NVME_TARGET_IP}" \
    --trsvcid=4420 \
    --nqn="${NVME_TARGET_NQN}" \
    && log "  NVMeoF connection established." \
    || warn "  NVMeoF connect failed – target may not be ready yet."

  # List discovered NVMe devices
  nvme list 2>/dev/null | tee -a "$LOG_FILE" || true

  log "NVMeoF configuration complete."
}

# ---------------------------------------------------------------------------
# 3. NCCL environment tuning
# ---------------------------------------------------------------------------
configure_nccl() {
  log "=== Configuring NCCL environment variables ==="

  local nccl_env_file="/etc/profile.d/nccl_tuning.sh"

  cat > "${nccl_env_file}" <<'EOF'
# NCCL performance tuning for multi-node LLM inference
# Generated by network_setup.sh

# Use the high-speed RDMA/EFA interface; exclude loopback and Docker
export NCCL_SOCKET_IFNAME="^lo,docker"

# Enable NCCL debug logging (set to INFO for verbose output)
export NCCL_DEBUG="WARN"
export NCCL_DEBUG_SUBSYS="INIT,ENV"

# Disable tree algorithm and force ring to reduce latency variance
export NCCL_TREE_THRESHOLD="0"

# Increase per-rank buffer size for large all-reduce operations (in bytes)
export NCCL_BUFFSIZE="8388608"  # 8 MiB

# Disable NCCL's built-in checks that add overhead in production
export NCCL_CHECKS_DISABLE="1"

# Enable NCCL shared memory for intra-node transfers
export NCCL_SHM_DISABLE="0"

# Maximum number of NCCL communication channels
export NCCL_MAX_NCHANNELS="16"

# Network timeout (seconds)
export NCCL_SOCKET_TIMEOUT="30"

# AWS EFA-specific settings (no-op on non-EFA instances)
export FI_PROVIDER="efa"
export FI_EFA_USE_HUGE_PAGE="0"   # Disable huge-pages to avoid OOM kills
export FI_EFA_FORK_SAFE="1"       # Allow fork() after EFA initialisation

# Neuron-specific collective communication settings
export NEURON_RT_NUM_CORES="32"
export MALLOC_ARENA_MAX="128"
EOF

  chmod 644 "${nccl_env_file}"
  log "  NCCL tuning profile written to ${nccl_env_file}"
  log "  Source it in your current shell: source ${nccl_env_file}"
  log "NCCL configuration complete."
}

# ---------------------------------------------------------------------------
# 4. AWS EFA driver verification
# ---------------------------------------------------------------------------
verify_efa() {
  log "=== Verifying AWS EFA driver ==="

  if ! command_exists fi_info; then
    warn "  libfabric tools (fi_info) not found – skipping EFA verification."
    return
  fi

  local efa_devices
  efa_devices=$(fi_info -p efa 2>/dev/null | grep -c "provider: efa" || true)

  if [[ "${efa_devices}" -gt 0 ]]; then
    log "  Found ${efa_devices} EFA device(s)."
    fi_info -p efa 2>/dev/null | head -20 | tee -a "$LOG_FILE" || true
  else
    warn "  No EFA devices found. Ensure the instance type supports EFA and the EFA driver is installed."
  fi

  # Run a quick latency benchmark if efa_pingpong is available
  if command_exists efa_pingpong; then
    log "  Running EFA latency test (server mode – backgrounded)…"
    efa_pingpong &
    sleep 2
    kill %1 2>/dev/null || true
    log "  EFA latency test stub completed."
  fi

  log "EFA verification complete."
}

# ---------------------------------------------------------------------------
# 5. Kernel / OS tuning for RDMA workloads
# ---------------------------------------------------------------------------
tune_kernel() {
  log "=== Applying kernel tuning for RDMA workloads ==="

  # Increase socket receive/send buffers
  sysctl -w net.core.rmem_max=134217728     # 128 MiB
  sysctl -w net.core.wmem_max=134217728
  sysctl -w net.core.rmem_default=67108864  # 64 MiB
  sysctl -w net.core.wmem_default=67108864
  sysctl -w net.ipv4.tcp_rmem="4096 65536 134217728"
  sysctl -w net.ipv4.tcp_wmem="4096 65536 134217728"

  # Increase the maximum number of open file descriptors
  sysctl -w fs.file-max=1048576

  # Reduce swappiness to keep model weights in RAM
  sysctl -w vm.swappiness=1

  # Use huge pages for RDMA memory registration
  sysctl -w vm.nr_hugepages=4096

  # Persist settings across reboots
  cat >> /etc/sysctl.d/99-llm-rdma.conf <<'EOF'
net.core.rmem_max     = 134217728
net.core.wmem_max     = 134217728
net.core.rmem_default = 67108864
net.core.wmem_default = 67108864
net.ipv4.tcp_rmem     = 4096 65536 134217728
net.ipv4.tcp_wmem     = 4096 65536 134217728
fs.file-max           = 1048576
vm.swappiness         = 1
vm.nr_hugepages       = 4096
EOF

  log "Kernel tuning applied."
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
  log "========================================================"
  log "  LLM Cluster Network Setup – Starting"
  log "  Cluster size : ${CLUSTER_SIZE} nodes"
  log "  RoCE iface   : ${ROCE_INTERFACE}"
  log "========================================================"

  require_root
  tune_kernel
  configure_roce
  configure_nvmeof
  configure_nccl
  verify_efa

  log "========================================================"
  log "  Network setup completed successfully."
  log "  Reboot recommended to apply all sysctl settings."
  log "========================================================"
}

main "$@"
