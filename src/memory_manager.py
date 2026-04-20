"""
memory_manager.py
=================
Utilities for GPU / Neuron memory monitoring, VRAM budget enforcement, and
process-level resource isolation for LLM inference workloads.

Key features
------------
* ``VRAMBudget``      – dataclass encoding the allowed VRAM allocation policy.
* ``MemoryMonitor``   – lightweight wrapper around ``py3nvml`` / ``pynvml`` for
                        real-time GPU stats and soft/hard budget enforcement.
* ``ProcessIsolator`` – helpers to pin an inference process to specific GPU
                        devices and restrict peer-to-peer memory access.
* ``NeuronMemoryInfo``– reads Neuron device memory via the neuron-monitor CLI
                        (available when running on AWS TRN1/INF2 instances).

All public functions degrade gracefully when the relevant hardware or SDK is
not available (raises ``RuntimeWarning`` rather than crashing).
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
import warnings
from dataclasses import dataclass, field
from typing import Generator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Availability guards
# ---------------------------------------------------------------------------

try:
    import pynvml  # type: ignore[import-untyped]

    _NVML_AVAILABLE = True
except ImportError:
    _NVML_AVAILABLE = False
    logger.debug("pynvml not available – NVIDIA GPU memory monitoring disabled.")

try:
    import psutil  # type: ignore[import-untyped]

    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False
    logger.debug("psutil not available – CPU/RAM monitoring disabled.")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class GPUMemorySnapshot:
    """Point-in-time memory statistics for a single GPU device."""

    device_index: int
    device_name: str
    total_bytes: int
    used_bytes: int
    free_bytes: int
    timestamp: float = field(default_factory=time.time)

    @property
    def total_mb(self) -> float:
        return self.total_bytes / 1024**2

    @property
    def used_mb(self) -> float:
        return self.used_bytes / 1024**2

    @property
    def free_mb(self) -> float:
        return self.free_bytes / 1024**2

    @property
    def utilization_pct(self) -> float:
        return 100.0 * self.used_bytes / self.total_bytes if self.total_bytes else 0.0

    def __str__(self) -> str:
        return (
            f"GPU {self.device_index} ({self.device_name}): "
            f"{self.used_mb:.0f} / {self.total_mb:.0f} MB used "
            f"({self.utilization_pct:.1f}%)"
        )


@dataclass
class VRAMBudget:
    """Policy object describing the maximum VRAM a workload may consume."""

    max_utilization_pct: float = 90.0   # Soft limit – emit warning above this
    hard_limit_pct: float = 95.0        # Hard limit – raise RuntimeError above this
    reserved_mb: float = 512.0          # Always-reserved headroom in MiB
    swap_space_gb: float = 4.0          # CPU swap-space fallback in GiB

    def check(self, snapshot: GPUMemorySnapshot) -> None:
        """
        Evaluate *snapshot* against the budget policy.

        Raises
        ------
        RuntimeError
            When VRAM utilisation exceeds ``hard_limit_pct``.
        """
        util = snapshot.utilization_pct
        if util >= self.hard_limit_pct:
            raise RuntimeError(
                f"[MemoryManager] GPU {snapshot.device_index} VRAM utilisation "
                f"{util:.1f}% exceeds hard limit {self.hard_limit_pct}%. "
                "Consider reducing max_model_len, batch size, or enabling "
                "more aggressive quantisation."
            )
        if util >= self.max_utilization_pct:
            warnings.warn(
                f"[MemoryManager] GPU {snapshot.device_index} VRAM utilisation "
                f"{util:.1f}% exceeded soft limit {self.max_utilization_pct}%.",
                RuntimeWarning,
                stacklevel=2,
            )


# ---------------------------------------------------------------------------
# MemoryMonitor
# ---------------------------------------------------------------------------


class MemoryMonitor:
    """
    Real-time GPU memory monitor backed by NVML.

    Parameters
    ----------
    device_indices:
        GPU device indices to monitor.  Defaults to all visible GPUs.
    budget:
        VRAM budget policy applied on each poll.
    poll_interval_seconds:
        How often to poll GPU stats when using ``watch()``.
    """

    def __init__(
        self,
        device_indices: list[int] | None = None,
        budget: VRAMBudget | None = None,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        self.budget = budget or VRAMBudget()
        self.poll_interval = poll_interval_seconds
        self._initialized = False

        if not _NVML_AVAILABLE:
            warnings.warn(
                "[MemoryMonitor] pynvml not installed. "
                "Install py3nvml to enable GPU monitoring.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._device_indices: list[int] = []
            return

        try:
            pynvml.nvmlInit()
            self._initialized = True
            device_count = pynvml.nvmlDeviceGetCount()
            if device_indices is None:
                self._device_indices = list(range(device_count))
            else:
                self._device_indices = [i for i in device_indices if i < device_count]
        except pynvml.NVMLError as exc:
            warnings.warn(
                f"[MemoryMonitor] NVML initialisation failed: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            self._device_indices = []

    def __del__(self) -> None:
        if self._initialized and _NVML_AVAILABLE:
            try:
                pynvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------
    # Snapshot helpers
    # ------------------------------------------------------------------

    def snapshot(self, device_index: int) -> GPUMemorySnapshot:
        """Return a current memory snapshot for *device_index*."""
        if not self._initialized:
            return GPUMemorySnapshot(
                device_index=device_index,
                device_name="unknown",
                total_bytes=0,
                used_bytes=0,
                free_bytes=0,
            )
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        name_bytes = pynvml.nvmlDeviceGetName(handle)
        name = name_bytes.decode() if isinstance(name_bytes, bytes) else name_bytes
        return GPUMemorySnapshot(
            device_index=device_index,
            device_name=name,
            total_bytes=info.total,
            used_bytes=info.used,
            free_bytes=info.free,
        )

    def all_snapshots(self) -> list[GPUMemorySnapshot]:
        """Return current snapshots for all monitored devices."""
        return [self.snapshot(i) for i in self._device_indices]

    def check_budgets(self) -> None:
        """Poll all devices and enforce the VRAM budget policy."""
        for snap in self.all_snapshots():
            self.budget.check(snap)

    def log_stats(self) -> None:
        """Log current memory stats at INFO level."""
        for snap in self.all_snapshots():
            logger.info(str(snap))

    # ------------------------------------------------------------------
    # Continuous monitoring
    # ------------------------------------------------------------------

    def watch(self, max_iterations: int | None = None) -> Generator[list[GPUMemorySnapshot], None, None]:
        """
        Yield memory snapshots repeatedly until *max_iterations* is reached
        or a ``KeyboardInterrupt`` / budget hard-limit is raised.

        Example
        -------
        ::

            monitor = MemoryMonitor(budget=VRAMBudget(hard_limit_pct=95))
            for snapshots in monitor.watch(max_iterations=60):
                for snap in snapshots:
                    print(snap)
        """
        iterations = 0
        while max_iterations is None or iterations < max_iterations:
            snapshots = self.all_snapshots()
            for snap in snapshots:
                self.budget.check(snap)
            yield snapshots
            iterations += 1
            time.sleep(self.poll_interval)


# ---------------------------------------------------------------------------
# ProcessIsolator
# ---------------------------------------------------------------------------


class ProcessIsolator:
    """
    Pin the current process to specific GPU devices using CUDA environment
    variables, and optionally restrict peer-to-peer (P2P) access between
    device groups.

    This is useful when running multiple model-server replicas on the same
    physical host and you need strict resource isolation.
    """

    @staticmethod
    def pin_to_devices(device_indices: list[int]) -> None:
        """
        Restrict GPU visibility to *device_indices* by setting
        ``CUDA_VISIBLE_DEVICES``.

        Must be called **before** importing torch or initialising CUDA.
        """
        devices_str = ",".join(str(i) for i in device_indices)
        os.environ["CUDA_VISIBLE_DEVICES"] = devices_str
        logger.info("[ProcessIsolator] CUDA_VISIBLE_DEVICES=%s", devices_str)

    @staticmethod
    def disable_peer_access() -> None:
        """Disable CUDA peer access (P2P) between all visible GPUs."""
        os.environ["CUDA_P2P_DISABLE"] = "1"
        logger.info("[ProcessIsolator] CUDA P2P access disabled.")

    @staticmethod
    def set_memory_fraction(fraction: float) -> None:
        """
        Configure PyTorch to limit per-device VRAM to *fraction* of total
        capacity.  Has no effect when PyTorch is not installed.

        Parameters
        ----------
        fraction:
            A value in (0.0, 1.0] representing the maximum fraction of each
            GPU's memory that this process may use.
        """
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"fraction must be in (0, 1], got {fraction}")
        try:
            import torch  # type: ignore[import-untyped]  # noqa: PLC0415

            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    torch.cuda.set_per_process_memory_fraction(fraction, device=i)
                    logger.info(
                        "[ProcessIsolator] GPU %d memory fraction set to %.2f", i, fraction
                    )
        except ImportError:
            warnings.warn(
                "[ProcessIsolator] torch not installed – set_memory_fraction skipped.",
                RuntimeWarning,
                stacklevel=2,
            )

    @staticmethod
    def pin_cpu_affinity(cpu_cores: list[int]) -> None:
        """
        Pin the current process to specific CPU cores to reduce NUMA
        cross-socket traffic.
        """
        if not _PSUTIL_AVAILABLE:
            warnings.warn(
                "[ProcessIsolator] psutil not installed – CPU affinity unchanged.",
                RuntimeWarning,
                stacklevel=2,
            )
            return
        proc = psutil.Process()
        proc.cpu_affinity(cpu_cores)
        logger.info("[ProcessIsolator] CPU affinity pinned to cores %s", cpu_cores)


# ---------------------------------------------------------------------------
# Neuron memory info (AWS TRN1 / INF2)
# ---------------------------------------------------------------------------


@dataclass
class NeuronMemorySnapshot:
    """Memory snapshot for an AWS Neuron device core."""

    neuron_core_index: int
    total_bytes: int
    used_bytes: int
    timestamp: float = field(default_factory=time.time)

    @property
    def total_mb(self) -> float:
        return self.total_bytes / 1024**2

    @property
    def used_mb(self) -> float:
        return self.used_bytes / 1024**2

    @property
    def utilization_pct(self) -> float:
        return 100.0 * self.used_bytes / self.total_bytes if self.total_bytes else 0.0


def get_neuron_memory_snapshots() -> list[NeuronMemorySnapshot]:
    """
    Query AWS Neuron device memory via the ``neuron-monitor`` CLI tool.

    Returns an empty list when not running on a Neuron-capable instance or
    when the ``neuron-monitor`` tool is not installed.
    """
    try:
        result = subprocess.run(
            ["neuron-monitor", "--stats-once"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return []
        import json  # noqa: PLC0415

        stats = json.loads(result.stdout)
        snapshots: list[NeuronMemorySnapshot] = []
        for core in stats.get("neuron_runtime_data", []):
            for idx, mem in enumerate(core.get("neuron_memory", [])):
                snapshots.append(
                    NeuronMemorySnapshot(
                        neuron_core_index=idx,
                        total_bytes=mem.get("total", 0),
                        used_bytes=mem.get("used", 0),
                    )
                )
        return snapshots
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception):  # noqa: BLE001
        return []


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def create_monitor_from_config(config: dict) -> MemoryMonitor:
    """
    Build a ``MemoryMonitor`` from a vLLM YAML config dict.

    Expected config keys (all optional with sensible defaults)::

        engine:
          gpu_memory_utilization: 0.90
          swap_space: 4

    Parameters
    ----------
    config:
        Parsed YAML config (the full config file dict).
    """
    gpu_util = config.get("engine", {}).get("gpu_memory_utilization", 0.90)
    swap_space = config.get("engine", {}).get("swap_space", 4)

    budget = VRAMBudget(
        max_utilization_pct=gpu_util * 100,
        hard_limit_pct=min(gpu_util * 100 + 5.0, 99.0),
        swap_space_gb=float(swap_space),
    )
    return MemoryMonitor(budget=budget)
