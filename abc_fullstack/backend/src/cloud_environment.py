"""
src/cloud_environment.py
========================
Defines the data models for the cloud infrastructure:
  - VirtualMachine  : resource demand profile of a single VM
  - PhysicalHost    : capacity and state of a physical server
  - CloudEnvironment: container that generates and manages the full fleet

This module is pure data modelling — no algorithm logic resides here.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional
import logging

from config.settings import CLOUD, EXPERIMENT

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class VirtualMachine:
    """Represents a single Virtual Machine with its resource requirements."""
    vm_id: int
    cpu_demand: float         # CPU units required
    mem_demand: float         # Memory (GB) required
    bw_demand: float          # Bandwidth (Mbps) required
    storage_demand: float     # Storage (GB) required
    priority: int = 1         # 1=Low, 2=Medium, 3=High (affects SLA weight)
    vm_type: str = "general"  # "general" | "compute" | "memory" | "io"

    def __repr__(self) -> str:
        return (f"VM(id={self.vm_id}, cpu={self.cpu_demand}, "
                f"mem={self.mem_demand}, bw={self.bw_demand}, type={self.vm_type})")

    @property
    def demand_vector(self) -> np.ndarray:
        """Return resource demands as a numpy array [cpu, mem, bw, storage]."""
        return np.array([self.cpu_demand, self.mem_demand,
                         self.bw_demand, self.storage_demand])


@dataclass
class PhysicalHost:
    """Represents a physical server with fixed capacity."""
    host_id: int
    cpu_capacity: float
    mem_capacity: float
    bw_capacity: float
    storage_capacity: float
    idle_power: float         # Watts at 0% utilisation
    max_power: float          # Watts at 100% utilisation
    is_active: bool = False   # Whether host has any VMs

    # Runtime state (populated during allocation)
    allocated_cpu: float = 0.0
    allocated_mem: float = 0.0
    allocated_bw: float = 0.0
    allocated_storage: float = 0.0
    hosted_vms: List[int] = field(default_factory=list)

    def reset(self):
        """Reset allocation state."""
        self.allocated_cpu = 0.0
        self.allocated_mem = 0.0
        self.allocated_bw = 0.0
        self.allocated_storage = 0.0
        self.hosted_vms = []
        self.is_active = False

    @property
    def cpu_utilisation(self) -> float:
        return self.allocated_cpu / self.cpu_capacity if self.cpu_capacity > 0 else 0.0

    @property
    def mem_utilisation(self) -> float:
        return self.allocated_mem / self.mem_capacity if self.mem_capacity > 0 else 0.0

    @property
    def bw_utilisation(self) -> float:
        return self.allocated_bw / self.bw_capacity if self.bw_capacity > 0 else 0.0

    @property
    def current_power(self) -> float:
        """Linear power model: P = P_idle + (P_max - P_idle) * u_cpu"""
        if not self.is_active:
            return 0.0
        u = min(self.cpu_utilisation, 1.0)
        return self.idle_power + (self.max_power - self.idle_power) * u

    @property
    def is_overloaded(self) -> bool:
        return (self.allocated_cpu > self.cpu_capacity or
                self.allocated_mem > self.mem_capacity or
                self.allocated_bw > self.bw_capacity)

    @property
    def remaining_cpu(self) -> float:
        return max(0.0, self.cpu_capacity - self.allocated_cpu)

    @property
    def remaining_mem(self) -> float:
        return max(0.0, self.mem_capacity - self.allocated_mem)

    def can_host(self, vm: VirtualMachine) -> bool:
        """Check if this host can accommodate the given VM."""
        return (self.remaining_cpu >= vm.cpu_demand and
                self.remaining_mem >= vm.mem_demand and
                self.allocated_bw + vm.bw_demand <= self.bw_capacity)

    def __repr__(self) -> str:
        return (f"Host(id={self.host_id}, "
                f"cpu={self.allocated_cpu:.1f}/{self.cpu_capacity}, "
                f"mem={self.allocated_mem:.1f}/{self.mem_capacity}, "
                f"power={self.current_power:.1f}W)")


# ──────────────────────────────────────────────────────────────────────────────
# CLOUD ENVIRONMENT
# ──────────────────────────────────────────────────────────────────────────────

class CloudEnvironment:
    """
    Generates and manages the full cloud infrastructure simulation.

    Responsibilities:
      - Generating a randomised but reproducible set of VMs and Hosts
      - Applying an allocation vector (solution) to compute host states
      - Providing per-VM and per-host metric queries
    """

    def __init__(self, seed: Optional[int] = None):
        self.seed = seed if seed is not None else EXPERIMENT["RANDOM_SEED"]
        self.rng = np.random.default_rng(self.seed)
        self.vms: List[VirtualMachine] = []
        self.hosts: List[PhysicalHost] = []
        self._generate_hosts()
        self._generate_vms()
        logger.info(f"CloudEnvironment initialised: {len(self.vms)} VMs, "
                    f"{len(self.hosts)} Hosts, seed={self.seed}")

    # ── Generation ──────────────────────────────────────────────────────────

    def _generate_hosts(self):
        """Create heterogeneous physical hosts with varying capacities."""
        types = ["standard", "high-cpu", "high-mem", "balanced"]
        for i in range(CLOUD["NUM_HOSTS"]):
            t = types[i % len(types)]
            if t == "high-cpu":
                cpu, mem = CLOUD["HOST_CPU_CAPACITY"] * 1.5, CLOUD["HOST_MEM_CAPACITY"] * 0.8
            elif t == "high-mem":
                cpu, mem = CLOUD["HOST_CPU_CAPACITY"] * 0.8, CLOUD["HOST_MEM_CAPACITY"] * 1.5
            elif t == "balanced":
                cpu, mem = CLOUD["HOST_CPU_CAPACITY"] * 1.2, CLOUD["HOST_MEM_CAPACITY"] * 1.2
            else:
                cpu, mem = CLOUD["HOST_CPU_CAPACITY"], CLOUD["HOST_MEM_CAPACITY"]

            self.hosts.append(PhysicalHost(
                host_id=i,
                cpu_capacity=float(cpu),
                mem_capacity=float(mem),
                bw_capacity=float(CLOUD["HOST_BW_CAPACITY"]),
                storage_capacity=float(CLOUD["HOST_STORAGE_CAPACITY"]),
                idle_power=float(CLOUD["HOST_IDLE_POWER_WATTS"]),
                max_power=float(CLOUD["HOST_MAX_POWER_WATTS"]),
            ))

    def _generate_vms(self):
        """Create VMs with randomised resource demands and types."""
        vm_types = ["general", "compute", "memory", "io"]
        priorities = [1, 2, 3]

        for i in range(CLOUD["NUM_VMS"]):
            vm_type = vm_types[i % len(vm_types)]
            # Type-specific resource skew
            if vm_type == "compute":
                cpu_scale, mem_scale = 1.5, 0.7
            elif vm_type == "memory":
                cpu_scale, mem_scale = 0.7, 1.5
            elif vm_type == "io":
                cpu_scale, mem_scale = 1.0, 0.8
            else:
                cpu_scale, mem_scale = 1.0, 1.0

            lo_cpu, hi_cpu = CLOUD["VM_CPU_RANGE"]
            lo_mem, hi_mem = CLOUD["VM_MEM_RANGE"]
            lo_bw,  hi_bw  = CLOUD["VM_BW_RANGE"]
            lo_st,  hi_st  = CLOUD["VM_STORAGE_RANGE"]

            self.vms.append(VirtualMachine(
                vm_id=i,
                cpu_demand=float(min(self.rng.integers(lo_cpu, hi_cpu + 1) * cpu_scale,
                                     CLOUD["HOST_CPU_CAPACITY"] * 0.5)),
                mem_demand=float(min(self.rng.integers(lo_mem, hi_mem + 1) * mem_scale,
                                     CLOUD["HOST_MEM_CAPACITY"] * 0.5)),
                bw_demand=float(self.rng.integers(lo_bw, hi_bw + 1)),
                storage_demand=float(self.rng.integers(lo_st, hi_st + 1)),
                priority=int(self.rng.choice(priorities)),
                vm_type=vm_type,
            ))

    # ── Allocation Application ───────────────────────────────────────────────

    def apply_allocation(self, solution: np.ndarray):
        """
        Apply an allocation vector to compute host states.
        solution[i] = host_id for VM i
        Resets all hosts before applying.
        """
        for host in self.hosts:
            host.reset()

        for vm_idx, host_idx in enumerate(solution):
            vm = self.vms[vm_idx]
            host = self.hosts[int(host_idx)]
            host.allocated_cpu += vm.cpu_demand
            host.allocated_mem += vm.mem_demand
            host.allocated_bw  += vm.bw_demand
            host.allocated_storage += vm.storage_demand
            host.hosted_vms.append(vm_idx)
            host.is_active = True

    # ── Metrics ─────────────────────────────────────────────────────────────

    def total_energy(self, solution: np.ndarray) -> float:
        """Total data centre power draw (Watts) for a given allocation."""
        self.apply_allocation(solution)
        return sum(h.current_power for h in self.hosts)

    def load_balance_cv(self, solution: np.ndarray) -> float:
        """Coefficient of Variation of CPU utilisation across active hosts."""
        self.apply_allocation(solution)
        utils = [h.cpu_utilisation for h in self.hosts if h.is_active]
        if len(utils) < 2:
            return 0.0
        arr = np.array(utils)
        return float(np.std(arr) / (np.mean(arr) + 1e-9))

    def sla_violations(self, solution: np.ndarray) -> int:
        """Count hosts exceeding SLA thresholds."""
        self.apply_allocation(solution)
        cpu_thr = CLOUD["CPU_SLA_THRESHOLD"]
        mem_thr = CLOUD["MEM_SLA_THRESHOLD"]
        violations = 0
        for h in self.hosts:
            if h.is_active:
                if h.cpu_utilisation > cpu_thr:
                    violations += 1
                if h.mem_utilisation > mem_thr:
                    violations += 1
                if h.is_overloaded:
                    violations += 2   # Hard overload is double penalty
        return violations

    def resource_waste(self, solution: np.ndarray) -> float:
        """Measure unused capacity on active hosts (fragmentation)."""
        self.apply_allocation(solution)
        waste = 0.0
        active_hosts = [h for h in self.hosts if h.is_active]
        if not active_hosts:
            return 0.0
        for h in active_hosts:
            waste += (1.0 - h.cpu_utilisation) + (1.0 - h.mem_utilisation)
        return waste / (2.0 * len(active_hosts))

    def active_host_count(self, solution: np.ndarray) -> int:
        self.apply_allocation(solution)
        return sum(1 for h in self.hosts if h.is_active)

    def summary_dict(self, solution: np.ndarray) -> dict:
        """Return a comprehensive metrics dictionary for a solution."""
        self.apply_allocation(solution)
        return {
            "total_energy_W": sum(h.current_power for h in self.hosts),
            "active_hosts": sum(1 for h in self.hosts if h.is_active),
            "sla_violations": self.sla_violations(solution),
            "load_balance_cv": self.load_balance_cv(solution),
            "resource_waste": self.resource_waste(solution),
            "avg_cpu_util": np.mean([h.cpu_utilisation for h in self.hosts if h.is_active]) if any(h.is_active for h in self.hosts) else 0.0,
            "avg_mem_util": np.mean([h.mem_utilisation for h in self.hosts if h.is_active]) if any(h.is_active for h in self.hosts) else 0.0,
            "max_cpu_util": max((h.cpu_utilisation for h in self.hosts), default=0.0),
        }

    def print_host_table(self, solution: np.ndarray, label: str = ""):
        """Pretty-print host allocation table."""
        self.apply_allocation(solution)
        print(f"\n  [{label}] Host Allocation Table")
        print(f"  {'ID':>3} | {'VMs':>4} | {'CPU%':>6} | {'MEM%':>6} | {'BW%':>5} | {'Power(W)':>8} | {'Status':>8}")
        print("  " + "─" * 56)
        for h in self.hosts:
            status = "ACTIVE" if h.is_active else "idle"
            overload = " OVR" if h.is_overloaded else ""
            print(f"  {h.host_id:>3} | {len(h.hosted_vms):>4} | "
                  f"{h.cpu_utilisation*100:>5.1f}% | "
                  f"{h.mem_utilisation*100:>5.1f}% | "
                  f"{h.bw_utilisation*100:>4.1f}% | "
                  f"{h.current_power:>8.1f} | {status}{overload}")
        total_power = sum(h.current_power for h in self.hosts)
        print(f"  {'TOTAL':>3} | {len(self.vms):>4} | {'':>6} | {'':>6} | {'':>5} | {total_power:>8.1f} |")
