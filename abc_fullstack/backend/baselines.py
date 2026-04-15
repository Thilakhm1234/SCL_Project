"""
src/baselines.py
================
Deterministic and heuristic baseline allocation algorithms for benchmarking.

Algorithms:
  - RoundRobinAllocator       : Cyclic VM-to-Host assignment
  - FirstFitAllocator         : First host with sufficient CPU capacity
  - FirstFitDecreasingAllocator: FFD variant (sorts VMs by CPU demand DESC)
  - BestFitAllocator          : Host with least remaining capacity that fits
  - GreedyLeastLoadedAllocator: Always assign to least-loaded host
  - RandomAllocator            : Uniform random baseline (lower bound)
"""

from __future__ import annotations
import numpy as np
from typing import List
import logging

from config.settings import CLOUD

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# BASE CLASS
# ──────────────────────────────────────────────────────────────────────────────

class BaseAllocator:
    """Abstract base class for all allocation algorithms."""

    name: str = "BaseAllocator"

    def allocate(self, env) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.name}"


# ──────────────────────────────────────────────────────────────────────────────
# ROUND ROBIN
# ──────────────────────────────────────────────────────────────────────────────

class RoundRobinAllocator(BaseAllocator):
    """
    Cyclically assigns VM i to Host (i mod M).
    Ignores all resource constraints — pure baseline.
    Complexity: O(N)
    """
    name = "Round Robin"

    def allocate(self, env) -> np.ndarray:
        n_hosts = len(env.hosts)
        solution = np.array([i % n_hosts for i in range(len(env.vms))], dtype=int)
        logger.debug(f"[{self.name}] Allocation complete")
        return solution


# ──────────────────────────────────────────────────────────────────────────────
# FIRST FIT
# ──────────────────────────────────────────────────────────────────────────────

class FirstFitAllocator(BaseAllocator):
    """
    Assigns each VM to the first host with sufficient remaining CPU.
    Falls back to least-loaded host if no host fits.
    Complexity: O(N * M)
    """
    name = "First Fit"

    def allocate(self, env) -> np.ndarray:
        n_vms   = len(env.vms)
        n_hosts = len(env.hosts)
        solution  = np.zeros(n_vms, dtype=int)
        cpu_usage = np.zeros(n_hosts)
        mem_usage = np.zeros(n_hosts)

        for vm_idx, vm in enumerate(env.vms):
            placed = False
            for h_idx in range(n_hosts):
                remaining_cpu = env.hosts[h_idx].cpu_capacity - cpu_usage[h_idx]
                remaining_mem = env.hosts[h_idx].mem_capacity - mem_usage[h_idx]
                if remaining_cpu >= vm.cpu_demand and remaining_mem >= vm.mem_demand:
                    solution[vm_idx]   = h_idx
                    cpu_usage[h_idx]  += vm.cpu_demand
                    mem_usage[h_idx]  += vm.mem_demand
                    placed = True
                    break
            if not placed:
                # Fallback: least-loaded
                fallback = int(np.argmin(cpu_usage))
                solution[vm_idx] = fallback
                cpu_usage[fallback]  += vm.cpu_demand
                mem_usage[fallback]  += vm.mem_demand
        return solution


# ──────────────────────────────────────────────────────────────────────────────
# FIRST FIT DECREASING
# ──────────────────────────────────────────────────────────────────────────────

class FirstFitDecreasingAllocator(BaseAllocator):
    """
    Sort VMs by CPU demand (largest first), then apply First Fit.
    Classic bin-packing heuristic — better consolidation than plain FF.
    Complexity: O(N log N + N * M)
    """
    name = "First Fit Decreasing"

    def allocate(self, env) -> np.ndarray:
        n_vms   = len(env.vms)
        n_hosts = len(env.hosts)
        solution  = np.zeros(n_vms, dtype=int)
        cpu_usage = np.zeros(n_hosts)
        mem_usage = np.zeros(n_hosts)

        # Sort VMs by CPU demand descending
        order = sorted(range(n_vms), key=lambda i: env.vms[i].cpu_demand, reverse=True)

        for vm_idx in order:
            vm = env.vms[vm_idx]
            placed = False
            for h_idx in range(n_hosts):
                if (env.hosts[h_idx].cpu_capacity - cpu_usage[h_idx] >= vm.cpu_demand and
                        env.hosts[h_idx].mem_capacity - mem_usage[h_idx] >= vm.mem_demand):
                    solution[vm_idx] = h_idx
                    cpu_usage[h_idx] += vm.cpu_demand
                    mem_usage[h_idx] += vm.mem_demand
                    placed = True
                    break
            if not placed:
                fallback = int(np.argmin(cpu_usage))
                solution[vm_idx] = fallback
                cpu_usage[fallback] += vm.cpu_demand
                mem_usage[fallback] += vm.mem_demand
        return solution


# ──────────────────────────────────────────────────────────────────────────────
# BEST FIT
# ──────────────────────────────────────────────────────────────────────────────

class BestFitAllocator(BaseAllocator):
    """
    Assigns each VM to the host with the least remaining CPU capacity
    that can still accommodate the VM. Promotes tight packing.
    Complexity: O(N * M)
    """
    name = "Best Fit"

    def allocate(self, env) -> np.ndarray:
        n_vms   = len(env.vms)
        n_hosts = len(env.hosts)
        solution  = np.zeros(n_vms, dtype=int)
        cpu_usage = np.zeros(n_hosts)
        mem_usage = np.zeros(n_hosts)

        for vm_idx, vm in enumerate(env.vms):
            best_host  = -1
            best_slack = float('inf')

            for h_idx in range(n_hosts):
                remaining_cpu = env.hosts[h_idx].cpu_capacity - cpu_usage[h_idx]
                remaining_mem = env.hosts[h_idx].mem_capacity - mem_usage[h_idx]
                if remaining_cpu >= vm.cpu_demand and remaining_mem >= vm.mem_demand:
                    slack = remaining_cpu - vm.cpu_demand
                    if slack < best_slack:
                        best_slack = slack
                        best_host  = h_idx

            if best_host == -1:
                best_host = int(np.argmin(cpu_usage))  # fallback

            solution[vm_idx] = best_host
            cpu_usage[best_host] += vm.cpu_demand
            mem_usage[best_host] += vm.mem_demand
        return solution


# ──────────────────────────────────────────────────────────────────────────────
# GREEDY LEAST-LOADED
# ──────────────────────────────────────────────────────────────────────────────

class GreedyLeastLoadedAllocator(BaseAllocator):
    """
    Assigns each VM to the currently least-loaded host (by CPU usage).
    Optimises load balance but ignores energy consolidation.
    Complexity: O(N * M)
    """
    name = "Greedy Least-Loaded"

    def allocate(self, env) -> np.ndarray:
        n_vms   = len(env.vms)
        n_hosts = len(env.hosts)
        solution  = np.zeros(n_vms, dtype=int)
        cpu_usage = np.zeros(n_hosts)

        for vm_idx, vm in enumerate(env.vms):
            host = int(np.argmin(cpu_usage))
            solution[vm_idx] = host
            cpu_usage[host] += vm.cpu_demand
        return solution


# ──────────────────────────────────────────────────────────────────────────────
# RANDOM
# ──────────────────────────────────────────────────────────────────────────────

class RandomAllocator(BaseAllocator):
    """
    Uniform random allocation. Serves as a lower-bound reference.
    """
    name = "Random"

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def allocate(self, env) -> np.ndarray:
        n_vms   = len(env.vms)
        n_hosts = len(env.hosts)
        return self.rng.integers(0, n_hosts, size=n_vms)


# ──────────────────────────────────────────────────────────────────────────────
# FACTORY
# ──────────────────────────────────────────────────────────────────────────────

def get_all_baselines(seed: int = 42) -> List[BaseAllocator]:
    """Return a list of all baseline allocator instances."""
    return [
        RoundRobinAllocator(),
        FirstFitAllocator(),
        FirstFitDecreasingAllocator(),
        BestFitAllocator(),
        GreedyLeastLoadedAllocator(),
        RandomAllocator(seed=seed),
    ]
