"""
src/fitness.py
==============
Multi-objective fitness function for the VM Placement Problem.

The composite fitness combines five normalised sub-objectives:
    F(X) = w1*E_norm + w2*LB + w3*SLA_norm + w4*Waste + w5*Migration

All sub-objectives are normalised to [0,1] so weights are meaningful.
Lower fitness = better solution.
"""

from __future__ import annotations
import numpy as np
from typing import Optional
import logging

from config.settings import CLOUD, FITNESS

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# NORMALISATION CONSTANTS
# ──────────────────────────────────────────────────────────────────────────────

class FitnessNormaliser:
    """Pre-computes theoretical maximum values for each sub-objective."""

    def __init__(self, num_hosts: int, num_vms: int):
        self.num_hosts = num_hosts
        self.num_vms   = num_vms

        # Max energy: all hosts at 100% load
        self.E_max = CLOUD["HOST_MAX_POWER_WATTS"] * num_hosts

        # Max SLA violations: every host violates CPU + MEM + overload
        self.SLA_max = num_hosts * 4.0

        # Migration cost max: all VMs migrate
        self.MIG_max = num_vms * CLOUD["MIGRATION_COST_PER_VM"]

    def normalise_energy(self, energy: float) -> float:
        return min(energy / (self.E_max + 1e-9), 1.0)

    def normalise_sla(self, violations: float) -> float:
        return min(violations / (self.SLA_max + 1e-9), 1.0)

    def normalise_migration(self, cost: float) -> float:
        return min(cost / (self.MIG_max + 1e-9), 1.0)


# ──────────────────────────────────────────────────────────────────────────────
# SUB-OBJECTIVE CALCULATORS
# ──────────────────────────────────────────────────────────────────────────────

def compute_energy(solution: np.ndarray, env) -> float:
    """
    Total data centre power (W) using the linear power model.
    P(h) = P_idle + (P_max - P_idle) * u_cpu(h)
    """
    env.apply_allocation(solution)
    return sum(h.current_power for h in env.hosts)


def compute_load_balance(solution: np.ndarray, env) -> float:
    """
    Coefficient of Variation of CPU utilisation across active hosts.
    CV = std(u) / mean(u)  — dimensionless, 0 = perfect balance.
    """
    env.apply_allocation(solution)
    utils = [h.cpu_utilisation for h in env.hosts if h.is_active]
    if len(utils) < 2:
        return 0.0
    arr = np.array(utils)
    return float(np.std(arr) / (np.mean(arr) + 1e-9))


def compute_sla_violations(solution: np.ndarray, env) -> int:
    """
    Count resource threshold violations.
    +1 per CPU violation, +1 per MEM violation, +2 per hard overload.
    """
    env.apply_allocation(solution)
    cpu_thr = CLOUD["CPU_SLA_THRESHOLD"]
    mem_thr = CLOUD["MEM_SLA_THRESHOLD"]
    violations = 0
    for h in env.hosts:
        if h.is_active:
            if h.cpu_utilisation > cpu_thr:
                violations += 1
            if h.mem_utilisation > mem_thr:
                violations += 1
            if h.is_overloaded:
                violations += 2
    return violations


def compute_resource_waste(solution: np.ndarray, env) -> float:
    """
    Average fractional unused capacity across active hosts.
    Measures consolidation quality — lower = better packing.
    """
    env.apply_allocation(solution)
    active = [h for h in env.hosts if h.is_active]
    if not active:
        return 1.0
    waste = sum((1.0 - h.cpu_utilisation) + (1.0 - h.mem_utilisation)
                for h in active)
    return waste / (2.0 * len(active))


def compute_migration_cost(solution: np.ndarray,
                            prev_solution: Optional[np.ndarray],
                            env) -> float:
    """
    Penalty for VM migrations relative to a previous allocation.
    Only relevant in dynamic/re-optimisation scenarios.
    """
    if prev_solution is None:
        return 0.0
    migrations = int(np.sum(solution != prev_solution))
    return migrations * CLOUD["MIGRATION_COST_PER_VM"]


# ──────────────────────────────────────────────────────────────────────────────
# COMPOSITE FITNESS FUNCTION
# ──────────────────────────────────────────────────────────────────────────────

class FitnessEvaluator:
    """
    Evaluates the composite fitness of a VM placement solution.

    Usage:
        evaluator = FitnessEvaluator(env)
        score = evaluator.evaluate(solution)
        breakdown = evaluator.evaluate_with_breakdown(solution)
    """

    def __init__(self, env, prev_solution: Optional[np.ndarray] = None):
        self.env = env
        self.prev_solution = prev_solution
        self.normaliser = FitnessNormaliser(
            num_hosts=len(env.hosts),
            num_vms=len(env.vms)
        )
        self._eval_count = 0

        # Validate weights
        total = sum(FITNESS.values())
        if abs(total - 1.0) > 0.01:
            logger.warning(f"Fitness weights sum to {total:.3f}, not 1.0. Normalising.")

    @property
    def eval_count(self) -> int:
        return self._eval_count

    def evaluate(self, solution: np.ndarray) -> float:
        """
        Compute composite fitness.

        F(X) = w_E * E_norm(X)
             + w_LB * LB(X)
             + w_SLA * SLA_norm(X)
             + w_waste * Waste(X)
             + w_mig * Mig_norm(X)
        """
        self._eval_count += 1

        E   = compute_energy(solution, self.env)
        LB  = compute_load_balance(solution, self.env)
        SLA = compute_sla_violations(solution, self.env)
        W   = compute_resource_waste(solution, self.env)
        Mig = compute_migration_cost(solution, self.prev_solution, self.env)

        E_n   = self.normaliser.normalise_energy(E)
        SLA_n = self.normaliser.normalise_sla(SLA)
        Mig_n = self.normaliser.normalise_migration(Mig)

        fitness = (
            FITNESS["W_ENERGY"]        * E_n   +
            FITNESS["W_LOAD_BALANCE"]  * LB    +
            FITNESS["W_SLA"]           * SLA_n +
            FITNESS["W_RESOURCE_WASTE"]* W     +
            FITNESS["W_MIGRATION"]     * Mig_n
        )
        return float(fitness)

    def evaluate_with_breakdown(self, solution: np.ndarray) -> dict:
        """Return fitness score plus all sub-objective values."""
        E   = compute_energy(solution, self.env)
        LB  = compute_load_balance(solution, self.env)
        SLA = compute_sla_violations(solution, self.env)
        W   = compute_resource_waste(solution, self.env)
        Mig = compute_migration_cost(solution, self.prev_solution, self.env)

        E_n   = self.normaliser.normalise_energy(E)
        SLA_n = self.normaliser.normalise_sla(SLA)
        Mig_n = self.normaliser.normalise_migration(Mig)

        composite = (
            FITNESS["W_ENERGY"]        * E_n   +
            FITNESS["W_LOAD_BALANCE"]  * LB    +
            FITNESS["W_SLA"]           * SLA_n +
            FITNESS["W_RESOURCE_WASTE"]* W     +
            FITNESS["W_MIGRATION"]     * Mig_n
        )

        return {
            "composite_fitness": composite,
            "energy_W": E,
            "energy_norm": E_n,
            "load_balance_cv": LB,
            "sla_violations": SLA,
            "sla_norm": SLA_n,
            "resource_waste": W,
            "migration_cost": Mig,
            "migration_norm": Mig_n,
            "active_hosts": sum(1 for h in self.env.hosts if h.is_active),
        }

    def update_reference(self, new_prev: np.ndarray):
        """Update the reference solution for migration cost computation."""
        self.prev_solution = new_prev.copy()
