"""
src/abc_algorithm.py
====================
Core Artificial Bee Colony (ABC) algorithm implementation.

Phases:
  1. Employed Bee Phase  — local neighbourhood search on each food source
  2. Onlooker Bee Phase  — roulette-wheel selection + refinement
  3. Scout Bee Phase     — abandonment and random reinitialisation

Enhancements over classic ABC:
  - Domain-specific neighbourhood operator (least-loaded host bias)
  - Elite solution preservation during scout phase
  - Adaptive abandonment limit based on stagnation
  - Diversity tracking via average Hamming distance
"""

from __future__ import annotations
import numpy as np
import time
import logging
from typing import List, Optional, Tuple
from copy import deepcopy

from config.settings import ABC, CLOUD
from src.fitness import FitnessEvaluator

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# FOOD SOURCE
# ──────────────────────────────────────────────────────────────────────────────

class FoodSource:
    """Represents a single bee's food source (candidate solution)."""

    def __init__(self, solution: np.ndarray, fitness: float):
        self.solution     = solution.copy()
        self.fitness      = fitness
        self.trial_count  = 0
        self.age          = 0           # Number of cycles since last improvement

    def update(self, new_solution: np.ndarray, new_fitness: float) -> bool:
        """Apply greedy selection. Returns True if solution improved."""
        if new_fitness < self.fitness:
            self.solution    = new_solution.copy()
            self.fitness     = new_fitness
            self.trial_count = 0
            self.age         = 0
            return True
        else:
            self.trial_count += 1
            self.age         += 1
            return False

    def __repr__(self) -> str:
        return f"FoodSource(fit={self.fitness:.5f}, trials={self.trial_count})"


# ──────────────────────────────────────────────────────────────────────────────
# NEIGHBOURHOOD OPERATORS
# ──────────────────────────────────────────────────────────────────────────────

class NeighbourhoodOperator:
    """
    Collection of neighbourhood search operators for discrete VM placement.
    """

    def __init__(self, num_vms: int, num_hosts: int, env, rng: np.random.Generator):
        self.num_vms   = num_vms
        self.num_hosts = num_hosts
        self.env       = env
        self.rng       = rng

    def classic_abc_move(self, source: np.ndarray, partner: np.ndarray,
                         phi_range: Tuple[float, float]) -> np.ndarray:
        """
        Classic ABC update:  v[j] = x[j] + phi * (x[j] - xk[j])
        Discretised by rounding and clamping to [0, num_hosts-1].
        """
        candidate = source.copy()
        j   = int(self.rng.integers(0, self.num_vms))
        phi = self.rng.uniform(*phi_range)
        new_host = int(round(source[j] + phi * (source[j] - partner[j])))
        candidate[j] = int(np.clip(new_host, 0, self.num_hosts - 1))
        return candidate

    def least_loaded_bias(self, candidate: np.ndarray) -> np.ndarray:
        """
        Reassign a random VM to the currently least-loaded host.
        Domain-specific operator that accelerates load balancing.
        """
        self.env.apply_allocation(candidate)
        cpu_loads = [h.allocated_cpu for h in self.env.hosts]
        least = int(np.argmin(cpu_loads))
        vm = int(self.rng.integers(0, self.num_vms))
        new = candidate.copy()
        new[vm] = least
        return new

    def swap_move(self, candidate: np.ndarray) -> np.ndarray:
        """Swap host assignments of two randomly chosen VMs."""
        new = candidate.copy()
        i, j = self.rng.choice(self.num_vms, size=2, replace=False)
        new[i], new[j] = new[j], new[i]
        return new

    def consolidation_move(self, candidate: np.ndarray) -> np.ndarray:
        """
        Move a VM from the most-loaded host to the least-loaded host.
        Promotes energy consolidation.
        """
        self.env.apply_allocation(candidate)
        cpu_loads = np.array([h.allocated_cpu for h in self.env.hosts])
        active_hosts = [i for i, h in enumerate(self.env.hosts) if h.is_active]
        if len(active_hosts) < 2:
            return candidate.copy()

        most_loaded  = int(active_hosts[np.argmax(cpu_loads[active_hosts])])
        least_loaded = int(np.argmin(cpu_loads))

        vms_on_most = [i for i, h in enumerate(candidate) if h == most_loaded]
        if not vms_on_most:
            return candidate.copy()

        new = candidate.copy()
        vm_to_move = int(self.rng.choice(vms_on_most))
        new[vm_to_move] = least_loaded
        return new

    def generate_neighbour(self, source: np.ndarray, partner: np.ndarray) -> np.ndarray:
        """
        Composite neighbourhood move using all operators with probabilities.
        """
        phi_range = ABC["PHI_RANGE"]
        candidate = self.classic_abc_move(source, partner, phi_range)

        r = self.rng.random()
        if r < ABC["SCOUT_BIAS_PROB"]:
            candidate = self.least_loaded_bias(candidate)
        elif r < ABC["SCOUT_BIAS_PROB"] + 0.15:
            candidate = self.swap_move(candidate)
        elif r < ABC["SCOUT_BIAS_PROB"] + 0.25:
            candidate = self.consolidation_move(candidate)

        return candidate


# ──────────────────────────────────────────────────────────────────────────────
# ABC ALGORITHM
# ──────────────────────────────────────────────────────────────────────────────

class ArtificialBeeColony:
    """
    Artificial Bee Colony algorithm for VM Placement optimisation.

    Parameters
    ----------
    env        : CloudEnvironment instance
    evaluator  : FitnessEvaluator instance
    seed       : Optional random seed (overrides config)

    Key attributes after run():
        best_solution   : np.ndarray — best allocation found
        best_fitness    : float      — fitness of best solution
        history         : dict       — full per-cycle metrics
    """

    def __init__(self, env, evaluator: FitnessEvaluator,
                 seed: Optional[int] = None):
        self.env       = env
        self.evaluator = evaluator
        self.num_vms   = len(env.vms)
        self.num_hosts = len(env.hosts)

        # RNG
        _seed = seed if seed is not None else 42
        self.rng = np.random.default_rng(_seed)

        # Colony sizes
        self.n_employed  = ABC["COLONY_SIZE"] // 2
        self.n_onlooker  = ABC["COLONY_SIZE"] - self.n_employed

        # Abandonment limit
        self.limit = int(ABC["LIMIT_MULTIPLIER"] * self.n_employed * self.num_vms)
        self.adaptive_limit = ABC["ADAPTIVE_LIMIT"]

        # Neighbourhood operator
        self.neighbourhood = NeighbourhoodOperator(
            self.num_vms, self.num_hosts, env, self.rng)

        # State
        self.food_sources: List[FoodSource] = []
        self.best_solution: Optional[np.ndarray] = None
        self.best_fitness: float = float('inf')
        self.history: dict = {
            "best_fitness": [], "mean_fitness": [], "worst_fitness": [],
            "diversity": [], "energy_W": [], "load_balance": [],
            "sla_violations": [], "active_hosts": [], "resource_waste": [],
            "scout_count": [], "improvement_count": [],
        }
        self._initialised = False

    # ── Initialisation ───────────────────────────────────────────────────────

    def _random_solution(self) -> np.ndarray:
        return self.rng.integers(0, self.num_hosts, size=self.num_vms)

    def _initialise_colony(self):
        """Generate initial food sources and evaluate them."""
        logger.info(f"Initialising colony: {self.n_employed} employed bees")
        self.food_sources = []
        for _ in range(self.n_employed):
            sol = self._random_solution()
            fit = self.evaluator.evaluate(sol)
            self.food_sources.append(FoodSource(sol, fit))
        self._update_best()
        self._initialised = True

    def _update_best(self):
        best_src = min(self.food_sources, key=lambda fs: fs.fitness)
        if best_src.fitness < self.best_fitness:
            self.best_fitness  = best_src.fitness
            self.best_solution = best_src.solution.copy()

    # ── Phases ───────────────────────────────────────────────────────────────

    def _employed_bee_phase(self) -> int:
        """Each employed bee explores its food source neighbourhood."""
        improvements = 0
        indices = list(range(self.n_employed))
        self.rng.shuffle(np.array(indices))  # Random order each cycle

        for i in range(self.n_employed):
            partners = [j for j in range(self.n_employed) if j != i]
            k = int(self.rng.choice(partners))
            candidate = self.neighbourhood.generate_neighbour(
                self.food_sources[i].solution,
                self.food_sources[k].solution
            )
            cand_fit = self.evaluator.evaluate(candidate)
            improved = self.food_sources[i].update(candidate, cand_fit)
            if improved:
                improvements += 1
        return improvements

    def _selection_probabilities(self) -> np.ndarray:
        """
        Roulette-wheel probabilities inversely proportional to fitness.
        P(i) = (1/f(i)) / sum(1/f(k))
        """
        fitnesses = np.array([fs.fitness for fs in self.food_sources])
        inv_fit   = 1.0 / (fitnesses + 1e-9)
        return inv_fit / inv_fit.sum()

    def _onlooker_bee_phase(self) -> int:
        """Onlooker bees select food sources proportionally and refine them."""
        probs = self._selection_probabilities()
        improvements = 0

        for _ in range(self.n_onlooker):
            i = int(self.rng.choice(self.n_employed, p=probs))
            partners = [j for j in range(self.n_employed) if j != i]
            k = int(self.rng.choice(partners))
            candidate = self.neighbourhood.generate_neighbour(
                self.food_sources[i].solution,
                self.food_sources[k].solution
            )
            cand_fit = self.evaluator.evaluate(candidate)
            improved = self.food_sources[i].update(candidate, cand_fit)
            if improved:
                improvements += 1
        return improvements

    def _scout_bee_phase(self) -> int:
        """Replace exhausted food sources with random new ones."""
        limit = self.limit
        if self.adaptive_limit:
            # Tighten limit if stagnating; relax if improving
            stagnant = sum(1 for fs in self.food_sources
                           if fs.trial_count > limit * 0.5)
            if stagnant > self.n_employed * 0.7:
                limit = max(int(limit * 0.7), self.num_vms)

        # Preserve elite solutions
        elite_size = ABC["ELITE_SIZE"]
        sorted_sources = sorted(self.food_sources, key=lambda fs: fs.fitness)
        elite = [(fs.solution.copy(), fs.fitness)
                 for fs in sorted_sources[:elite_size]]

        scouts = 0
        for i, fs in enumerate(self.food_sources):
            if fs.trial_count > limit:
                # Restore elite slot or generate new random
                if scouts < elite_size and i < self.n_employed:
                    # Perturb an elite solution slightly rather than pure random
                    elite_sol, elite_fit = elite[scouts % elite_size]
                    new_sol = elite_sol.copy()
                    n_perturb = max(1, self.num_vms // 5)
                    for _ in range(n_perturb):
                        vm = int(self.rng.integers(0, self.num_vms))
                        new_sol[vm] = int(self.rng.integers(0, self.num_hosts))
                    new_fit = self.evaluator.evaluate(new_sol)
                    self.food_sources[i] = FoodSource(new_sol, new_fit)
                else:
                    new_sol = self._random_solution()
                    new_fit = self.evaluator.evaluate(new_sol)
                    self.food_sources[i] = FoodSource(new_sol, new_fit)
                scouts += 1
        return scouts

    # ── Diversity ────────────────────────────────────────────────────────────

    def _compute_diversity(self) -> float:
        """Average pairwise Hamming distance between food sources."""
        n = len(self.food_sources)
        if n < 2:
            return 0.0
        total = 0
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                total += np.sum(self.food_sources[i].solution !=
                                self.food_sources[j].solution)
                count += 1
        return float(total) / (count * self.num_vms + 1e-9) if count > 0 else 0.0

    # ── Record metrics ───────────────────────────────────────────────────────

    def _record_cycle(self, scout_count: int, improvement_count: int):
        fitnesses = [fs.fitness for fs in self.food_sources]
        self.history["best_fitness"].append(self.best_fitness)
        self.history["mean_fitness"].append(float(np.mean(fitnesses)))
        self.history["worst_fitness"].append(float(np.max(fitnesses)))
        self.history["diversity"].append(self._compute_diversity())
        self.history["scout_count"].append(scout_count)
        self.history["improvement_count"].append(improvement_count)

        # Breakdown of best solution
        breakdown = self.evaluator.evaluate_with_breakdown(self.best_solution)
        self.history["energy_W"].append(breakdown["energy_W"])
        self.history["load_balance"].append(breakdown["load_balance_cv"])
        self.history["sla_violations"].append(breakdown["sla_violations"])
        self.history["active_hosts"].append(breakdown["active_hosts"])
        self.history["resource_waste"].append(breakdown["resource_waste"])

    # ── Main Loop ────────────────────────────────────────────────────────────

    def run(self) -> dict:
        """
        Execute the full ABC optimisation loop.
        Returns the history dictionary with per-cycle metrics.
        """
        if not self._initialised:
            self._initialise_colony()

        max_cycles = ABC["MAX_CYCLES"]
        report_interval = 25

        logger.info("=" * 64)
        logger.info("  ABC Cloud Resource Allocation — Optimisation Start")
        logger.info(f"  Employed: {self.n_employed} | Onlooker: {self.n_onlooker} | "
                    f"Limit: {self.limit} | Cycles: {max_cycles}")
        logger.info("=" * 64)

        start_time = time.perf_counter()

        for cycle in range(1, max_cycles + 1):
            emp_improvements = self._employed_bee_phase()
            onl_improvements = self._onlooker_bee_phase()
            scout_count      = self._scout_bee_phase()
            total_improvements = emp_improvements + onl_improvements

            self._update_best()
            self._record_cycle(scout_count, total_improvements)

            if cycle % report_interval == 0 or cycle == 1:
                elapsed = time.perf_counter() - start_time
                logger.info(
                    f"  Cycle {cycle:>4d}/{max_cycles} | "
                    f"Best: {self.best_fitness:.5f} | "
                    f"Mean: {self.history['mean_fitness'][-1]:.5f} | "
                    f"Scouts: {scout_count:>2} | "
                    f"Div: {self.history['diversity'][-1]:.3f} | "
                    f"Time: {elapsed:.1f}s"
                )

        total_time = time.perf_counter() - start_time
        logger.info("=" * 64)
        logger.info(f"  Optimisation Complete | Time: {total_time:.2f}s | "
                    f"Evaluations: {self.evaluator.eval_count}")
        logger.info(f"  Best Fitness  : {self.best_fitness:.6f}")

        best_bd = self.evaluator.evaluate_with_breakdown(self.best_solution)
        logger.info(f"  Energy        : {best_bd['energy_W']:.1f} W")
        logger.info(f"  Load Bal (CV) : {best_bd['load_balance_cv']:.4f}")
        logger.info(f"  SLA Violations: {best_bd['sla_violations']}")
        logger.info(f"  Active Hosts  : {best_bd['active_hosts']}")
        logger.info("=" * 64)

        return {
            "best_solution": self.best_solution,
            "best_fitness": self.best_fitness,
            "history": self.history,
            "elapsed_time": total_time,
            "total_evaluations": self.evaluator.eval_count,
            "best_breakdown": best_bd,
        }
