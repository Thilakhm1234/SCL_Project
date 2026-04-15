"""
experiments/runner.py
=====================
Experiment orchestration: multi-run statistical trials and scalability analysis.
"""
from __future__ import annotations
import numpy as np
import time
import logging
from typing import Dict, List

from config.settings import EXPERIMENT, CLOUD
from src.cloud_environment import CloudEnvironment
from src.fitness import FitnessEvaluator
from src.abc_algorithm import ArtificialBeeColony
from src.baselines import get_all_baselines
from utils.statistics import summarise_runs

logger = logging.getLogger(__name__)


def run_single(seed: int) -> dict:
    """Run one complete ABC trial and all baselines. Returns result dict."""
    env = CloudEnvironment(seed=seed)
    evaluator = FitnessEvaluator(env)

    abc = ArtificialBeeColony(env, evaluator, seed=seed)
    result = abc.run()

    baselines = get_all_baselines(seed=seed)
    baseline_results = {}
    for alg in baselines:
        sol = alg.allocate(env)
        bd  = evaluator.evaluate_with_breakdown(sol)
        baseline_results[alg.name] = {
            "solution":   sol,
            "breakdown":  bd,
            "fitness":    evaluator.evaluate(sol),
        }

    return {
        "abc":       result,
        "baselines": baseline_results,
        "env":       env,
        "seed":      seed,
    }


def run_multi_trial(n_runs: int = None) -> Dict[str, List[float]]:
    """
    Run N independent trials of ABC + all baselines.
    Returns mapping of {algo_name: [fitness_run_1, ..., fitness_run_N]}
    """
    n_runs = n_runs or EXPERIMENT["NUM_RUNS"]
    base_seed = EXPERIMENT["RANDOM_SEED"]

    multi_fitness: Dict[str, List[float]] = {}
    logger.info(f"Starting {n_runs}-run multi-trial experiment...")

    for run_idx in range(n_runs):
        seed = base_seed + run_idx * 7
        logger.info(f"  Run {run_idx+1}/{n_runs} (seed={seed})")
        result = run_single(seed)

        # ABC result
        abc_fit = result["abc"]["best_fitness"]
        multi_fitness.setdefault("ABC", []).append(abc_fit)

        # Baselines
        for name, res in result["baselines"].items():
            multi_fitness.setdefault(name, []).append(res["fitness"])

    # Print summary
    logger.info("\n  Multi-Run Summary:")
    logger.info(f"  {'Algorithm':<25} | {'Mean':>8} | {'Std':>7} | {'Min':>8} | {'Max':>8}")
    logger.info("  " + "-" * 65)
    for name, vals in multi_fitness.items():
        s = summarise_runs(vals)
        logger.info(f"  {name:<25} | {s['mean']:>8.5f} | {s['std']:>7.5f} | "
                    f"{s['min']:>8.5f} | {s['max']:>8.5f}")

    return multi_fitness


def run_scalability(vm_counts: List[int] = None) -> Dict[str, List[float]]:
    """
    Measure execution time as a function of VM count for ABC vs baselines.
    Returns {algo_name: [time_for_vm_count_1, ...]}
    """
    vm_counts = vm_counts or EXPERIMENT["SCALABILITY_VM_COUNTS"]
    seed = EXPERIMENT["RANDOM_SEED"]
    time_data: Dict[str, List[float]] = {}

    for n_vms in vm_counts:
        logger.info(f"  Scalability: {n_vms} VMs")
        # Temporarily override VM count
        original_n = CLOUD["NUM_VMS"]
        CLOUD["NUM_VMS"] = n_vms

        env = CloudEnvironment(seed=seed)
        evaluator = FitnessEvaluator(env)

        # ABC timing
        t0 = time.perf_counter()
        abc = ArtificialBeeColony(env, evaluator, seed=seed)
        abc.run()
        time_data.setdefault("ABC", []).append(time.perf_counter() - t0)

        # Baseline timings
        for alg in get_all_baselines(seed=seed):
            t0 = time.perf_counter()
            alg.allocate(env)
            elapsed = time.perf_counter() - t0
            time_data.setdefault(alg.name, []).append(elapsed)

        CLOUD["NUM_VMS"] = original_n  # Restore

    return time_data
