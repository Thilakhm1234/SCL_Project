"""
utils/statistics.py
===================
Statistical analysis utilities for multi-run experiments.
"""
from __future__ import annotations
import numpy as np
from typing import List, Dict
from scipy import stats


def summarise_runs(fitness_values: List[float]) -> Dict[str, float]:
    """Compute summary statistics across multiple independent runs."""
    arr = np.array(fitness_values)
    return {
        "mean":   float(np.mean(arr)),
        "std":    float(np.std(arr, ddof=1)),
        "min":    float(np.min(arr)),
        "max":    float(np.max(arr)),
        "median": float(np.median(arr)),
        "cv":     float(np.std(arr, ddof=1) / (np.mean(arr) + 1e-9)),
    }


def wilcoxon_test(a: List[float], b: List[float]) -> Dict:
    """Wilcoxon signed-rank test (non-parametric comparison of two algorithms)."""
    if len(a) != len(b):
        return {"statistic": None, "p_value": None, "significant": None}
    try:
        stat, p = stats.wilcoxon(a, b)
        return {"statistic": float(stat), "p_value": float(p), "significant": p < 0.05}
    except Exception:
        return {"statistic": None, "p_value": None, "significant": None}


def convergence_speed(fitness_curve: List[float], threshold: float = 0.01) -> int:
    """
    Return the cycle at which improvement < threshold% of initial fitness.
    """
    if not fitness_curve:
        return -1
    initial = fitness_curve[0]
    target  = initial * (1.0 - threshold)
    for i, f in enumerate(fitness_curve):
        if f <= target:
            return i
    return len(fitness_curve)
