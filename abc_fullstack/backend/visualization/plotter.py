"""
visualization/plotter.py
========================
All visualisation routines for the ABC Cloud Resource Allocation project.

Charts produced:
  1.  Convergence curve (best / mean / worst)
  2.  Energy consumption over cycles
  3.  Load balance CV over cycles
  4.  SLA violations over cycles
  5.  Population diversity over cycles
  6.  CPU utilisation heatmap (all methods)
  7.  Algorithm comparison bar chart (5 metrics)
  8.  VM distribution pie chart (ABC best)
  9.  Active host count over cycles
  10. Scout bee activity
  11. Box plots across multiple runs
  12. Scalability analysis line chart
"""

from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import os
import logging
from typing import Dict, List, Optional

from config.settings import VIZ, EXPERIMENT

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# THEME
# ──────────────────────────────────────────────────────────────────────────────

DARK = {
    "bg":       "#0d1117",
    "panel":    "#161b22",
    "text":     "#e6edf3",
    "grid":     "#30363d",
    "accent":   "#58a6ff",
    "green":    "#3fb950",
    "orange":   "#f0883e",
    "red":      "#ff7b72",
    "purple":   "#bc8cff",
    "yellow":   "#e3b341",
    "teal":     "#39d353",
    "pink":     "#f778ba",
    "muted":    "#8b949e",
    "border":   "#21262d",
}

LIGHT = {
    "bg":     "#ffffff",
    "panel":  "#f6f8fa",
    "text":   "#24292f",
    "grid":   "#d0d7de",
    "accent": "#0969da",
    "green":  "#1a7f37",
    "orange": "#bc4c00",
    "red":    "#cf222e",
    "purple": "#6639ba",
    "yellow": "#9a6700",
    "teal":   "#0a3069",
    "pink":   "#bf3989",
    "muted":  "#57606a",
    "border": "#d0d7de",
}

ALGO_COLORS = {
    "ABC":                  DARK["accent"],
    "Round Robin":          DARK["orange"],
    "First Fit":            DARK["red"],
    "First Fit Decreasing": DARK["yellow"],
    "Best Fit":             DARK["purple"],
    "Greedy Least-Loaded":  DARK["green"],
    "Random":               DARK["muted"],
}


def _get_theme() -> dict:
    return DARK if VIZ["THEME"] == "dark" else LIGHT


def _style_ax(ax, title: str, xlabel: str = "", ylabel: str = "",
              theme: Optional[dict] = None):
    t = theme or _get_theme()
    ax.set_facecolor(t["panel"])
    ax.set_title(title, color=t["text"], fontsize=10, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, color=t["muted"], fontsize=8)
    ax.set_ylabel(ylabel, color=t["muted"], fontsize=8)
    ax.tick_params(colors=t["text"], labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(t["grid"])
    ax.grid(True, color=t["grid"], linewidth=0.5, alpha=0.6)


def _legend(ax, theme: dict):
    leg = ax.legend(fontsize=8, facecolor=theme["panel"],
                    edgecolor=theme["grid"], labelcolor=theme["text"])
    return leg


def _save(fig, filename: str):
    os.makedirs(VIZ["OUTPUT_DIR"], exist_ok=True)
    path = os.path.join(VIZ["OUTPUT_DIR"], filename)
    fig.savefig(path, dpi=VIZ["DPI"], bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info(f"  Saved → {path}")
    return path


# ──────────────────────────────────────────────────────────────────────────────
# MAIN DASHBOARD (12-panel)
# ──────────────────────────────────────────────────────────────────────────────

def plot_main_dashboard(abc_result: dict, baseline_results: Dict[str, dict],
                        env) -> str:
    """
    Generate the 12-panel performance dashboard.

    Parameters
    ----------
    abc_result       : result dict from ArtificialBeeColony.run()
    baseline_results : {algo_name: {solution, breakdown}} for each baseline
    env              : CloudEnvironment instance
    """
    t = _get_theme()
    fig = plt.figure(figsize=VIZ["FIGURE_SIZE"], facecolor=t["bg"])
    fig.suptitle("Cloud Resource Allocation — ABC Performance Dashboard",
                 fontsize=14, fontweight="bold", color=t["text"], y=0.99)

    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.50, wspace=0.35)
    history = abc_result["history"]
    cycles  = np.arange(1, len(history["best_fitness"]) + 1)

    # ── Panel 1: Convergence ────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(cycles, history["best_fitness"],  color=t["accent"], lw=2.0, label="Best")
    ax1.plot(cycles, history["mean_fitness"],  color=t["green"],  lw=1.2, linestyle="--", label="Mean")
    ax1.plot(cycles, history["worst_fitness"], color=t["red"],    lw=1.0, linestyle=":",  label="Worst")
    ax1.fill_between(cycles, history["best_fitness"], history["worst_fitness"],
                     alpha=0.08, color=t["accent"])
    _style_ax(ax1, "Convergence Curve", "Cycle", "Fitness"); _legend(ax1, t)

    # ── Panel 2: Energy History ─────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(cycles, history["energy_W"], color=t["green"], lw=2.0, label="ABC")
    for name, res in baseline_results.items():
        c = ALGO_COLORS.get(name, t["muted"])
        ax2.axhline(res["breakdown"]["energy_W"], color=c, linestyle="--",
                    lw=1.0, label=name, alpha=0.8)
    _style_ax(ax2, "Energy Consumption (W)", "Cycle", "Watts"); _legend(ax2, t)

    # ── Panel 3: Load Balance CV ────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(cycles, history["load_balance"], color=t["orange"], lw=2.0)
    ax3.axhline(0, color=t["green"], linestyle="--", lw=0.8, label="Perfect balance")
    _style_ax(ax3, "Load Balance (CV)", "Cycle", "CV (lower=better)"); _legend(ax3, t)

    # ── Panel 4: SLA Violations ─────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.fill_between(cycles, history["sla_violations"], alpha=0.4, color=t["red"])
    ax4.plot(cycles, history["sla_violations"], color=t["red"], lw=1.5)
    _style_ax(ax4, "SLA Violations per Cycle", "Cycle", "Count")

    # ── Panel 5: Diversity ──────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(cycles, history["diversity"], color=t["purple"], lw=1.5)
    ax5.fill_between(cycles, history["diversity"], alpha=0.2, color=t["purple"])
    _style_ax(ax5, "Population Diversity", "Cycle", "Avg Hamming Dist")

    # ── Panel 6: Active Host Count ──────────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.step(cycles, history["active_hosts"], color=t["teal"], lw=1.8, where="mid")
    ax6.axhline(len(env.hosts), color=t["muted"], linestyle="--", lw=0.8, label="Max hosts")
    _style_ax(ax6, "Active Host Count", "Cycle", "Hosts"); _legend(ax6, t)

    # ── Panel 7: CPU Heatmap ────────────────────────────────────────────────
    ax7 = fig.add_subplot(gs[2, :2])
    all_methods = [("ABC", abc_result["best_solution"])] + \
                  [(n, r["solution"]) for n, r in baseline_results.items()]
    method_names = [m[0] for m in all_methods]
    matrix = []
    for _, sol in all_methods:
        env.apply_allocation(sol)
        row = [h.cpu_utilisation * 100 for h in env.hosts]
        matrix.append(row)
    matrix = np.array(matrix)
    cmap = LinearSegmentedColormap.from_list("cpu", ["#1a3a5c", "#2e6da4", "#f0883e", "#ff7b72"])
    im = ax7.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=100)
    ax7.set_xticks(range(len(env.hosts)))
    ax7.set_xticklabels([f"H{i}" for i in range(len(env.hosts))],
                        color=t["text"], fontsize=8)
    ax7.set_yticks(range(len(method_names)))
    ax7.set_yticklabels(method_names, color=t["text"], fontsize=8)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            ax7.text(j, i, f"{val:.0f}%", ha="center", va="center",
                     fontsize=7, color="white" if val > 40 else t["text"], fontweight="bold")
    plt.colorbar(im, ax=ax7, label="CPU %")
    ax7.set_title("CPU Utilisation Heatmap (%)", color=t["text"],
                  fontsize=10, fontweight="bold")
    ax7.tick_params(colors=t["text"])

    # ── Panel 8: Scout Activity ─────────────────────────────────────────────
    ax8 = fig.add_subplot(gs[2, 2])
    ax8.bar(cycles, history["scout_count"], color=t["yellow"], alpha=0.7, width=1.0)
    _style_ax(ax8, "Scout Bee Activations", "Cycle", "Scout Count")

    # ── Panel 9: Comparison Bar Chart ──────────────────────────────────────
    ax9 = fig.add_subplot(gs[3, :2])
    metrics_keys = ["energy_W", "load_balance_cv", "sla_violations",
                    "resource_waste", "active_hosts"]
    metric_labels = ["Energy (W÷10)", "LB CV×100", "SLA Viol.", "Waste×100", "Active Hosts"]

    all_names  = ["ABC"] + list(baseline_results.keys())
    all_bds    = [abc_result["best_breakdown"]] + \
                 [r["breakdown"] for r in baseline_results.values()]

    x = np.arange(len(metric_labels))
    width = 0.12
    colors_list = [ALGO_COLORS.get(n, t["muted"]) for n in all_names]

    for idx, (name, bd, clr) in enumerate(zip(all_names, all_bds, colors_list)):
        vals = [
            bd["energy_W"] / 10,
            bd["load_balance_cv"] * 100,
            bd["sla_violations"],
            bd.get("resource_waste", 0) * 100,
            bd.get("active_hosts", 0),
        ]
        offset = (idx - len(all_names) / 2.0) * width + width / 2
        bars = ax9.bar(x + offset, vals, width, label=name, color=clr, alpha=0.85)

    ax9.set_xticks(x)
    ax9.set_xticklabels(metric_labels, color=t["text"], fontsize=8)
    _style_ax(ax9, "Algorithm Comparison — All Metrics", "", "Value")
    _legend(ax9, t)

    # ── Panel 10: VM Pie Chart ──────────────────────────────────────────────
    ax10 = fig.add_subplot(gs[3, 2])
    env.apply_allocation(abc_result["best_solution"])
    vms_per_host = [len(h.hosted_vms) for h in env.hosts]
    active_data  = [(vms_per_host[i], f"H{i}") for i in range(len(env.hosts))
                    if vms_per_host[i] > 0]
    sizes  = [a[0] for a in active_data]
    labels = [a[1] for a in active_data]
    cmap2  = plt.cm.Set2(np.linspace(0.1, 0.9, len(sizes)))
    ax10.pie(sizes, labels=labels, colors=cmap2, autopct="%1.0f%%",
             textprops={"color": t["text"], "fontsize": 7}, pctdistance=0.78,
             wedgeprops={"linewidth": 1.0, "edgecolor": t["border"]})
    ax10.set_title("VM Distribution (ABC Best)", color=t["text"],
                   fontsize=10, fontweight="bold")

    return _save(fig, "01_main_dashboard.png")


# ──────────────────────────────────────────────────────────────────────────────
# MULTI-RUN BOX PLOTS
# ──────────────────────────────────────────────────────────────────────────────

def plot_multirun_boxplots(multirun_data: Dict[str, List[float]]) -> str:
    """Box plots of fitness across N independent runs per algorithm."""
    t = _get_theme()
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=t["bg"])
    ax.set_facecolor(t["panel"])

    names  = list(multirun_data.keys())
    values = list(multirun_data.values())
    colors = [ALGO_COLORS.get(n, t["muted"]) for n in names]

    bp = ax.boxplot(values, patch_artist=True, notch=False,
                    medianprops={"color": "white", "linewidth": 2})
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for element in ["whiskers", "caps", "fliers"]:
        for item in bp[element]:
            item.set_color(t["muted"])

    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names, rotation=20, ha="right", color=t["text"])
    _style_ax(ax, f"Fitness Distribution across {len(values[0])} Independent Runs",
              "Algorithm", "Composite Fitness (lower=better)", t)
    fig.tight_layout()
    return _save(fig, "02_multirun_boxplots.png")


# ──────────────────────────────────────────────────────────────────────────────
# SCALABILITY CHART
# ──────────────────────────────────────────────────────────────────────────────

def plot_scalability(vm_counts: List[int], time_data: Dict[str, List[float]]) -> str:
    """Line chart showing execution time vs number of VMs."""
    t = _get_theme()
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=t["bg"])

    for name, times in time_data.items():
        c = ALGO_COLORS.get(name, t["muted"])
        ax.plot(vm_counts, times, marker="o", color=c, lw=2.0, label=name)

    _style_ax(ax, "Scalability Analysis: Execution Time vs VM Count",
              "Number of VMs", "Execution Time (s)", t)
    _legend(ax, t)
    fig.tight_layout()
    return _save(fig, "03_scalability.png")


# ──────────────────────────────────────────────────────────────────────────────
# RESOURCE UTILISATION RADAR
# ──────────────────────────────────────────────────────────────────────────────

def plot_radar(metrics_dict: Dict[str, List[float]]) -> str:
    """
    Radar / spider chart comparing algorithms across multiple normalised metrics.
    metrics_dict = {algo_name: [energy_n, lb_n, sla_n, waste_n, consolidation_n]}
    """
    t    = _get_theme()
    cats = ["Energy\n(norm)", "Load\nBalance", "SLA\nViolations",
            "Resource\nWaste", "Consolidation"]
    N    = len(cats)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True},
                           facecolor=t["bg"])
    ax.set_facecolor(t["panel"])
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats, color=t["text"], fontsize=9)
    ax.tick_params(colors=t["muted"])
    ax.set_ylim(0, 1)

    for name, values in metrics_dict.items():
        vals = values + values[:1]
        c = ALGO_COLORS.get(name, t["muted"])
        ax.plot(angles, vals, color=c, lw=2.0, label=name)
        ax.fill(angles, vals, color=c, alpha=0.08)

    ax.set_title("Multi-Metric Radar Comparison", color=t["text"],
                 fontsize=12, fontweight="bold", pad=20)
    leg = ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1),
                    facecolor=t["panel"], edgecolor=t["grid"],
                    labelcolor=t["text"], fontsize=8)
    return _save(fig, "04_radar_comparison.png")
