"""
backend/api.py
==============
Flask REST API — bridges the HTML frontend to the ABC algorithm backend.

Endpoints:
  GET  /api/config          → current settings
  POST /api/run             → run ABC + all baselines, return full results
  GET  /api/health          → server health check

Run:
  cd backend
  python api.py
  Server starts at http://localhost:5000
"""

import sys
import os
import json
import time
import traceback
import logging

# Make sure imports from backend sub-packages work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from config.settings import CLOUD, ABC, FITNESS, EXPERIMENT
from src.cloud_environment import CloudEnvironment
from src.fitness import FitnessEvaluator
from src.abc_algorithm import ArtificialBeeColony
from src.baselines import get_all_baselines

# ── App setup ────────────────────────────────────────────────────────────────
app = Flask(
    __name__,
    static_folder=os.path.join(os.path.dirname(__file__), '..', 'frontend'),
    static_url_path=''
)
CORS(app)  # Allow frontend running on same or different port

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("api")


# ── Serve frontend ───────────────────────────────────────────────────────────
@app.route('/')
def serve_frontend():
    return send_from_directory(app.static_folder, 'index.html')


# ── Health check ─────────────────────────────────────────────────────────────
@app.route('/api/health')
def health():
    return jsonify({"status": "ok", "message": "ABC Cloud API is running"})


# ── Return current config ─────────────────────────────────────────────────────
@app.route('/api/config')
def get_config():
    return jsonify({
        "cloud": {
            "num_vms":    CLOUD["NUM_VMS"],
            "num_hosts":  CLOUD["NUM_HOSTS"],
            "host_cpu":   CLOUD["HOST_CPU_CAPACITY"],
            "host_mem":   CLOUD["HOST_MEM_CAPACITY"],
            "idle_power": CLOUD["HOST_IDLE_POWER_WATTS"],
            "max_power":  CLOUD["HOST_MAX_POWER_WATTS"],
            "sla_threshold": CLOUD["CPU_SLA_THRESHOLD"],
        },
        "abc": {
            "colony_size": ABC["COLONY_SIZE"],
            "max_cycles":  ABC["MAX_CYCLES"],
        },
        "fitness": FITNESS
    })


# ── Main run endpoint ─────────────────────────────────────────────────────────
@app.route('/api/run', methods=['POST'])
def run_optimisation():
    """
    Accepts JSON body with optional overrides:
    {
        "num_vms": 30,
        "num_hosts": 10,
        "colony_size": 60,
        "max_cycles": 300,
        "seed": 42
    }
    Returns full results including per-host allocation for all algorithms.
    """
    try:
        body = request.get_json(silent=True) or {}

        # Override settings from request
        num_vms     = int(body.get("num_vms",     CLOUD["NUM_VMS"]))
        num_hosts   = int(body.get("num_hosts",   CLOUD["NUM_HOSTS"]))
        colony_size = int(body.get("colony_size", ABC["COLONY_SIZE"]))
        max_cycles  = int(body.get("max_cycles",  ABC["MAX_CYCLES"]))
        seed        = int(body.get("seed",        EXPERIMENT["RANDOM_SEED"]))

        # Validate
        num_vms     = max(5, min(num_vms, 100))
        num_hosts   = max(3, min(num_hosts, 20))
        colony_size = max(10, min(colony_size, 100))
        max_cycles  = max(20, min(max_cycles, 500))

        # Temporarily patch config
        original_vms   = CLOUD["NUM_VMS"]
        original_hosts = CLOUD["NUM_HOSTS"]
        original_col   = ABC["COLONY_SIZE"]
        original_cyc   = ABC["MAX_CYCLES"]
        CLOUD["NUM_VMS"]     = num_vms
        CLOUD["NUM_HOSTS"]   = num_hosts
        ABC["COLONY_SIZE"]   = colony_size
        ABC["MAX_CYCLES"]    = max_cycles

        logger.info(f"Run: VMs={num_vms}, Hosts={num_hosts}, "
                    f"Colony={colony_size}, Cycles={max_cycles}, Seed={seed}")

        t_start = time.perf_counter()

        # Build environment
        env = CloudEnvironment(seed=seed)
        evaluator = FitnessEvaluator(env)

        # Run ABC
        abc_algo = ArtificialBeeColony(env, evaluator, seed=seed)
        abc_result = abc_algo.run()

        # Run all baselines
        baselines = get_all_baselines(seed=seed)
        baseline_results = {}
        for alg in baselines:
            sol = alg.allocate(env)
            bd  = evaluator.evaluate_with_breakdown(sol)
            fitness = evaluator.evaluate(sol)
            env.apply_allocation(sol)
            host_data = [
                {
                    "host_id":      h.host_id,
                    "cpu_util":     round(h.cpu_utilisation * 100, 1),
                    "mem_util":     round(h.mem_utilisation * 100, 1),
                    "vm_count":     len(h.hosted_vms),
                    "power_w":      round(h.current_power, 1),
                    "is_active":    h.is_active,
                    "is_overloaded": h.is_overloaded,
                }
                for h in env.hosts
            ]
            baseline_results[alg.name] = {
                "fitness":   round(fitness, 5),
                "breakdown": {k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in bd.items()},
                "hosts":     host_data,
            }

        # ABC host data
        env.apply_allocation(abc_result["best_solution"])
        abc_hosts = [
            {
                "host_id":       h.host_id,
                "cpu_util":      round(h.cpu_utilisation * 100, 1),
                "mem_util":      round(h.mem_utilisation * 100, 1),
                "vm_count":      len(h.hosted_vms),
                "power_w":       round(h.current_power, 1),
                "is_active":     h.is_active,
                "is_overloaded": h.is_overloaded,
            }
            for h in env.hosts
        ]

        # VM details
        vm_details = [
            {
                "vm_id":    v.vm_id,
                "cpu":      round(v.cpu_demand, 1),
                "mem":      round(v.mem_demand, 1),
                "vm_type":  v.vm_type,
                "priority": v.priority,
            }
            for v in env.vms
        ]

        # Convergence curve (sampled to max 100 points for speed)
        raw_curve = abc_result["history"]["best_fitness"]
        step = max(1, len(raw_curve) // 100)
        convergence = [round(v, 5) for v in raw_curve[::step]]

        elapsed = time.perf_counter() - t_start

        # Restore config
        CLOUD["NUM_VMS"]   = original_vms
        CLOUD["NUM_HOSTS"] = original_hosts
        ABC["COLONY_SIZE"] = original_col
        ABC["MAX_CYCLES"]  = original_cyc

        bd_abc = abc_result["best_breakdown"]
        rr_fit = baseline_results.get("Round Robin", {}).get("fitness", 1.0)
        improvement = round((rr_fit - abc_result["best_fitness"]) / (rr_fit + 1e-9) * 100, 1)

        return jsonify({
            "ok": True,
            "config": {
                "num_vms":     num_vms,
                "num_hosts":   num_hosts,
                "colony_size": colony_size,
                "max_cycles":  max_cycles,
                "seed":        seed,
            },
            "abc": {
                "fitness":      round(abc_result["best_fitness"], 5),
                "energy_w":     round(bd_abc["energy_W"], 1),
                "load_balance": round(bd_abc["load_balance_cv"], 4),
                "sla_violations": bd_abc["sla_violations"],
                "active_hosts": bd_abc["active_hosts"],
                "resource_waste": round(bd_abc.get("resource_waste", 0), 4),
                "elapsed_sec":  round(abc_result["elapsed_time"], 2),
                "evaluations":  abc_result["total_evaluations"],
                "hosts":        abc_hosts,
                "convergence":  convergence,
                "improvement_over_rr": improvement,
            },
            "baselines": baseline_results,
            "vms": vm_details,
            "total_elapsed_sec": round(elapsed, 2),
        })

    except Exception as e:
        logger.error(traceback.format_exc())
        # Restore config on error
        try:
            CLOUD["NUM_VMS"]   = original_vms
            CLOUD["NUM_HOSTS"] = original_hosts
            ABC["COLONY_SIZE"] = original_col
            ABC["MAX_CYCLES"]  = original_cyc
        except Exception:
            pass
        return jsonify({"ok": False, "error": str(e)}), 500


if __name__ == '__main__':
    print("\n" + "=" * 55)
    print("  ABC Cloud Resource Allocation — API Server")
    print("  http://localhost:5000")
    print("=" * 55 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=True)
