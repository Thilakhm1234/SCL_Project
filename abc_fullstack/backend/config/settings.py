"""
config/settings.py
==================
Centralized configuration for the Cloud Resource Allocation project.
All tunable parameters are defined here. Edit this file to change
experiment settings without touching algorithm code.
"""

# ──────────────────────────────────────────────────────────────────────────────
# CLOUD INFRASTRUCTURE PARAMETERS
# ──────────────────────────────────────────────────────────────────────────────

CLOUD = {
    # Physical host fleet
    "NUM_HOSTS": 10,
    "HOST_CPU_CAPACITY": 100,       # CPU units per host
    "HOST_MEM_CAPACITY": 128,       # GB RAM equivalent per host
    "HOST_BW_CAPACITY": 1000,       # Mbps bandwidth per host
    "HOST_STORAGE_CAPACITY": 500,   # GB storage per host

    # Virtual machine workload
    "NUM_VMS": 30,
    "VM_CPU_RANGE": (5, 30),        # (min, max) CPU demand per VM
    "VM_MEM_RANGE": (4, 32),        # (min, max) memory demand per VM
    "VM_BW_RANGE": (10, 200),       # (min, max) bandwidth demand
    "VM_STORAGE_RANGE": (10, 100),  # (min, max) storage demand

    # Energy model (linear interpolation)
    "HOST_IDLE_POWER_WATTS": 150,   # Power at 0% utilisation
    "HOST_MAX_POWER_WATTS": 250,    # Power at 100% utilisation

    # SLA thresholds
    "CPU_SLA_THRESHOLD": 0.90,      # >90% CPU triggers SLA violation
    "MEM_SLA_THRESHOLD": 0.90,      # >90% Memory triggers SLA violation
    "MIGRATION_COST_PER_VM": 0.5,   # Abstract migration penalty unit
}

# ──────────────────────────────────────────────────────────────────────────────
# ABC ALGORITHM HYPERPARAMETERS
# ──────────────────────────────────────────────────────────────────────────────

ABC = {
    "COLONY_SIZE": 60,              # Total bees (employed + onlooker)
    "MAX_CYCLES": 300,              # Maximum optimisation iterations
    "LIMIT_MULTIPLIER": 1.0,        # LIMIT = multiplier * employed * num_vms
    "PHI_RANGE": (-1.0, 1.0),       # Uniform perturbation range
    "SCOUT_BIAS_PROB": 0.20,        # Prob. of least-loaded-host bias in neighbourhood
    "ELITE_SIZE": 5,                # Top N solutions preserved across scouts
    "ADAPTIVE_LIMIT": True,         # Enable adaptive abandonment threshold
}

# ──────────────────────────────────────────────────────────────────────────────
# FITNESS FUNCTION WEIGHTS (must sum to 1.0)
# ──────────────────────────────────────────────────────────────────────────────

FITNESS = {
    "W_ENERGY": 0.35,        # Energy consumption weight
    "W_LOAD_BALANCE": 0.30,  # Load balance (CV) weight
    "W_SLA": 0.20,           # SLA violation penalty weight
    "W_RESOURCE_WASTE": 0.10,# Resource fragmentation weight
    "W_MIGRATION": 0.05,     # VM migration cost weight
}

# ──────────────────────────────────────────────────────────────────────────────
# EXPERIMENT SETTINGS
# ──────────────────────────────────────────────────────────────────────────────

EXPERIMENT = {
    "RANDOM_SEED": 42,
    "NUM_RUNS": 10,              # Independent runs for statistical analysis
    "DYNAMIC_INTERVAL": 50,     # Cycles between dynamic workload changes
    "DYNAMIC_CHANGE_RATIO": 0.2, # Fraction of VMs changed dynamically
    "SCALABILITY_VM_COUNTS": [10, 20, 30, 50, 75, 100],
    "SCALABILITY_HOST_COUNTS": [5, 8, 10, 15, 20, 30],
    "RESULTS_DIR": "results/",
    "LOGS_DIR": "logs/",
}

# ──────────────────────────────────────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────────────────────────────────────

LOGGING = {
    "LEVEL": "INFO",           # DEBUG / INFO / WARNING / ERROR
    "LOG_TO_FILE": True,
    "LOG_FILE": "logs/abc_cloud.log",
    "CONSOLE_VERBOSE": True,
    "REPORT_INTERVAL": 25,     # Print progress every N cycles
}

# ──────────────────────────────────────────────────────────────────────────────
# VISUALISATION
# ──────────────────────────────────────────────────────────────────────────────

VIZ = {
    "THEME": "dark",           # "dark" | "light"
    "DPI": 150,
    "FIGURE_SIZE": (20, 16),
    "SAVE_PLOTS": True,
    "SHOW_PLOTS": False,
    "OUTPUT_DIR": "results/plots/",
    "FONT_FAMILY": "DejaVu Sans",
}
