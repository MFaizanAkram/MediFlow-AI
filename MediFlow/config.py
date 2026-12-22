"""MediFlow central configuration.

Everything that comes from the project data (department names, service times,
server counts, graph edges, feature order, GNN threshold ...) is *loaded from the
supplied files at runtime* - nothing about the hospital is hard-coded here.

What IS defined here are the simulation assumptions that were used by the
dataset-generation notebook (``MediFlow_Data_Improved.ipynb``) so that the live
simulator reproduces the same data-generating process the GNN was trained on,
plus the operational (UI / policy) assumptions introduced by this application.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "models" / "artifacts"
OUTPUT_DIR = ROOT / "outputs"
RESULTS_DIR = OUTPUT_DIR / "simulation_results"
SCREENSHOT_DIR = OUTPUT_DIR / "screenshots"

# --------------------------------------------------------------------------- #
# Data-generating process (copied from the dataset notebook, Steps 3-10)
# --------------------------------------------------------------------------- #
ENTRY_SERVICE = "CheckPatientType"        # every route template starts here
SERVICE_TIME_SIGMA = 0.35                 # lognormal sigma of service durations
TRAVEL_TIME_RANGE = (0.5, 3.0)            # uniform walking time between desks (min)
SLOWDOWN_SERVICES = ("Triage", "MedicalRecord4")   # services affected by "slowdown"
START_MIN = 5 * 60                        # snapshots / simulated day start (05:00)
END_MIN = 18 * 60                         # snapshots / simulated day end   (18:00)
WINDOW_MIN = 15                           # feature look-back window == forecast horizon
CONGESTION_QUEUE = 5                      # congested  <=>  queue >= 5

# Scenario presets: (load multiplier range, slowdown range) - dataset notebook Step 5.
# The live app uses the *midpoint* of each range as the preset value, the batch
# experiments draw a fresh value from the range for every seed (like the dataset).
SCENARIOS = {
    "Normal":          {"load": (0.85, 1.05), "slowdown": (1.0, 1.1)},
    "Busy":            {"load": (1.10, 1.25), "slowdown": (1.1, 1.5)},
    "High_Congestion": {"load": (1.30, 1.50), "slowdown": (1.5, 2.5)},
}

# --------------------------------------------------------------------------- #
# Operational assumptions introduced by the application (documented in README)
# --------------------------------------------------------------------------- #
# Four-level congestion status, derived from the dataset's own congestion
# definition (queue >= 5 is "congested" => Critical).
STATUS_LEVELS = [          # (name, minimum queue length, colour)
    ("Normal",   0, "#22c55e"),
    ("Moderate", 2, "#eab308"),
    ("High",     4, "#f97316"),
    ("Critical", CONGESTION_QUEUE, "#ef4444"),
]

DEFAULT_DECISION_INTERVAL_MIN = 5   # how often prediction + allocation run
DEFAULT_TRANSFER_DELAY_MIN = 5      # staff are "in transit" (unavailable) this long
DEFAULT_COOLDOWN_MIN = 30           # a department is not re-used for 30 min after a move
DEFAULT_MAX_MOVES_PER_CYCLE = 1
DEFAULT_MAX_STAFF = 3               # per-department operational maximum
DEFAULT_MIN_STAFF = 1               # per-department minimum (desk must stay open)

WARN_SCORE = 0.50                   # GNN score above which an *early warning* is raised
DONOR_MAX_SCORE = 0.25              # a donor department must be clearly low-risk
DONOR_MAX_UTIL_AFTER = 0.60        # donor load after losing one person (queueing margin, tuned on seeds 1-20)
REACTIVE_QUEUE_TRIGGER = 3          # control arm "reactive rules": queue >= 3 => need staff
UTILISATION_ALERT = 0.90            # default utilisation alert threshold
AI_OBSERVED_TRIGGER = 3             # AI arm safety net: observed queue >= 3 also triggers a staffing need
QUEUE_GROWTH_ALERT = 3              # queue grew by >= 3 within the last window

# Trained-model decision cut-off and horizon come from best_model_configuration.json
# (not duplicated here on purpose).
