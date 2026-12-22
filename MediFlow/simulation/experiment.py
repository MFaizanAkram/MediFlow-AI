"""Controlled experiments: identical patients, different staffing policy.

For every (scenario, seed) all arms receive the *same* patient plans (common random numbers),
the same scenario load/slowdown, and the same initial staffing; only the policy differs.

Metric conventions (positive = better for the hospital, except utilisation which is reported as a
neutral percentage-point change):

* waiting-time improvement  = (A - B) / A * 100           A = Normal, B = AI-assisted
* queue-length reduction    = (A - B) / A * 100
* utilisation change        = (B - A) * 100  percentage points (not "good" or "bad" by itself)
* throughput change         = (B - A) / A * 100
* incident / critical-time reduction = (A - B) / A * 100

If B is worse than A the percentage is negative and is reported as such.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from simulation.runner import MediFlowRun, RunConfig

SCALAR_METRICS = [
    "avg_wait_per_visit_min", "avg_wait_per_patient_min", "p90_wait_per_visit_min", "avg_journey_min",
    "avg_queue_per_dept", "avg_total_queue", "max_queue", "utilization", "patients_served",
    "throughput_per_hour", "congestion_incidents", "critical_dept_minutes", "still_in_queue_at_end",
    "staff_transfers", "constraint_violations", "ood_epochs",
]
# metric -> (label, direction)  direction: +1 lower is better, -1 higher is better, 0 neutral
METRIC_INFO = {
    "avg_wait_per_visit_min": ("Avg waiting time per visit (min)", +1),
    "avg_wait_per_patient_min": ("Avg total wait per patient (min)", +1),
    "p90_wait_per_visit_min": ("90th-percentile wait per visit (min)", +1),
    "avg_queue_per_dept": ("Avg queue length per department", +1),
    "max_queue": ("Maximum queue length", +1),
    "utilization": ("Resource utilisation", 0),
    "throughput_per_hour": ("Throughput (patients/hour)", -1),
    "patients_served": ("Total patients served", -1),
    "congestion_incidents": ("Congestion incidents", +1),
    "critical_dept_minutes": ("Time in critical congestion (dept-min)", +1),
}


def run_arm(defn, predictor, scenario, seed, mode, policy="flexible", draw="draw", **kw):
    cfg = RunConfig(scenario=scenario, seed=seed, mode=mode, scenario_draw=draw,
                    staffing_policy=policy, **kw)
    run = MediFlowRun(defn, predictor, cfg).run_to_end()
    return run


def run_experiment(defn, predictor, scenarios, seeds, modes=("normal", "ai", "reactive"),
                   policy="flexible", progress=None, **kw):
    runs, depts = [], []
    total = len(scenarios) * len(seeds) * len(modes)
    k = 0
    for sc in scenarios:
        for seed in seeds:
            for mode in modes:
                r = run_arm(defn, predictor, sc, seed, mode, policy, **kw)
                m = r.metrics()
                row = {"scenario": sc, "seed": seed, "mode": mode, "policy": policy,
                       "load": m["load"], "slowdown": m["slowdown"],
                       "audit_precision": m["audit"]["precision"], "audit_recall": m["audit"]["recall"]}
                row.update({k2: m[k2] for k2 in SCALAR_METRICS})
                runs.append(row)
                dd = m["dept"]
                for i, name in enumerate(dd["name"]):
                    depts.append({"scenario": sc, "seed": seed, "mode": mode, "policy": policy,
                                  "department": name, "avg_queue": dd["avg_queue"][i],
                                  "max_queue": dd["max_queue"][i], "avg_wait": dd["avg_wait"][i],
                                  "utilization": dd["utilization"][i], "avg_staff": dd["avg_staff"][i],
                                  "critical_min": dd["critical_min"][i], "incidents": dd["incidents"][i]})
                k += 1
                if progress:
                    progress(k / total)
    return pd.DataFrame(runs), pd.DataFrame(depts)


def _pct(a, b):
    return (a - b) / a * 100.0 if a not in (0, 0.0) and not np.isnan(a) else np.nan


def paired_summary(runs: pd.DataFrame, baseline="normal", treatment="ai", n_boot=2000, seed=0):
    """One row per (scenario, metric): means, % change, paired 95 % CI, wins/losses."""
    rng = np.random.default_rng(seed)
    out = []
    for sc, g in runs.groupby("scenario"):
        a = g[g["mode"] == baseline].set_index("seed")
        b = g[g["mode"] == treatment].set_index("seed")
        common = a.index.intersection(b.index)
        a, b = a.loc[common], b.loc[common]
        for met, (label, direction) in METRIC_INFO.items():
            x, y = a[met].to_numpy(float), b[met].to_numpy(float)
            diff = x - y
            ma, mb = x.mean(), y.mean()
            if met == "utilization":
                change = (mb - ma) * 100.0                      # percentage points
            elif met in ("throughput_per_hour", "patients_served"):
                change = (mb - ma) / ma * 100.0 if ma else np.nan
            else:
                change = _pct(ma, mb)
            # bootstrap CI for the ratio-of-means percentage (paired resampling)
            idx = rng.integers(0, len(x), size=(n_boot, len(x)))
            bx, by = x[idx].mean(axis=1), y[idx].mean(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                if met == "utilization":
                    boots = (by - bx) * 100.0
                elif met in ("throughput_per_hour", "patients_served"):
                    boots = (by - bx) / bx * 100.0
                else:
                    boots = (bx - by) / bx * 100.0
            boots = boots[np.isfinite(boots)]
            lo, hi = (np.percentile(boots, [2.5, 97.5]) if len(boots) else (np.nan, np.nan))
            if direction == +1:
                wins, losses = int((diff > 1e-9).sum()), int((diff < -1e-9).sum())
            elif direction == -1:
                wins, losses = int((diff < -1e-9).sum()), int((diff > 1e-9).sum())
            else:
                wins = losses = 0
            ties = len(diff) - wins - losses if direction else len(diff)
            if len(diff) > 2 and np.std(diff) > 0:
                p = float(stats.ttest_rel(x, y).pvalue)
            else:
                p = np.nan
            out.append({"scenario": sc, "metric": met, "label": label, "n_seeds": len(diff),
                        "baseline_mean": ma, "treatment_mean": mb, "change_pct": change,
                        "ci_low": lo, "ci_high": hi, "wins": wins, "losses": losses, "ties": ties,
                        "p_value_paired_t": p, "unit": "pp" if met == "utilization" else "%"})
    return pd.DataFrame(out)


def verdict(summary: pd.DataFrame, scenario: str, metric="avg_wait_per_visit_min") -> str:
    r = summary[(summary.scenario == scenario) & (summary.metric == metric)]
    if r.empty:
        return ""
    r = r.iloc[0]
    ch = r.change_pct
    ci_excludes_zero = (r.ci_low > 0) or (r.ci_high < 0)
    word = "improved" if ch > 0 else "worsened"
    sig = "the 95% bootstrap interval excludes zero" if ci_excludes_zero else "the 95% interval includes zero (no clear effect)"
    return (f"{scenario}: waiting time {word} by {abs(ch):.1f}% "
            f"({r.baseline_mean:.2f} -> {r.treatment_mean:.2f} min; 95% CI {r.ci_low:.1f}% to {r.ci_high:.1f}%; "
            f"better in {r.wins}/{r.n_seeds} seeds, worse in {r.losses}); {sig}.")
