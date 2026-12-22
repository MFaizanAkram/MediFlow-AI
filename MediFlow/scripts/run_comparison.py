"""Reproduce the Normal vs AI-assisted comparison (README section 'Reproducing the experiment').

    python scripts/run_comparison.py                 # 100 evaluation seeds x 3 scenarios x 2 policies
    python scripts/run_comparison.py --seeds 20 --policy flexible

Design: paired / common-random-number experiment.  Allocator rules were developed on seeds 1-20;
the reported evaluation uses the disjoint seeds 101-(100+N).  Results -> outputs/simulation_results/.
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import config as C
from models.gnn_inference import GNNPredictor
from simulation.department import load_hospital_definition
from simulation.experiment import paired_summary, run_experiment, verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--policy", choices=["strict", "flexible", "both"], default="both")
    ap.add_argument("--first-seed", type=int, default=101)
    ap.add_argument("--no-guard", action="store_true", help="disable the GNN input-support guard")
    a = ap.parse_args()
    defn = load_hospital_definition()
    pred = GNNPredictor(support_guard=not a.no_guard)
    seeds = list(range(a.first_seed, a.first_seed + a.seeds))
    policies = ["strict", "flexible"] if a.policy == "both" else [a.policy]
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = "_noguard" if a.no_guard else ""
    all_runs, all_dept, all_sum = [], [], []
    for pol in policies:
        t0 = time.time()
        modes = ("normal", "ai", "reactive")
        runs, dept = run_experiment(defn, pred, list(C.SCENARIOS), seeds, modes, policy=pol)
        for tr in ("ai", "reactive"):
            s = paired_summary(runs, "normal", tr)
            s.insert(0, "policy", pol); s.insert(1, "comparison", f"normal_vs_{tr}")
            all_sum.append(s)
        all_runs.append(runs); all_dept.append(dept)
        print(f"[{pol}] {len(runs)} runs in {time.time()-t0:.0f}s")
        for sc in C.SCENARIOS:
            print("  AI      ", verdict(paired_summary(runs, 'normal', 'ai'), sc))
            print("  reactive", verdict(paired_summary(runs, 'normal', 'reactive'), sc))
    pd.concat(all_runs).to_csv(C.RESULTS_DIR / f"runs{tag}.csv", index=False)
    pd.concat(all_dept).to_csv(C.RESULTS_DIR / f"department_results{tag}.csv", index=False)
    pd.concat(all_sum).to_csv(C.RESULTS_DIR / f"summary{tag}.csv", index=False)
    meta = {"seeds": seeds[0:1] + seeds[-1:], "n_seeds": len(seeds), "policies": policies,
            "gnn_support_guard": not a.no_guard, "tuning_seeds": "1-20 (disjoint from evaluation seeds)",
            "gnn_threshold": pred.threshold, "scenarios": C.SCENARIOS}
    (C.RESULTS_DIR / f"experiment_meta{tag}.json").write_text(json.dumps(meta, indent=2))
    print("saved to", C.RESULTS_DIR)


if __name__ == "__main__":
    main()
