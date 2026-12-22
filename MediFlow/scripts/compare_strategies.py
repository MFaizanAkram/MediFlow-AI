"""Reproduce the report's direct AI vs reactive comparison from paired days.

Run from MediFlow with: python scripts/compare_strategies.py
Positive differences mean patients waited longer under the AI-assisted rule.
"""
from pathlib import Path
import numpy as np
import pandas as pd

path = Path(__file__).resolve().parents[1] / 'outputs/simulation_results/runs.csv'
data = pd.read_csv(path)
for scenario in ['Normal', 'Busy', 'High_Congestion']:
    rows = data[(data['policy'] == 'flexible') & (data['scenario'] == scenario)]
    waits = rows.pivot(index='seed', columns='mode', values='avg_wait_per_visit_min')
    diff = (waits['ai'] - waits['reactive']).to_numpy()
    if not len(diff) or not np.isfinite(diff).all():
        raise ValueError(f'Incomplete paired data for {scenario}')
    rng = np.random.default_rng(42)
    boot = rng.choice(diff, (10_000, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    print(f'{scenario:16} n={len(diff)}, AI minus reactive = {diff.mean():+.4f} min/visit, '
          f'95% paired bootstrap interval [{lo:+.4f}, {hi:+.4f}], '
          f'AI lower / higher / equal = {sum(diff < 0)} / {sum(diff > 0)} / {sum(diff == 0)}')
