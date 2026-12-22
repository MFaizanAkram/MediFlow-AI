"""Run the project's Python simulation with the frozen two-block GCN in NumPy."""
import json
from types import SimpleNamespace

import numpy as np
from simulation.department import DepartmentSpec, HospitalDefinition
from simulation.runner import MediFlowRun, RunConfig


class BrowserGCN:
    def __init__(self, data):
        self.w = {k: np.asarray(v, np.float32) for k, v in data['weights'].items()}
        for key in ['scaler_mean', 'scaler_scale', 'train_scaled_min', 'train_scaled_max']:
            setattr(self, key, np.array(data[key]))
        self.staff_idx = data['staff_idx']
        self.threshold = data['threshold']

    def score_scaled(self, x):
        def linear(x, name):
            return x @ self.w[name+'.weight'].T + self.w[name+'.bias']
        h = np.maximum(0, linear(x, 'input_layer'))
        for block in ['graph1', 'graph2']:
            h = np.maximum(0, h + linear(self.w['adjacency'] @ h, block))
        z = linear(h, 'head').squeeze(-1)
        return np.exp(-np.logaddexp(0, -z))

    def predict(self, raw, t):
        x = ((raw - self.scaler_mean) / self.scaler_scale).astype(np.float32)
        outside = np.any((x < self.train_scaled_min - 1e-4) | (x > self.train_scaled_max + 1e-4))
        for j in self.staff_idx:
            x[:, j] = np.clip(x[:, j], self.train_scaled_min[j], self.train_scaled_max[j])
        s = self.score_scaled(x)
        return SimpleNamespace(scores=s, flags=s >= self.threshold, threshold=self.threshold,
                               horizon_min=15, time_min=t, ood=bool(outside))


def unpack(data):
    args = data['hospital'].copy()
    args['departments'] = [DepartmentSpec(**d) for d in args['departments']]
    args['hour_probs'] = {int(k): v for k, v in args['hour_probs'].items()}
    for k in ['edge_counts', 'visit_counts', 'routing', 'exit_prob']:
        args[k] = np.array(args[k])
    return HospitalDefinition(**args), BrowserGCN(data)


def simulate(hospital, predictor, scenario, policy, seed):
    results = {}
    for mode in ('normal', 'ai', 'reactive'):
        run = MediFlowRun(hospital, predictor, RunConfig(
            mode=mode, staffing_policy=policy, seed=seed, scenario=scenario))
        frames = []
        for t in range(300, 1081, 5):
            run.step_to(t)
            h = run.history[-1]
            m = run.sim.metrics()
            scores = None if run.prediction is None else [round(float(x), 6) for x in h['score']]
            flags = [] if run.prediction is None else np.flatnonzero(run.prediction.flags).tolist()
            frames.append(dict(q=h['queue'], staff=h['staff'], busy=h['busy'], inbound=h['inbound'],
                               scores=scores, flags=flags, wait=round(m['avg_wait_per_visit_min'], 2),
                               served=m['patients_served'], arrived=m['patients_arrived'],
                               moves=m['staff_transfers']))
        assert not run.constraint_violations
        results[mode] = dict(frames=frames, transfers=run.sim.transfers)
    return results


def custom_run(data, scenario, policy, seed):
    return json.dumps(simulate(*unpack(data), scenario, policy, int(seed)),
                      allow_nan=False, default=lambda x: x.item())

