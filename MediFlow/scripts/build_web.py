"""Build GitHub Pages exports from the same checkpoint and simulator as Streamlit."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
WEB = APP.parent / 'docs'
sys.path[:0] = [str(APP), str(WEB)]
import config
from models.gnn_inference import GNNPredictor
from simulation.department import load_hospital_definition
from engine import unpack, simulate


def save(name, obj):
    (WEB / name).write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False,
                                       default=lambda x: x.tolist()), encoding='utf8')


def main():
    hospital = load_hospital_definition()
    gcn = GNNPredictor()
    b = gcn.bundle
    definition = {k: v for k, v in vars(hospital).items() if k != 'route_templates'}
    definition['departments'] = [asdict(d) for d in hospital.departments]
    data = dict(hospital=definition, staff_idx=gcn._staff_idx, threshold=b.threshold,
                weights={k: v.tolist() for k, v in b.model.state_dict().items()},
                scaler_mean=b.scaler_mean, scaler_scale=b.scaler_scale,
                train_scaled_min=b.train_scaled_min, train_scaled_max=b.train_scaled_max)
    save('model.json', data)
    hd, predictor = unpack(json.loads((WEB / 'model.json').read_text()))
    x = np.load(config.ARTIFACT_DIR / 'gnn_test.npz')['X']
    reference, output = gcn.score_scaled(x), predictor.score_scaled(x)
    print('Held-out scores:', reference.size, 'max absolute error', abs(reference-output).max())
    np.testing.assert_allclose(reference, output, atol=1e-5)
    np.testing.assert_array_equal(reference >= b.threshold, output >= b.threshold)
    sources = {}
    for f in ['config.py', 'simulation/__init__.py', 'simulation/department.py',
              'simulation/hospital_simulator.py', 'simulation/patient_flow.py',
              'simulation/resource_allocator.py', 'simulation/runner.py',
              'dashboard/__init__.py', 'dashboard/alerts.py']:
        src = (APP / f).read_text(encoding='utf8')
        if f.endswith('department.py'):
            # The exported hospital has already been loaded from CSV.
            src = src[:src.index('def load_hospital_definition')] + src[src.index('def low_volume_departments'):]
            src = src.replace('import pandas as pd', '')
        sources[f] = src
    save('modules.json', sources)
    for scenario in config.SCENARIOS:
        for policy in ['flexible', 'strict']:
            runs = simulate(hospital, gcn, scenario, policy, 42)
            check = simulate(hd, predictor, scenario, policy, 42)
            for mode, run in runs.items():
                assert run['transfers'] == check[mode]['transfers']
                assert [s['q'] for s in run['frames']] == [s['q'] for s in check[mode]['frames']]
            save(f'{scenario}-{policy}.json', runs)
            print(scenario, policy, [r['frames'][-1]['wait'] for r in runs.values()])


if __name__ == '__main__':
    main()
