"""Feature preprocessing for the trained GNN.

The simulator produces a *raw* ``(7, 11)`` matrix per snapshot in the exact node
and feature order of the training data.  ``scale_features`` applies the
training-only StandardScaler (``(x - mean) / scale``), reproducing
``scaler.transform`` and therefore the tensors in ``gnn_*.npz``.

``out_of_distribution`` reports which node/feature values lie outside the range
seen in the *training tensor* - important because MediFlow's resource allocator
can change ``server_capacity`` while the model only ever saw capacities {1, 2}
(see README, limitations).
"""
from __future__ import annotations

import numpy as np

from models.model_loader import ModelBundle

# time features are always in range; do not report them
_IGNORED_FOR_OOD = {"time_sin", "time_cos"}


def scale_features(bundle: ModelBundle, raw: np.ndarray) -> np.ndarray:
    """raw: (nodes, features) or (batch, nodes, features) -> float32 scaled array."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape[-1] != len(bundle.feature_columns):
        raise ValueError(f"expected {len(bundle.feature_columns)} features, got {raw.shape[-1]}")
    if raw.shape[-2] != len(bundle.node_order):
        raise ValueError(f"expected {len(bundle.node_order)} nodes, got {raw.shape[-2]}")
    return ((raw - bundle.scaler_mean) / bundle.scaler_scale).astype(np.float32)


def out_of_distribution(bundle: ModelBundle, scaled: np.ndarray, tol: float = 1e-4) -> list:
    """Return [(node, feature, raw_value)] for single-snapshot scaled input (nodes, features)."""
    flagged = []
    for i, node in enumerate(bundle.node_order):
        for j, feat in enumerate(bundle.feature_columns):
            if feat in _IGNORED_FOR_OOD:
                continue
            v = scaled[i, j]
            if v < bundle.train_scaled_min[j] - tol or v > bundle.train_scaled_max[j] + tol:
                raw_v = v * bundle.scaler_scale[j] + bundle.scaler_mean[j]
                flagged.append((node, feat, float(raw_v)))
    return flagged
