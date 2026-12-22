"""Inference wrapper around the trained ResidualGCN.

What the trained model can and cannot say
-----------------------------------------
* It outputs ONE number per department: a sigmoid score for the event
  "queue >= 5 fifteen minutes from now".  Training used a positively weighted
  loss, so the score is a *ranking score, not a calibrated probability*, and it
  is not a "confidence".
* It does NOT output patient load, queue length or utilisation, and its
  horizon is fixed at 15 minutes.  MediFlow therefore never displays a
  "predicted queue length / utilisation" - doing so would require a different
  model or an invented formula.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from models.model_loader import ModelBundle, load_model_bundle
from models.preprocessing import out_of_distribution, scale_features


@dataclass
class Prediction:
    time_min: float
    scores: np.ndarray                 # (7,) sigmoid scores in [0, 1]
    flags: np.ndarray                  # (7,) bool, score >= frozen threshold
    threshold: float
    horizon_min: int
    ood: list = field(default_factory=list)   # [(node, feature, raw_value)]
    raw_features: np.ndarray | None = None

    def as_dict(self, nodes):
        return {n: {"score": float(s), "congestion_predicted": bool(f)}
                for n, s, f in zip(nodes, self.scores, self.flags)}


class GNNPredictor:
    """Thin stateless wrapper: raw feature matrix -> congestion scores."""

    #: features that depend on the *staffing level* (never seen outside {1,2} servers in training)
    STAFFING_FEATURES = ("server_capacity", "utilization")

    def __init__(self, bundle: ModelBundle | None = None, support_guard: bool = True):
        """``support_guard`` clamps the staffing-dependent features to the range seen in training
        (weights, scaler and all other features are untouched).  Without it, the dynamic staffing
        chosen by the allocator pushes ``server_capacity`` to 0 or 3, which the model never saw."""
        self.bundle = bundle or load_model_bundle()
        self.support_guard = support_guard
        self._staff_idx = [self.bundle.feature_columns.index(f) for f in self.STAFFING_FEATURES]
        torch.set_num_threads(1)

    # ------------------------------------------------------------------ #
    @property
    def nodes(self):
        return self.bundle.node_order

    @property
    def threshold(self) -> float:
        return self.bundle.threshold

    @property
    def horizon_min(self) -> int:
        return self.bundle.forecast_minutes

    @torch.no_grad()
    def score_scaled(self, X: np.ndarray) -> np.ndarray:
        """Scaled tensor (batch, 7, 11) -> sigmoid scores (batch, 7).  Used by tests."""
        self.bundle.model.eval()
        t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        return torch.sigmoid(self.bundle.model(t)).numpy()

    def predict(self, raw_features: np.ndarray, time_min: float = 0.0) -> Prediction:
        scaled = scale_features(self.bundle, raw_features)
        ood = out_of_distribution(self.bundle, scaled)       # reported on the *unclamped* input
        if self.support_guard:
            scaled = scaled.copy()
            for j in self._staff_idx:
                scaled[:, j] = np.clip(scaled[:, j], self.bundle.train_scaled_min[j],
                                       self.bundle.train_scaled_max[j])
        scores = self.score_scaled(scaled[None, ...])[0]
        return Prediction(
            time_min=float(time_min), scores=scores,
            flags=scores >= self.bundle.threshold,
            threshold=self.bundle.threshold, horizon_min=self.bundle.forecast_minutes,
            ood=ood,
            raw_features=np.asarray(raw_features, dtype=np.float64).copy(),
        )
