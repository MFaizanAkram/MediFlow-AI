"""Load the *previously trained* MediFlow GCN together with its preprocessing.

Nothing is re-trained or re-tuned here.  The class ``ResidualGCN`` is copied
verbatim from ``MediFlow_Model_Training.ipynb`` (Section 4) so that the saved
``state_dict`` loads with ``strict=True``.  The frozen validation-selected
decision threshold, the training-only ``StandardScaler`` and the normalised
adjacency matrix are loaded from the project artefacts.

Framework: plain PyTorch (the 7-node graph uses dense ops; PyTorch Geometric is
*not* used by the trained model and is therefore not required).
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from config import ARTIFACT_DIR


class ResidualGCN(nn.Module):
    """Input linear + 2 residual graph blocks + linear node head (verbatim copy)."""

    def __init__(self, in_features, hidden, dropout, adjacency):
        super().__init__()
        self.register_buffer("adjacency", torch.as_tensor(adjacency, dtype=torch.float32))
        self.input_layer = nn.Linear(in_features, hidden)
        self.graph1 = nn.Linear(hidden, hidden)
        self.graph2 = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = torch.relu(self.input_layer(x))
        h = self.dropout(torch.relu(h + self.graph1(self.adjacency @ h)))
        h = self.dropout(torch.relu(h + self.graph2(self.adjacency @ h)))
        return self.head(h).squeeze(-1)


@dataclass
class ModelBundle:
    """Everything needed for inference, with provenance."""

    model: ResidualGCN
    adjacency: np.ndarray
    feature_columns: list
    node_order: list
    threshold: float                 # validation-selected (max-F1) cut-off, frozen
    forecast_minutes: int
    congestion_queue: int
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    train_scaled_min: np.ndarray     # per-feature range of the *training* tensor (scaled units)
    train_scaled_max: np.ndarray
    train_raw_capacity_values: list  # distinct server_capacity values seen in training
    config: dict = field(default_factory=dict)
    checkpoint_meta: dict = field(default_factory=dict)
    source_dir: str = ""

    def describe(self) -> dict:
        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "framework": f"PyTorch {torch.__version__} (dense ResidualGCN, no PyG)",
            "architecture": self.config.get("architecture"),
            "hidden": self.checkpoint_meta.get("hidden"),
            "parameters": int(n_params),
            "input_features": self.feature_columns,
            "nodes": self.node_order,
            "target": f"queue >= {self.congestion_queue} in {self.forecast_minutes} minutes (binary, per department)",
            "output": "one logit per node -> sigmoid score (uncalibrated); class = score >= threshold",
            "threshold": self.threshold,
            "weights": self.checkpoint_meta.get("weights"),
            "validation_AP": self.checkpoint_meta.get("val_pr_auc_ap"),
        }


def load_model_bundle(artifact_dir: Path | str = ARTIFACT_DIR) -> ModelBundle:
    """Load checkpoint + scaler + adjacency and verify they are mutually consistent."""
    d = Path(artifact_dir)
    needed = ["best_gcn.pth", "best_model_configuration.json", "feature_scaler.pkl",
              "feature_columns.json", "adjacency_normalized.npy", "graph_nodes.csv", "gnn_train.npz"]
    missing = [n for n in needed if not (d / n).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Trained-model artefacts missing in {d}: {missing}. "
            "MediFlow will not substitute a fake model - copy the files from "
            "Project/Model/Evaluation and Project/Data/Improved.")

    cfg = json.loads((d / "best_model_configuration.json").read_text())
    features = json.loads((d / "feature_columns.json").read_text())
    nodes = pd.read_csv(d / "graph_nodes.csv").sort_values("node_id")["service"].tolist()
    A = np.load(d / "adjacency_normalized.npy")

    ckpt = torch.load(d / "best_gcn.pth", map_location="cpu", weights_only=True)
    meta = ckpt["config"]
    # ---- consistency checks between checkpoint, JSON config and data files ----
    assert ckpt["feature_columns"] == features == cfg["feature_columns"], "feature order mismatch"
    assert ckpt["node_order"] == nodes == cfg["node_order"], "node order mismatch"
    assert ckpt["in_features"] == len(features) and ckpt["num_nodes"] == len(nodes)
    assert meta["graph_connections"] is True, "best_gcn.pth must be the graph-enabled model"
    assert A.shape == (len(nodes), len(nodes)) and np.allclose(A, A.T)
    assert np.allclose(ckpt["model_state_dict"]["adjacency"].numpy(), A), \
        "adjacency buffer in checkpoint differs from adjacency_normalized.npy"

    model = ResidualGCN(ckpt["in_features"], meta["hidden"], meta["dropout"], A)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    with warnings.catch_warnings():            # scaler was pickled with another sklearn version
        warnings.simplefilter("ignore")
        scaler = joblib.load(d / "feature_scaler.pkl")
    assert list(scaler.feature_names_in_) == features, "scaler feature order mismatch"

    # Training-tensor range (scaled units) -> used to flag out-of-distribution inputs.
    Xtr = np.load(d / "gnn_train.npz")["X"]
    flat = Xtr.reshape(-1, Xtr.shape[-1])
    mn, mx = flat.min(axis=0), flat.max(axis=0)
    cap_idx = features.index("server_capacity")
    cap_raw = sorted({int(round(v)) for v in
                      np.unique(flat[:, cap_idx]) * scaler.scale_[cap_idx] + scaler.mean_[cap_idx]})

    return ModelBundle(
        model=model, adjacency=A, feature_columns=features, node_order=nodes,
        threshold=float(meta["threshold"]), forecast_minutes=int(cfg["forecast_minutes"]),
        congestion_queue=int(cfg["congestion_queue_threshold"]),
        scaler_mean=scaler.mean_.astype(np.float64), scaler_scale=scaler.scale_.astype(np.float64),
        train_scaled_min=mn, train_scaled_max=mx, train_raw_capacity_values=cap_raw,
        config=cfg, checkpoint_meta=meta, source_dir=str(d),
    )
