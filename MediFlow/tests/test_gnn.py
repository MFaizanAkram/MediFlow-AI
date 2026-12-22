import json, numpy as np, pandas as pd, pytest, torch
import config as C
from models.model_loader import load_model_bundle
from models.gnn_inference import GNNPredictor
from models.preprocessing import scale_features
from simulation.hospital_simulator import FEATURES


def test_dimensions_match_training(predictor):
    b = predictor.bundle
    assert b.feature_columns == FEATURES and len(b.node_order) == 7 and b.adjacency.shape == (7, 7)
    assert b.model.input_layer.in_features == 11
    assert json.loads((C.ARTIFACT_DIR / "feature_columns.json").read_text()) == FEATURES
    assert b.forecast_minutes == 15 and b.congestion_queue == 5


def test_node_order_matches_hospital(defn, predictor):
    assert predictor.nodes == defn.names


def test_trained_weights_reproduce_saved_test_scores(predictor):
    X = np.load(C.ARTIFACT_DIR / "gnn_test.npz")["X"]
    got = predictor.score_scaled(X)
    ref = pd.read_csv(C.ARTIFACT_DIR / "test_predictions.csv").sort_values(["run_id", "time_min", "node_id"])
    assert np.abs(got - ref["gcn_graph_score"].to_numpy().reshape(got.shape)).max() < 1e-5
    assert ((got >= predictor.threshold).astype(int).ravel() == ref["gcn_graph_prediction"].to_numpy()).all()


def test_preprocessing_reproduces_training_tensors(predictor):
    snaps = pd.read_csv(C.DATA_DIR / "graph_snapshots.csv")
    splits = pd.read_csv(C.ARTIFACT_DIR / "simulation_run_splits.csv")
    test_runs = splits[splits["split"] == "test"]["run_id"].tolist()
    s = snaps[snaps.run_id.isin(test_runs)].sort_values(["run_id", "time_min", "node_id"])
    raw = s[FEATURES].to_numpy().reshape(-1, 7, 11)
    X = np.load(C.ARTIFACT_DIR / "gnn_test.npz")["X"]
    assert np.abs(scale_features(predictor.bundle, raw) - X).max() < 2e-5


def test_predict_output_and_guard(defn, predictor):
    raw = np.zeros((7, 11)); raw[:, 7] = 1; raw[:, 9] = 0.5
    raw[0, 7] = 3; raw[1, 7] = 0                     # staffing never seen in training
    p = predictor.predict(raw, 540)
    assert p.scores.shape == (7,) and ((p.scores >= 0) & (p.scores <= 1)).all()
    assert any(o[1] == "server_capacity" for o in p.ood)
    off = GNNPredictor(predictor.bundle, support_guard=False).predict(raw, 540)
    assert not np.allclose(off.scores[[0, 1]], p.scores[[0, 1]])          # guard changes only those nodes' inputs


def test_missing_model_files_are_reported_not_faked(tmp_path):
    with pytest.raises(FileNotFoundError, match="will not substitute a fake model"):
        load_model_bundle(tmp_path)


def test_wrong_feature_count_rejected(predictor):
    with pytest.raises(ValueError):
        predictor.predict(np.zeros((7, 10)))
