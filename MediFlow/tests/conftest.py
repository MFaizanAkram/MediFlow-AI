import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from models.gnn_inference import GNNPredictor
from simulation.department import load_hospital_definition


@pytest.fixture(scope="session")
def defn():
    return load_hospital_definition()


@pytest.fixture(scope="session")
def predictor():
    return GNNPredictor()
