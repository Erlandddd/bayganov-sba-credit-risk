import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_metrics():
    response = client.get("/metrics")

    assert response.status_code == 200

    data = response.json()

    assert data["processed_batches"] == 4
    assert data["total_records"] == 176150
    assert "roc_auc" in data
    assert "pr_auc" in data


def test_predict():
    loan = {
        "Term": 120,
        "NoEmp": 10,
        "NewExist": 2,
        "CreateJob": 2,
        "RetainedJob": 8,
        "FranchiseCode": 1,
        "UrbanRural": 1,
        "RevLineCr": "N",
        "LowDoc": "N",
        "NAICS": 541110,
        "GrAppv": 100000,
        "SBA_Appv": 75000
    }

    response = client.post("/predict", json=loan)

    assert response.status_code == 200

    data = response.json()

    assert 0 <= data["default_probability"] <= 1
    assert data["risk_level"] in ["low", "high"]


def test_predict_invalid_term():
    loan = {
        "Term": 0,
        "NoEmp": 10,
        "NewExist": 2,
        "CreateJob": 2,
        "RetainedJob": 8,
        "FranchiseCode": 1,
        "UrbanRural": 1,
        "RevLineCr": "N",
        "LowDoc": "N",
        "NAICS": 541110,
        "GrAppv": 100000,
        "SBA_Appv": 75000
    }

    response = client.post("/predict", json=loan)

    assert response.status_code == 422
