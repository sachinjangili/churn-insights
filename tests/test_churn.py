import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from churn.api import create_app
from churn.schema import FEATURES

ROOT = Path(__file__).resolve().parents[1]
CUSTOMER = dict(call_failures=3, complaint=0, subscription_months=40, charge_band=3,
                call_seconds=6000, call_count=100, sms_count=70, distinct_numbers=22, tariff_plan=1)


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as test:
        yield test


def test_dashboard(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Churn Insights" in response.text
    assert "/predict" in response.text


def test_health_and_docs(client):
    assert client.get("/health").json() == {"status": "ready"}
    assert client.get("/openapi.json").status_code == 200


def test_prediction(client):
    response = client.post("/predict", json=CUSTOMER)
    assert response.status_code == 200
    data = response.json()
    assert 0 <= data["risk_score"] <= 1
    assert data["flag_for_review"] == (data["risk_score"] >= data["threshold"])
    assert client.post("/predict", json=CUSTOMER).json() == data


@pytest.mark.parametrize("invalid", [
    {"call_failures": -1}, {"complaint": 2}, {"tariff_plan": 3},
    {"call_seconds": "500"}, {"charge_band": 11}, {"Churn": 1},
    {"sms_count": 1.5},
])
def test_invalid_input(client, invalid):
    assert client.post("/predict", json=CUSTOMER | invalid).status_code == 422


def test_missing_field(client):
    assert client.post("/predict", json={}).status_code == 422


def test_batch(client):
    response = client.post("/predict/batch", json=[CUSTOMER, CUSTOMER])
    assert response.status_code == 200
    assert response.json() == [client.post("/predict", json=CUSTOMER).json()] * 2


@pytest.mark.parametrize("n", [0, 101])
def test_batch_bounds(client, n):
    assert client.post("/predict/batch", json=[CUSTOMER] * n).status_code == 422


def test_evaluation_integrity(client):
    data = client.get("/metrics").json()
    assert data == json.loads((ROOT / "reports/metrics.json").read_text())
    assert data["sha256"] == hashlib.sha256((ROOT / "data/customer_churn.csv").read_bytes()).hexdigest()
    assert sum(split["rows"] for split in data["splits"].values()) == data["rows"]
    assert sum(sum(row) for row in data["test"]["confusion_matrix"]) == data["splits"]["test"]["rows"]
    assert data["test"]["average_precision"] > data["test_baseline"]["average_precision"]
    assert data["features"] == list(FEATURES)
    assert data["selected_model"] in {"logistic_regression", "random_forest"}


def test_all_source_rows_pass_schema():
    import pandas as pd
    from churn.schema import Customer

    raw = pd.read_csv(ROOT / "data/customer_churn.csv")
    rows = raw[list(FEATURES.values())].rename(columns={v: k for k, v in FEATURES.items()})
    for row in rows.to_dict(orient="records"):
        Customer.model_validate(row)
