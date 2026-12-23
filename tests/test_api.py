
import pytest
from fastapi.testclient import TestClient

from src.ml_pipeline.api.main import app
from fastapi.testclient import TestClient
from src.ml_pipeline.api.main import app
from src.ml_pipeline.api.service import PredictionService

VALID_INPUT = {
    "MedInc": 8.3252,
    "HouseAge": 41,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "California Housing Prediction API is running."
    }


def test_liveness_endpoint(client):
    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_readiness_endpoint(client):
    response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "model_loaded": True,
    }


def test_prediction_endpoint(client):
    response = client.post("/predict", json=VALID_INPUT)

    assert response.status_code == 200

    data = response.json()

    assert "predicted_price" in data
    assert isinstance(data["predicted_price"], float)
    assert data["predicted_price"] > 0
    assert data["currency"] == "USD"
    assert data["unit"] == "100,000 USD"


def test_prediction_rejects_missing_features(client):
    invalid_input = VALID_INPUT.copy()
    del invalid_input["MedInc"]

    response = client.post("/predict", json=invalid_input)

    assert response.status_code == 422


def test_prediction_rejects_invalid_values(client):
    invalid_input = VALID_INPUT.copy()
    invalid_input["Latitude"] = 50

    response = client.post("/predict", json=invalid_input)

    assert response.status_code == 422


def test_prediction_rejects_unexpected_features(client):
    invalid_input = VALID_INPUT.copy()
    invalid_input["UnexpectedFeature"] = 123

    response = client.post("/predict", json=invalid_input)

    assert response.status_code == 422



def test_prediction_handles_internal_errors(client, monkeypatch, caplog):
    service = client.app.state.prediction_service

    def failing_prediction(features):
        raise RuntimeError("Internal model failure")

    monkeypatch.setattr(service, "predict", failing_prediction)

    with caplog.at_level(
        "ERROR",
        logger="src.ml_pipeline.api.main",
    ):
        response = client.post("/predict", json=VALID_INPUT)

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Prediction failed."
    }

    # Internal details must not leak to API clients.
    assert "Internal model failure" not in response.text

    # But developers should see the error in server logs.
    assert "Prediction failed." in caplog.text
    assert "Internal model failure" in caplog.text


def test_application_fails_to_start_without_model(monkeypatch, tmp_path):
    missing_model = tmp_path / "missing_model.joblib"

    monkeypatch.setattr(
        "src.ml_pipeline.api.main.PredictionService",
        lambda: PredictionService(model_path=missing_model),
    )

    with pytest.raises(FileNotFoundError):
        with TestClient(app):
            pass