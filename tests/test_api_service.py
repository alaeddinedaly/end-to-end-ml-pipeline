
from pathlib import Path

import src.ml_pipeline.api.service as service_module


def test_service_uses_default_model_path(monkeypatch):
    loaded_paths = []

    def fake_load_model(path):
        loaded_paths.append(path)
        return object()

    monkeypatch.setattr(service_module, "load_model", fake_load_model)

    service_module.PredictionService()

    assert loaded_paths == [str(service_module.DEFAULT_MODEL_PATH)]


def test_service_uses_environment_model_path(monkeypatch):
    custom_path = Path("custom/production_model.joblib")
    loaded_paths = []

    def fake_load_model(path):
        loaded_paths.append(path)
        return object()

    monkeypatch.setattr(service_module, "load_model", fake_load_model)
    monkeypatch.setenv("ML_MODEL_PATH", str(custom_path))

    service_module.PredictionService()

    assert loaded_paths == [str(custom_path)]


def test_service_uses_explicit_model_path(monkeypatch):
    custom_path = Path("models/test_model.joblib")
    loaded_paths = []

    def fake_load_model(path):
        loaded_paths.append(path)
        return object()

    monkeypatch.setattr(service_module, "load_model", fake_load_model)

    service_module.PredictionService(model_path=custom_path)

    assert loaded_paths == [custom_path]
