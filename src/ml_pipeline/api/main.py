
from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI, HTTPException

from src.ml_pipeline.api.schemas import (
    HousingPredictionRequest,
    HousingPredictionResponse,
)
from src.ml_pipeline.api.service import PredictionService

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.prediction_service = PredictionService()
    yield
    app.state.prediction_service = None


app = FastAPI(
    title="California Housing Prediction API",
    description="An API for predicting California housing values using machine learning.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "message": "California Housing Prediction API is running."
    }


@app.get("/health/live")
def liveness_check():
    return {"status": "alive"}


@app.get("/health/ready")
def readiness_check():
    service = getattr(app.state, "prediction_service", None)

    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    return {
        "status": "ready",
        "model_loaded": True,
    }

@app.post(
    "/predict",
    response_model=HousingPredictionResponse,
)
def predict_housing(
    request: HousingPredictionRequest,
):
    service = app.state.prediction_service

    try:
        prediction = service.predict(
            request.model_dump()
        )
    except Exception:
        logger.exception("Prediction failed.")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        )

    return HousingPredictionResponse(
        predicted_price=prediction
    )
