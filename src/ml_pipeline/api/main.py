
from fastapi import FastAPI

app = FastAPI(
    title="California Housing Prediction API",
    description="An API for predicting California housing values using machine learning.",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "California Housing Prediction API is running."
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }
