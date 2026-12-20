
from pydantic import BaseModel, ConfigDict, Field


class HousingPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    MedInc: float = Field(gt=0, description="Median income in tens of thousands of dollars")
    HouseAge: float = Field(gt=0)
    AveRooms: float = Field(gt=0)
    AveBedrms: float = Field(gt=0)
    Population: float = Field(gt=0)
    AveOccup: float = Field(gt=0)
    Latitude: float = Field(ge=32, le=42)
    Longitude: float = Field(ge=-125, le=-114)


class HousingPredictionResponse(BaseModel):
    predicted_price: float
    currency: str = "USD"
    unit: str = "100,000 USD"
