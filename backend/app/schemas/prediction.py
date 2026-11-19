from typing import Optional, Any
from pydantic import BaseModel, Field


class LocationPredictionRequest(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0, description="Latitude in decimal degrees")
    longitude: float = Field(..., ge=-180.0, le=180.0, description="Longitude in decimal degrees")


class LocationPredictionResponse(BaseModel):
    latitude: float
    longitude: float
    predicted_no2: float
    unit: str = "µg/m³"
    status: str
    message: Optional[str] = None
    nearest_cell_id: Optional[str] = None
    distance_km: Optional[float] = None
    features: Optional[dict[str, Any]] = None
    observation_date: Optional[str] = None


class ModelMetricsResponse(BaseModel):
    validation_methodology: str
    primary_model: dict[str, Any]
    model_comparison: list[dict[str, Any]]
    feature_importances: list[dict[str, Any]]
