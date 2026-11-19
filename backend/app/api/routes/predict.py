from fastapi import APIRouter, HTTPException
from app.schemas.prediction import LocationPredictionRequest, LocationPredictionResponse
from app.services.prediction_service import prediction_service

router = APIRouter(prefix="/predict", tags=["Prediction"])


@router.get("/grid-info")
def get_grid_info():
    """Returns metadata about the active prediction grid including observation date and coverage."""
    return prediction_service.get_grid_info()


@router.post("/location", response_model=LocationPredictionResponse)
def predict_by_location(req: LocationPredictionRequest):
    result = prediction_service.predict_location(req.latitude, req.longitude)
    if result["status"] == "error":
        return LocationPredictionResponse(
            latitude=req.latitude,
            longitude=req.longitude,
            predicted_no2=0.0,
            status="error",
            message=result["message"]
        )
    return LocationPredictionResponse(**result)
