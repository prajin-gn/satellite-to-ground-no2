from fastapi import APIRouter, Query
from app.services.metrics_service import metrics_service

router = APIRouter(prefix="/metrics", tags=["Model Performance"])


@router.get("")
def get_model_metrics():
    return metrics_service.get_metrics()


@router.get("/predictions")
def get_validation_predictions(
    sample_size: int = Query(400, ge=10, le=2000, description="Sample size for scatter plots")
):
    return metrics_service.get_validation_chart_data(sample_size=sample_size)
