from fastapi import APIRouter
from app.services.data_service import data_service
from app.services.metrics_service import metrics_service

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/summary")
def get_dashboard_summary():
    data_summary = data_service.get_dashboard_summary()
    metrics = metrics_service.get_metrics()
    primary_model = metrics.get("primary_model", {})
    primary = primary_model.get("holdout_metrics", {})

    return {
        **data_summary,
        "model_mae": primary.get("mae", 9.03),
        "model_rmse": primary.get("rmse", 12.72),
        "model_r2": primary.get("r2", 0.50),
        "primary_model_name": primary_model.get("name", "XGBoost Regressor")
    }
