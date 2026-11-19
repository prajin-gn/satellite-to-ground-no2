import os
import sys
from pathlib import Path
from pydantic import BaseModel

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

# Ensure both backend directory and project root are in sys.path
for p in [str(BACKEND_DIR), str(PROJECT_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

DATA_DIR = BACKEND_DIR / "data"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
OUTPUTS_DIR = BACKEND_DIR / "outputs"


class Settings(BaseModel):
    PROJECT_NAME: str = "AI-Based Spatial Downscaling of Satellite NO₂ Maps"
    API_V1_STR: str = "/api"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://localhost:8080"
    ]

    # Data paths
    TRAINING_DATA_PATH: Path = DATA_DIR / "training_data.parquet"
    BENGALURU_GRID_PATH: Path = DATA_DIR / "bengaluru_grid.parquet"
    MODEL_PATH: Path = ARTIFACTS_DIR / "model.joblib"
    MODEL_METADATA_PATH: Path = ARTIFACTS_DIR / "model_metadata.json"
    METRICS_PATH: Path = OUTPUTS_DIR / "metrics.json"
    VALIDATION_PREDICTIONS_PATH: Path = OUTPUTS_DIR / "validation_predictions.parquet"
    BENGALURU_GEOJSON_PATH: Path = OUTPUTS_DIR / "bengaluru_predictions.geojson"

    # Bengaluru coverage bounds
    BENGALURU_MIN_LAT: float = 12.80
    BENGALURU_MAX_LAT: float = 13.15
    BENGALURU_MIN_LON: float = 77.45
    BENGALURU_MAX_LON: float = 77.78


settings = Settings()
