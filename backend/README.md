# NO₂ Dashboard Backend API

FastAPI REST API service for AI-based spatial downscaling of satellite NO₂ maps across Bengaluru and India.

## Setup & Running

### 1. Environment Setup
From the project root using `uv`:
```bash
uv sync
source .venv/bin/activate
```
Or with `pip` inside `backend/`:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Artifacts & Precomputed Predictions (Already Included)
If you ever want to re-train all candidate models from `integrated_no2_dataset.csv` and recompute the Bengaluru spatial grid:
```bash
uv run python backend/scripts/run_pipeline.py
```
To only regenerate the Bengaluru grid & GeoJSON using the active `model.joblib`:
```bash
uv run python backend/scripts/run_pipeline.py --grid-only
```

### 3. Start Backend Server
From the `backend` directory:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Or from the project root:
```bash
python -m uvicorn backend.app.main:app --reload --port 8000
```

Interactive OpenAPI docs will be available at: [http://localhost:8000/docs](http://localhost:8000/docs)

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Backend and ML pipeline status |
| `GET` | `/api/dashboard/summary` | Overall dataset KPIs & NO₂ distributions |
| `GET` | `/api/data/stations` | All 181 monitoring ground stations with average measurements |
| `GET` | `/api/data/stations/{id}` | Comprehensive environmental features and recent observations for a station |
| `GET` | `/api/data/observations` | Paginated training observations with filter parameters |
| `GET` | `/api/metrics` | Model evaluation metrics (Holdout & 5-Fold Random KFold CV) |
| `GET` | `/api/metrics/predictions` | Validation actual vs predicted scatter and residual data |
| `POST` | `/api/predict/location` | Run inference on coordinates within Bengaluru |
| `GET` | `/api/spatial/bengaluru` | Precomputed GeoJSON grid of downscaled NO₂ concentrations |

### Example Prediction Request
```bash
curl -X POST http://localhost:8000/api/predict/location \
  -H "Content-Type: application/json" \
  -d '{"latitude": 12.9716, "longitude": 77.5946}'
```

### Example Prediction Response
```json
{
  "latitude": 12.9716,
  "longitude": 77.5946,
  "predicted_no2": 27.77,
  "unit": "µg/m³",
  "status": "success",
  "nearest_cell_id": "BLR_CELL_12_11",
  "distance_km": 0.395,
  "features": {
    "satellite_no2_scaled": 4.12,
    "cloud_fraction": 0.12,
    "population_density_3km": 14250.0,
    "road_density_3km": 21.4,
    "built_3km": 0.62
  }
}
```
