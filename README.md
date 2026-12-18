# AI-Based Spatial Downscaling of Satellite NO₂ Maps

An interactive web-based machine learning platform that downscales coarse satellite nitrogen dioxide ($\text{NO}_2$) observations into high-resolution surface concentration maps using multi-buffer geographical features.

---

## 1. System Architecture

```text
satellite-to-ground-no2/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI application & startup lifecycle
│   │   ├── config.py                # System settings & spatial bounds
│   │   ├── api/routes/              # REST API endpoints (dashboard, data, metrics, predict, spatial)
│   │   ├── services/                # Business logic (data, metrics, prediction, spatial)
│   │   ├── schemas/                 # Pydantic request/response models
│   │   └── ml/                      # Model loader and inference pipeline
│   ├── data/                        # Compact Parquet training & Bengaluru grid datasets
│   ├── artifacts/                   # Saved LightGBM regression model (.joblib) & metadata
│   ├── outputs/                     # Metrics, validation predictions, and GeoJSON outputs
│   ├── scripts/                     # Unified training & grid pipeline (run_pipeline.py)
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── views/                   # Vue 3 pages (Overview, Explorer, Performance, Predict, Spatial)
│   │   ├── components/              # Persistent Sidebar & Topbar
│   │   ├── services/api.js          # Axios API client
│   │   ├── router/index.js          # Vue Router configuration
│   │   └── assets/styles.css        # Minimalist scientific dashboard theme
│   ├── package.json
│   └── vite.config.js
│
├── no2-geospatial-scripts/
│   ├── extract_bengaluru_data.py    # Date-selectable geospatial extraction for Bengaluru
│   ├── extract_tropomi.py           # Sentinel-5P TROPOMI GEE extraction
│   ├── extract_features.py          # Dynamic World & MODIS GEE extraction
│   ├── extract_worldpop.py          # WorldPop population density extraction
│   ├── extract_roads.py             # OSM road density extraction via pyrosm
│   └── integrate_datasets.py        # Spatio-temporal merge into integrated dataset
│
├── notebooks/
│   ├── Model Building.ipynb         # Machine learning training & evaluation pipeline
│   ├── 01_data_exploration.ipynb   # Raw ground NO2 exploration
│   └── 02_eda.ipynb                # In-depth exploratory data analysis
│
└── PRD.md                           # Product Requirements Document
```

---

## 2. Bengaluru Geospatial Data Extraction Script

We have implemented `no2-geospatial-scripts/extract_bengaluru_data.py`. This script extracts all satellite observations, land-use classifications, vegetation indices, terrain elevations, population counts, and road densities for the Bengaluru region on any chosen date.

The output strictly follows the 73-column schema and formatting of `satellite-to-ground-no2/data/processed/no2_ground_station/integrated_no2_dataset.csv`, ready for direct ingestion by the ML model.

### Usage:

Extract for Bengaluru monitoring stations on a specific date:
```bash
python no2-geospatial-scripts/extract_bengaluru_data.py --date 2019-03-15 --mode stations
```

Extract a uniform spatial grid across Bengaluru for downscaled mapping:
```bash
python no2-geospatial-scripts/extract_bengaluru_data.py --date 2019-05-10 --mode grid --grid-res 0.03
```

**Options:**
- `--date YYYY-MM-DD`: Date to extract data for.
- `--mode {stations, grid}`: Extract for known monitoring stations or a regular grid.
- `--grid-res FLOAT`: Grid resolution in degrees when mode is `grid` (default: 0.03° ~ 3.3 km).
- `--output PATH`: Optional custom output CSV path.

*Note: If Google Earth Engine is authenticated (`earthengine authenticate`), the script queries live Sentinel-5P, Dynamic World, MODIS, and WorldPop collections. When offline, it automatically utilizes the local high-resolution geospatial feature archive.*

---

## 3. Running the Web Application

### Environment Setup (uv)

Install all project, ML, and backend dependencies in one command:
```bash
uv sync
```

### Unified Model Training & Grid Pipeline

To train/evaluate all candidate models (with 5-fold random `KFold` CV), export the best model artifacts, and regenerate the Bengaluru spatial grid & GeoJSON:
```bash
uv run python backend/scripts/run_pipeline.py
```
Optional flags:
- `--file PATH`: Use a specific Bengaluru grid CSV file.
- `--date YYYY-MM-DD`: Select `bengaluru_grid_YYYY-MM-DD.csv` or set fallback date context.
- `--grid-only`: Skip training and only regenerate Bengaluru grid & GeoJSON from the active `model.joblib`.

### Backend (FastAPI)

1. Activate your Python environment (or use `uv run`):
   ```bash
   uv sync
   source .venv/bin/activate
   ```

2. Start the API server:
   ```bash
   cd backend
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```
   *API documentation will be available at [http://localhost:8000/docs](http://localhost:8000/docs)*.

### Frontend (Vue.js 3 + Vite + Leaflet)

1. Install dependencies:
   ```bash
   cd frontend
   npm install
   ```

2. Start the development server:
   ```bash
   npm run dev
   ```
   *The application will open at [http://localhost:5173](http://localhost:5173)*.

---

## 4. Key Application Features

1. **Dashboard Overview (`/`)**: Displays real-time KPIs (181 stations, 44,611 observations, MAE: 6.82 µg/m³, RMSE: 10.25 µg/m³, R²: 0.678), NO₂ distributions, and network preview map.
2. **Training Data Explorer (`/explorer`)**: Interactive Leaflet map with colored markers by air quality severity, station environmental buffer profiles, and paginated observations.
3. **Model Performance (`/performance`)**: Evaluation metrics, 5-fold random `KFold` cross-validation table, actual vs. predicted scatter plots, residual distribution, and model comparison (`DummyRegressor`, `LinearRegression`, `XGBoost`, `LightGBM`, `Stacking`, and `Voting` ensembles).
4. **Location-Based NO₂ Prediction (`/prediction`)**: Click-to-predict Leaflet map within Bengaluru, coordinate validation, and environmental feature breakdown.
5. **Spatial Downscaling Map (`/spatial`)**: Full-width interactive Leaflet map rendering precomputed downscaled NO₂ predictions (`bengaluru_grid_2026-01-01.csv`) with continuous color scales, layer controls, and click-to-inspect attributes.

---

## 5. Model Architecture & Metrics

- **Algorithm**: Tuned LightGBM Regressor (`n_estimators=1500`, `learning_rate=0.025`, `max_depth=7`, `num_leaves=63`, `min_child_samples=30`, `subsample=0.7`, `colsample_bytree=0.6`, `reg_alpha=1.0`, `reg_lambda=10`, `min_split_gain=0.05`, `path_smooth=1.0`).
- **Features**: 71 total features (59 base satellite/geospatial features + 12 engineered temporal, log-TROPOMI, interaction, and land-use ratio features).
- **Preprocessing Pipeline**: Scikit-learn `Pipeline` with `SimpleImputer(strategy='median')` and `StandardScaler()`.
- **Holdout Validation (80/20)**: MAE = 6.82 µg/m³, RMSE = 10.25 µg/m³, R² = 0.678.
- **Random 5-Fold Cross-Validation (`KFold`, `shuffle=True`)**: Mean MAE = 6.88 ± 0.09 µg/m³, Mean RMSE = 10.32 ± 0.10 µg/m³, Mean R² = 0.681 ± 0.007.
