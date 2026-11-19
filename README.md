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
│   ├── artifacts/                   # Saved XGBoost regression model (.joblib) & metadata
│   ├── outputs/                     # Metrics, validation predictions, and GeoJSON outputs
│   ├── scripts/                     # Artifact preparation and export script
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

### Backend (FastAPI)

1. Activate your Python environment:
   ```bash
   source .venv/bin/activate
   pip install -r backend/requirements.txt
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

1. **Dashboard Overview (`/`)**: Displays real-time KPIs (181 stations, 44,611 observations, MAE: 9.03 µg/m³, RMSE: 12.72 µg/m³, R²: 0.504), NO₂ distributions, and network preview map.
2. **Training Data Explorer (`/explorer`)**: Interactive Leaflet map with colored markers by air quality severity, station environmental buffer profiles, and paginated observations.
3. **Model Performance (`/performance`)**: Evaluation metrics, 5-fold `GroupShuffleSplit` cross-validation table, actual vs. predicted scatter plots, residual distribution, and baseline model comparison (`DummyRegressor` vs `LinearRegression` vs `XGBoost`).
4. **Location-Based NO₂ Prediction (`/prediction`)**: Click-to-predict Leaflet map within Bengaluru, coordinate validation, and environmental feature breakdown.
5. **Spatial Downscaling Map (`/spatial`)**: Full-width interactive Leaflet map rendering precomputed 702-cell downscaled NO₂ predictions with continuous color scales, layer controls, and click-to-inspect attributes.

---

## 5. Model Architecture & Metrics

- **Algorithm**: Fine-Tuned XGBoost Regressor (`n_estimators=500`, `learning_rate=0.05`, `max_depth=4`, `colsample_bytree=0.8`, `subsample=0.8`, `hist` binning).
- **Preprocessing Pipeline**: Scikit-learn `Pipeline` with `SimpleImputer(strategy='median')` and `StandardScaler()`.
- **Holdout Validation**: MAE = 9.03 µg/m³, RMSE = 12.72 µg/m³, R² = 0.504.
- **GroupShuffleSplit (5-Fold by Station)**: Mean MAE = 13.21 µg/m³, Mean RMSE = 17.42 µg/m³, Mean R² = 0.083.
