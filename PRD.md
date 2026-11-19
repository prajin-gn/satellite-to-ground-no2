# Product Requirements Document (PRD)
# AI-Based Spatial Downscaling of Satellite NO₂ Maps

**Version:** 1.0  
**Project Type:** Academic Mini Project  
**Frontend:** Vue.js 3 + Vite + Bootstrap 5  
**Backend:** Python + FastAPI  
**Mapping:** Leaflet  
**Storage:** Parquet, CSV, JSON, GeoJSON  

---

# 1. Product Overview

## 1.1 Project Description

The AI-Based Spatial Downscaling of Satellite NO₂ Maps application is an interactive web-based platform that uses machine learning to estimate ground-level nitrogen dioxide (NO₂) concentrations from satellite observations and geographical features.

The application uses a trained regression model to estimate ground-level NO₂ concentrations in µg/m³ using features such as:

- TROPOMI satellite NO₂ column density.
- Population density.
- Road density.
- Land-use characteristics.
- Vegetation and water coverage.
- Other geographical and environmental features used during model training.

The application provides an interface for exploring the training dataset, understanding model performance, obtaining location-based NO₂ predictions, and visualizing spatially distributed NO₂ concentrations across Bengaluru.

## 1.2 Product Objectives

The primary objectives are:

1. Provide an interactive geographical interface for exploring the training dataset and monitoring stations.
2. Present model evaluation metrics and visualizations to communicate regression performance.
3. Allow users to obtain ground-level NO₂ predictions by selecting a location within Bengaluru.
4. Generate and visualize spatial NO₂ prediction maps for Bengaluru.
5. Provide an intuitive and professional interface suitable for an academic project demonstration.

## 1.3 Target Users

- Academic project evaluators.
- Students and researchers interested in air quality.
- Users interested in exploring NO₂ concentrations across Bengaluru.

No user registration or authentication is required.

---

# 2. Technology Stack

| Component | Technology |
|---|---|
| Frontend framework | Vue.js 3 |
| Frontend scaffolding | Vite |
| Styling | Bootstrap 5 |
| Backend framework | FastAPI |
| Programming language | Python |
| Mapping library | Leaflet |
| Charting library | Chart.js |
| API communication | Axios |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Geospatial processing | GeoPandas, Shapely |
| Data storage | CSV, Parquet, JSON |
| Spatial output | GeoJSON |

The frontend and backend must be independent applications communicating through REST APIs.

---

# 3. Functional Requirements

## 3.1 Module 1: Dashboard Overview

**Objective:** Provide an overview of the dataset and trained model.

The dashboard landing page should display:

### Key performance indicators

- Total number of monitoring stations.
- Total number of training observations.
- Model MAE.
- Model RMSE.
- Model R².

### Additional visualizations

- Distribution of ground-level NO₂ concentrations.
- Distribution of satellite NO₂ measurements.
- Map preview showing monitoring station locations.
- Brief project description.

All metrics must be retrieved from the backend. Do not hardcode evaluation values into the frontend.

## 3.2 Module 2: Training Data Explorer

**Objective:** Allow users to inspect the training dataset geographically and understand the features associated with individual observations.

### Interactive map

Display the geographical locations of monitoring stations using Leaflet.

Requirements:

- Display all available monitoring station locations.
- Use marker clustering when necessary.
- Allow users to zoom and pan.
- Markers should have an appropriate visual representation based on ground-level NO₂.
- Clicking a marker should display detailed station information.

### Station information panel

When a user selects a station, display:

**Station information**
- Station name.
- Latitude.
- Longitude.
- Observation date/time.

**NO₂ measurements**
- Ground-level NO₂ concentration.
- Satellite NO₂ column density.

**Geographical features**
- Population density.
- Population count.
- Road density.
- Vegetation coverage.
- Cropland coverage.
- Water coverage.
- Other available model features.

Only display fields that actually exist in the dataset.

### Filters

Provide filters for:

- Monitoring station.
- Year.
- NO₂ concentration range.

### Data table

Include a paginated table containing the underlying training observations.

Users should be able to inspect and filter observations.

## 3.3 Module 3: Model Performance

**Objective:** Communicate how accurately the trained regression model predicts ground-level NO₂.

### Evaluation metrics

Display:

- Mean Absolute Error (MAE).
- Mean Squared Error (MSE).
- Root Mean Squared Error (RMSE).
- R² score.

Include appropriate units for error metrics.

### Visualizations

1. Actual vs Predicted Scatter Plot.
   - X-axis: Actual ground-level NO₂.
   - Y-axis: Predicted ground-level NO₂.
   - Include a reference diagonal line.

2. Residual Distribution.
   - Display the distribution of prediction residuals.

3. Residuals vs Predicted Values.
   - Identify systematic prediction errors.

4. Model Comparison (optional).
   - Compare multiple trained regression models if their evaluation results are available.

### Validation information

Display the validation methodology.

Example:

GroupShuffleSplit by monitoring station.

The interface must distinguish training metrics from validation metrics. Validation metrics should be emphasized.

All metrics and visualization data must come from actual model evaluation results.

## 3.4 Module 4: Location-Based NO₂ Prediction

**Objective:** Allow users to obtain a ground-level NO₂ prediction by selecting a location within Bengaluru.

This is a core feature of the application.

### User interaction

Provide two ways of selecting a location:

1. Enter latitude and longitude manually.
2. Select a location directly on the Leaflet map.

### Geographical restrictions

Predictions are supported ONLY within the Bengaluru region covered by the pre-downloaded spatial dataset.

Requirements:

- Validate whether the selected coordinates fall within the supported geographical boundary.
- Check whether the required environmental features are available for the selected location.
- Reject unsupported locations.
- Display a clear message when a location falls outside the supported region.
- Do not generate predictions using arbitrary or fabricated feature values.

### Prediction workflow

1. User selects a location.
2. Frontend sends latitude and longitude to FastAPI.
3. Backend validates the coordinates.
4. Backend retrieves the pre-downloaded geographical and environmental features associated with that location.
5. Backend applies the exact preprocessing pipeline used during model training.
6. The trained regression model generates a prediction.
7. Backend returns the predicted NO₂ concentration.
8. Frontend displays the prediction.

### Prediction result

Display:

- Predicted ground-level NO₂ concentration.
- Unit: µg/m³.
- Selected latitude and longitude.
- Location availability status.
- Available input feature information.

Use a clear visual representation of the prediction.

The interface must not imply that the prediction is a live sensor measurement.

### Important technical constraint

The application must not download satellite or environmental data dynamically when a user requests a prediction.

All required geographical and environmental features must be prepared and stored beforehand.

The prediction endpoint should only perform feature retrieval, preprocessing, and model inference.

## 3.5 Module 5: Spatial NO₂ Map Generation

**Objective:** Generate and visualize a spatial distribution of predicted ground-level NO₂ concentrations across Bengaluru.

This is the primary showcase feature.

### Map requirements

- Display Bengaluru using Leaflet.
- Display the spatial distribution of predicted NO₂.
- Use a continuous colour scale to represent predicted concentrations.
- Include a colour legend with NO₂ concentration units.
- Allow zooming and panning.
- Allow users to inspect predicted values by selecting locations.
- Include a toggle to display monitoring station locations.
- Include a toggle to display available ground-level monitoring observations.

### Map generation workflow

The spatial prediction map should be generated beforehand.

1. Prepare a geographical grid covering the supported Bengaluru region.
2. Extract or associate the pre-downloaded features with every grid point.
3. Apply the trained regression pipeline in batches.
4. Generate predictions for all valid grid points.
5. Save the results as GeoJSON.
6. FastAPI serves the generated GeoJSON.
7. Vue.js retrieves and visualizes the results using Leaflet.

### Map controls

Include:

- Layer visibility controls.
- Prediction colour legend.
- Zoom controls.
- Location inspection.
- Optional opacity control.

### Performance requirements

- Avoid sending unnecessarily large datasets to the browser.
- Use simplified spatial representations where appropriate.
- Support loading indicators while the map is being fetched.
- Display a useful error message if map data is unavailable.

---

# 4. Non-Functional Requirements

## 4.1 Performance

- Load the trained model once during backend application startup.
- Do not reload the model for every prediction request.
- Use batch inference for spatial map generation.
- Cache static dataset summaries and map responses where appropriate.
- Implement pagination for large training datasets.

## 4.2 Reliability

- Validate all API inputs.
- Handle missing features.
- Handle unsupported coordinates.
- Handle missing model artifacts.
- Provide meaningful API error responses.
- Avoid silently substituting missing geographical features.

## 4.3 Security

- No authentication or user registration is required.
- Validate all incoming requests.
- Restrict CORS to configured frontend origins.
- Do not expose local filesystem paths or internal model artifacts through public endpoints.

## 4.4 Maintainability

- Keep frontend and backend code separate.
- Use modular API routes and service layers.
- Keep model inference separate from data processing.
- Use environment variables for configuration.
- Document API endpoints and project setup.

---

# 5. UI/UX Design Requirements

## 5.1 Design Direction

The application should have a minimalistic, modern, professional scientific dashboard aesthetic.

The interface should resemble a professional environmental analytics or geospatial intelligence platform.

### Colour palette

Use a restrained neutral palette.

| Element | Suggested colour |
|---|---|
| Main background | #F8FAFC |
| Sidebar | #FFFFFF |
| Cards | #FFFFFF |
| Primary text | #1E293B |
| Secondary text | #64748B |
| Borders | #E2E8F0 |
| Primary accent | #16856B |
| Secondary accent | #0F766E |
| Success | #16A34A |
| Warning | #D97706 |
| Error | #DC2626 |

### Strict design restrictions

- Do NOT use purple-blue gradients.
- Do NOT use neon colours.
- Do NOT use excessive gradients.
- Avoid overly rounded cards and excessive shadows.
- Avoid unnecessary animations.
- Avoid visually crowded dashboards.
- Avoid oversized typography.
- Do not use generic AI-generated dashboard styling.

Use whitespace, subtle borders, consistent spacing, and restrained accent colours.

Maps may use their own scientific colour scales to represent NO₂ concentrations.

## 5.2 Layout

Use a persistent left sidebar and a main content area.

Sidebar navigation:

1. Overview
2. Data Explorer
3. Model Performance
4. NO₂ Prediction
5. Spatial Map

The sidebar should include the project name and a simple scientific/environmental icon.

The main content area should have:

- Page title.
- Short page description.
- Relevant filters and controls.
- Content cards.
- Responsive layouts.

## 5.3 Responsiveness

The application should work on:

- Desktop.
- Laptop.
- Tablet.

Prioritize desktop usability because the application is primarily intended for academic demonstrations.

---

# 6. Backend Architecture

Use FastAPI with a modular structure.

Suggested backend structure:

```text
backend/
├── app/
│   ├── main.py
│   ├── config.py
│   │
│   ├── api/
│   │   └── routes/
│   │       ├── dashboard.py
│   │       ├── data.py
│   │       ├── metrics.py
│   │       ├── predict.py
│   │       └── spatial.py
│   │
│   ├── services/
│   │   ├── data_service.py
│   │   ├── prediction_service.py
│   │   ├── metrics_service.py
│   │   └── spatial_service.py
│   │
│   ├── schemas/
│   │   ├── prediction.py
│   │   └── station.py
│   │
│   └── ml/
│       ├── model_loader.py
│       └── inference.py
│
├── data/
│   ├── training_data.parquet
│   └── bengaluru_grid.parquet
│
├── artifacts/
│   ├── model.joblib
│   └── model_metadata.json
│
├── outputs/
│   ├── metrics.json
│   ├── validation_predictions.parquet
│   └── bengaluru_predictions.geojson
│
├── requirements.txt
└── README.md
```

## 6.1 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /api/health | Backend health |
| GET | /api/dashboard/summary | Dashboard statistics |
| GET | /api/data/stations | Monitoring station locations |
| GET | /api/data/stations/{id} | Individual station details |
| GET | /api/data/observations | Paginated training observations |
| GET | /api/metrics | Model evaluation metrics |
| GET | /api/metrics/predictions | Validation predictions |
| POST | /api/predict/location | Location-based NO₂ prediction |
| GET | /api/spatial/bengaluru | Precomputed Bengaluru prediction map |

## 6.2 Prediction API

Example request:

```json
{
  "latitude": 12.9716,
  "longitude": 77.5946
}
```

Example response:

```json
{
  "latitude": 12.9716,
  "longitude": 77.5946,
  "predicted_no2": 28.4,
  "unit": "µg/m³",
  "status": "success"
}
```

The actual response should also include relevant metadata about the selected location and feature availability.

---

# 7. Data and Machine Learning Requirements

The application must integrate with an existing trained regression model.

### Target variable

`ground_no2`

### Primary satellite feature

TROPOMI NO₂ column density.

### Additional features

Use the exact features included in the final trained model.

Examples include:

- Population density.
- Population count.
- Road density.
- Vegetation coverage.
- Cropland coverage.
- Water coverage.
- Other geographical features.

### Model integration requirements

1. Load the complete fitted Scikit-learn pipeline.
2. Preserve the original feature names and ordering.
3. Use the same preprocessing transformations as model training.
4. Handle categorical and numerical features consistently.
5. Never refit preprocessing during inference.
6. Do not retrain the model automatically when starting the dashboard.
7. Load model metrics and metadata from saved evaluation artifacts.

The application must not assume that a generic model or sample data is equivalent to the actual trained model.

---

# 8. Project Scope

## In Scope

- Training data exploration.
- Monitoring station visualization.
- Model performance dashboard.
- Location-based prediction within Bengaluru.
- Precomputed spatial NO₂ map.
- Interactive Leaflet maps.
- FastAPI REST APIs.
- Vue.js frontend.
- Responsive interface.

## Out of Scope

- User registration and authentication.
- Live satellite data downloading.
- Real-time satellite processing.
- Live sensor integration.
- Predictions outside Bengaluru.
- Online model training.
- User prediction history.
- Cloud-based database management.

---

# 9. Acceptance Criteria

The project will be considered functionally complete when:

1. The application starts successfully using separate frontend and backend development servers.
2. The dashboard displays actual model evaluation metrics.
3. Monitoring stations appear on an interactive Leaflet map.
4. Selecting a station displays its associated training data and geographical features.
5. The model performance page displays actual vs predicted values and regression metrics.
6. A user can select a location within the supported Bengaluru region and receive a prediction.
7. A location outside the supported region is rejected with a clear error message.
8. Predictions use pre-downloaded geographical features rather than dynamically downloading data.
9. The Bengaluru spatial prediction map loads and displays the precomputed results.
10. Users can interact with the spatial map and inspect predicted NO₂ concentrations.
11. The frontend and backend communicate through working REST APIs.
12. The application follows the specified minimalistic design requirements.
13. The application does not display fabricated model metrics, predictions, or training observations.

---

# 10. Future Enhancements

Potential future improvements include:

- Integration with live satellite data.
- Support for additional Indian cities.
- Historical NO₂ comparison.
- Time-series prediction.
- Multiple model comparison.
- Improved spatial resolution.
- Integration with live ground monitoring stations.

These features are not part of the initial implementation.

---

# Appendix A: Implementation Instructions

The application must be developed incrementally, beginning with the backend foundation and then implementing the frontend.

The developer should inspect the existing machine learning project and integrate the actual trained model, datasets, preprocessing pipeline, and evaluation artifacts.

Do not invent data schemas, feature names, model metrics, or geographical coverage.

If required artifacts are missing, clearly identify them and provide an appropriate integration point instead of fabricating data.

The priority is a working end-to-end academic demonstration, not unnecessary enterprise infrastructure.
