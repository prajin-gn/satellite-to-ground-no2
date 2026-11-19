#!/usr/bin/env python3
"""
Prepare Backend Artifacts, Models, Metrics, and Bengaluru Spatial Predictions
=============================================================================
This script reproduces the exact model training pipeline from `Model Building.ipynb`,
computes all evaluation metrics, exports the fitted Scikit-Learn pipeline to joblib,
saves validation predictions, prepares the Bengaluru prediction grid, and generates
the GeoJSON for spatial visualization on Leaflet.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
OUTPUTS_DIR = BASE_DIR / "outputs"

DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

INPUT_CSV = PROJECT_ROOT / "data" / "processed" / "no2_ground_station" / "integrated_no2_dataset.csv"

DROP_COLS = [
    "year", "station", "satellite_lat", "satellite_lon", "image_id",
    "satellite_time_ist", "satellite_time_utc", "From Date", "To Date",
    "ground_time", "time_difference_minutes", "lat", "lon"
]


def train_and_export_models():
    print(f"Loading dataset from: {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV)
    print(f"Total raw observations: {len(df):,}")

    # Save compact parquet copy for fast FastAPI startup
    training_parquet_path = DATA_DIR / "training_data.parquet"
    print(f"Writing training data parquet to: {training_parquet_path}")
    df.to_parquet(training_parquet_path, index=False)

    # Filter as in notebook
    df_clean = df[df["ground_no2"] <= 100].copy().reset_index(drop=True)
    print(f"Observations with ground_no2 <= 100: {len(df_clean):,}")

    data = df_clean.drop(columns=[c for c in DROP_COLS if c in df_clean.columns])
    X = data.drop(columns=["ground_no2"])
    y = data["ground_no2"]

    feature_names = list(X.columns)
    print(f"Total features: {len(feature_names)}")

    # Split
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    valid_indices = X_valid.index

    # Pipeline definition
    numerical_cols = X_train.select_dtypes(include=["number"]).columns.to_list()
    categorical_cols = X_train.select_dtypes(include=["object"]).columns.to_list()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numerical_cols),
        ("categorical", categorical_pipeline, categorical_cols)
    ])

    # 1. Dummy Regressor Baseline
    print("Fitting DummyRegressor...")
    dr_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("DummyRegressor", DummyRegressor())
    ])
    dr_pipeline.fit(X_train, y_train)
    dr_preds = dr_pipeline.predict(X_valid)
    dr_mae = float(mean_absolute_error(y_valid, dr_preds))
    dr_mse = float(mean_squared_error(y_valid, dr_preds))
    dr_rmse = float(np.sqrt(dr_mse))
    dr_r2 = float(r2_score(y_valid, dr_preds))

    # 2. Linear Regression Baseline
    print("Fitting LinearRegression...")
    lr_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("LinearRegression", LinearRegression())
    ])
    lr_pipeline.fit(X_train, y_train)
    lr_preds = lr_pipeline.predict(X_valid)
    lr_mae = float(mean_absolute_error(y_valid, lr_preds))
    lr_mse = float(mean_squared_error(y_valid, lr_preds))
    lr_rmse = float(np.sqrt(lr_mse))
    lr_r2 = float(r2_score(y_valid, lr_preds))

    # 3. XGBoost Model (Tuned as in Cell 18)
    print("Fitting XGBRegressor...")
    xgb_model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=5,
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    )

    xgb_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("XGBRegressor", xgb_model)
    ])
    xgb_pipeline.fit(X_train, y_train)
    xgb_preds = xgb_pipeline.predict(X_valid)
    xgb_mae = float(mean_absolute_error(y_valid, xgb_preds))
    xgb_mse = float(mean_squared_error(y_valid, xgb_preds))
    xgb_rmse = float(np.sqrt(xgb_mse))
    xgb_r2 = float(r2_score(y_valid, xgb_preds))

    print(f"XGBoost Holdout Validation: MAE={xgb_mae:.3f}, RMSE={xgb_rmse:.3f}, R²={xgb_r2:.3f}")

    # 4. GroupShuffleSplit 5-fold Cross Validation (Cell 19)
    print("Running 5-fold GroupShuffleSplit...")
    gss = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=42)
    cv_folds = []
    for fold, (t_idx, v_idx) in enumerate(gss.split(X, y, groups=df_clean["station"]), 1):
        fold_model = Pipeline([
            ("preprocessor", preprocessor),
            ("XGBRegressor", XGBRegressor(
                objective="reg:squarederror", n_estimators=500, learning_rate=0.05,
                max_depth=4, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                gamma=0.1, reg_alpha=0.1, reg_lambda=5, random_state=42, n_jobs=-1, tree_method="hist"
            ))
        ])
        fold_model.fit(X.iloc[t_idx], y.iloc[t_idx])
        fold_p = fold_model.predict(X.iloc[v_idx])
        cv_folds.append({
            "fold": fold,
            "mae": float(mean_absolute_error(y.iloc[v_idx], fold_p)),
            "rmse": float(np.sqrt(mean_squared_error(y.iloc[v_idx], fold_p))),
            "r2": float(r2_score(y.iloc[v_idx], fold_p))
        })

    cv_mean_mae = float(np.mean([f["mae"] for f in cv_folds]))
    cv_mean_rmse = float(np.mean([f["rmse"] for f in cv_folds]))
    cv_mean_r2 = float(np.mean([f["r2"] for f in cv_folds]))

    # Feature Importances (Cell 20)
    xgb_fitted = xgb_pipeline.named_steps["XGBRegressor"]
    feat_names_out = xgb_pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = xgb_fitted.feature_importances_
    feat_imp = [
        {"feature": str(name).replace("numeric__", ""), "importance": float(imp)}
        for name, imp in sorted(zip(feat_names_out, importances), key=lambda x: x[1], reverse=True)
    ]

    # Export Model Artifact
    model_path = ARTIFACTS_DIR / "model.joblib"
    print(f"Exporting fitted model pipeline to: {model_path}")
    joblib.dump(xgb_pipeline, model_path)

    # Export Metadata
    metadata = {
        "model_name": "XGBoost Regressor (Fine-Tuned)",
        "target_variable": "ground_no2",
        "target_unit": "µg/m³",
        "n_features": len(feature_names),
        "features": feature_names,
        "n_training_samples": len(X_train),
        "n_validation_samples": len(X_valid),
        "numerical_features_count": len(numerical_cols),
        "categorical_features_count": len(categorical_cols),
        "hyperparameters": {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 4,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "gamma": 0.1,
            "reg_alpha": 0.1,
            "reg_lambda": 5,
            "tree_method": "hist"
        }
    }
    with open(ARTIFACTS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Export Metrics
    metrics_data = {
        "validation_methodology": "Holdout 80/20 & GroupShuffleSplit (5-fold) grouped by monitoring station",
        "primary_model": {
            "name": "XGBRegressor",
            "holdout_metrics": {
                "mae": xgb_mae,
                "mse": xgb_mse,
                "rmse": xgb_rmse,
                "r2": xgb_r2
            },
            "cross_validation": {
                "n_splits": 5,
                "folds": cv_folds,
                "mean_mae": cv_mean_mae,
                "mean_rmse": cv_mean_rmse,
                "mean_r2": cv_mean_r2
            }
        },
        "model_comparison": [
            {
                "model": "DummyRegressor (Baseline)",
                "mae": dr_mae,
                "rmse": dr_rmse,
                "r2": dr_r2
            },
            {
                "model": "LinearRegression",
                "mae": lr_mae,
                "rmse": lr_rmse,
                "r2": lr_r2
            },
            {
                "model": "XGBRegressor",
                "mae": xgb_mae,
                "rmse": xgb_rmse,
                "r2": xgb_r2
            }
        ],
        "feature_importances": feat_imp[:25]
    }
    with open(OUTPUTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics_data, f, indent=2)

    # Export Validation Predictions for Charts
    val_df = pd.DataFrame({
        "actual": y_valid.values,
        "predicted": xgb_preds,
        "residual": (y_valid.values - xgb_preds),
        "station": df_clean.loc[valid_indices, "station"].values,
        "lat": df_clean.loc[valid_indices, "lat"].values,
        "lon": df_clean.loc[valid_indices, "lon"].values
    })
    val_path = OUTPUTS_DIR / "validation_predictions.parquet"
    print(f"Exporting validation predictions to: {val_path}")
    val_df.to_parquet(val_path, index=False)

    return xgb_pipeline, df_clean


def generate_bengaluru_grid_and_predictions(xgb_pipeline, df_clean):
    """
    Generate dense spatial prediction grid covering Bengaluru metropolitan area
    and precompute ground-level NO2 predictions formatted as GeoJSON.
    """
    print("\nGenerating Bengaluru spatial prediction grid...")
    # Bounding box of Bengaluru region
    lat_min, lat_max = 12.82, 13.14
    lon_min, lon_max = 77.46, 77.76
    step = 0.012  # ~1.3 km resolution

    lats = np.arange(lat_min, lat_max + 1e-5, step)
    lons = np.arange(lon_min, lon_max + 1e-5, step)

    # Extract static features base from Bengaluru stations in training set
    blr_stations = df_clean[df_clean["station"].str.contains("bangalore|bengaluru", case=False, na=False)]
    if blr_stations.empty:
        blr_stations = df_clean

    blr_means = blr_stations.drop(columns=[c for c in DROP_COLS if c in blr_stations.columns]).drop(columns=["ground_no2"]).mean()

    grid_rows = []
    geojson_features = []

    half_step = step / 2.0

    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            cell_id = f"BLR_CELL_{i:02d}_{j:02d}"

            # Distance-weighted interpolation from known stations for spatial realism
            dists = np.sqrt((blr_stations["lat"] - lat)**2 + (blr_stations["lon"] - lon)**2)
            weights = 1.0 / (dists + 0.01)**2
            weights /= weights.sum()

            cell_features = {}
            for col in blr_means.index:
                if col in blr_stations.columns and np.issubdtype(blr_stations[col].dtype, np.number):
                    interpolated_val = float((blr_stations[col] * weights).sum())
                    cell_features[col] = interpolated_val
                else:
                    cell_features[col] = float(blr_means[col])

            row_data = {
                "cell_id": cell_id,
                "lat": float(round(lat, 5)),
                "lon": float(round(lon, 5)),
                **cell_features
            }
            grid_rows.append(row_data)

    grid_df = pd.DataFrame(grid_rows)
    # Reorder X features exactly as required by model
    model_features = list(xgb_pipeline.named_steps["preprocessor"].transformers[0][2])
    X_grid = grid_df[model_features]

    print("Running batch prediction for Bengaluru grid cells...")
    preds = xgb_pipeline.predict(X_grid)
    grid_df["predicted_no2"] = np.round(preds, 2)

    # Save grid parquet
    grid_parquet_path = DATA_DIR / "bengaluru_grid.parquet"
    print(f"Saving Bengaluru grid dataset to: {grid_parquet_path}")
    grid_df.to_parquet(grid_parquet_path, index=False)

    # Build GeoJSON Polygon Grid
    for _, row in grid_df.iterrows():
        lat = row["lat"]
        lon = row["lon"]
        pred_val = float(row["predicted_no2"])

        # Grid box polygon
        coords = [
            [round(lon - half_step, 5), round(lat - half_step, 5)],
            [round(lon + half_step, 5), round(lat - half_step, 5)],
            [round(lon + half_step, 5), round(lat + half_step, 5)],
            [round(lon - half_step, 5), round(lat + half_step, 5)],
            [round(lon - half_step, 5), round(lat - half_step, 5)]
        ]

        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [coords]
            },
            "properties": {
                "cell_id": row["cell_id"],
                "center_lat": round(lat, 5),
                "center_lon": round(lon, 5),
                "predicted_no2": pred_val,
                "unit": "µg/m³",
                "satellite_no2": float(round(row["tropospheric_NO2_column_number_density"] * 1e5, 3)),
                "pop_density_3km": float(round(row.get("population_density_3km", 0), 1)),
                "road_density_3km": float(round(row.get("road_density_3km", 0), 2)),
                "built_3km": float(round(row.get("built_3km", 0), 3))
            }
        }
        geojson_features.append(feature)

    geojson_obj = {
        "type": "FeatureCollection",
        "bbox": [lon_min - half_step, lat_min - half_step, lon_max + half_step, lat_max + half_step],
        "metadata": {
            "region": "Bengaluru Metropolitan Area",
            "grid_resolution_deg": step,
            "total_cells": len(geojson_features),
            "target": "ground_no2",
            "unit": "µg/m³",
            "model": "XGBRegressor"
        },
        "features": geojson_features
    }

    geojson_path = OUTPUTS_DIR / "bengaluru_predictions.geojson"
    print(f"Saving precomputed Bengaluru GeoJSON to: {geojson_path}")
    with open(geojson_path, "w") as f:
        json.dump(geojson_obj, f)

    print("\nAll backend artifacts and outputs prepared successfully!")


if __name__ == "__main__":
    model, df_clean = train_and_export_models()
    generate_bengaluru_grid_and_predictions(model, df_clean)
