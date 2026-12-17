#!/usr/bin/env python3
"""
Unified NO2 Model Training & Bengaluru Spatial Prediction Pipeline
===================================================================
Combines:
  1. Baseline benchmarks (DummyRegressor, LinearRegression, 59-feature XGBoost)
  2. Feature engineering (+12 temporal, log, interaction, and ratio features)
  3. Advanced model comparison (XGBoost, Tuned XGBoost, LightGBM, Tuned LightGBM,
     Stacking Ensemble, Voting Ensemble) with 5-fold random KFold cross-validation
  4. Artifact export (model.joblib, model_metadata.json, metrics.json,
     validation_predictions.parquet, training_data.parquet)
  5. Bengaluru spatial grid & GeoJSON generation using the latest real extracted
     bengaluru_grid_YYYY-MM-DD.csv (with automatic fallback to a station-interpolated
     synthetic grid if no grid CSV is found)

Usage:
    python backend/scripts/run_pipeline.py
    python backend/scripts/run_pipeline.py --file path/to/bengaluru_grid_2026-01-01.csv
    python backend/scripts/run_pipeline.py --date 2026-01-01
    python backend/scripts/run_pipeline.py --grid-only
"""

import argparse
import json
import logging
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_pipeline")

# =====================================================
# PATHS
# =====================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "no2_ground_station"
INPUT_CSV = DATA_PROCESSED_DIR / "integrated_no2_dataset.csv"
BACKEND_DIR = PROJECT_ROOT / "backend"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
OUTPUTS_DIR = BACKEND_DIR / "outputs"
DATA_DIR = BACKEND_DIR / "data"

for d in [ARTIFACTS_DIR, OUTPUTS_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

ORIG_FEATURES = [
    "cloud_fraction", "tropospheric_NO2_column_number_density",
    "EVI_1km", "EVI_3km", "EVI_5km", "NDVI_1km", "NDVI_3km", "NDVI_5km",
    "bare_1km", "bare_3km", "bare_5km", "built_1km", "built_3km", "built_5km",
    "crops_1km", "crops_3km", "crops_5km", "elevation_1km", "elevation_3km",
    "elevation_5km", "flooded_vegetation_1km", "flooded_vegetation_3km",
    "flooded_vegetation_5km", "grass_1km", "grass_3km", "grass_5km",
    "shrub_and_scrub_1km", "shrub_and_scrub_3km", "shrub_and_scrub_5km",
    "slope_1km", "slope_3km", "slope_5km", "snow_and_ice_1km",
    "snow_and_ice_3km", "snow_and_ice_5km", "trees_1km", "trees_3km",
    "trees_5km", "water_1km", "water_3km", "water_5km",
    "population_count_1km", "population_count_3km", "population_count_5km",
    "population_density_1km", "population_density_3km", "population_density_5km",
    "road_length_km_1km", "road_density_1km", "major_road_length_km_1km",
    "major_road_density_1km", "road_length_km_3km", "road_density_3km",
    "major_road_length_km_3km", "major_road_density_3km", "road_length_km_5km",
    "road_density_5km", "major_road_length_km_5km", "major_road_density_5km",
]

ENGINEERED_FEATURES = [
    "month_sin", "month_cos", "doy_sin", "doy_cos",
    "log_tropomi", "trop_x_pop_density_5km", "trop_x_built_5km",
    "trop_x_road_density_3km", "built_to_green_5km",
    "road_to_green_3km", "pop_gradient_1_to_5", "clear_sky",
]

DROP_COLS = [
    "year", "station", "satellite_lat", "satellite_lon", "image_id",
    "satellite_time_ist", "satellite_time_utc", "From Date", "To Date",
    "ground_time", "time_difference_minutes", "lat", "lon",
    "month", "day_of_year",
]


def add_engineered_features(df: pd.DataFrame, fallback_date_str: str | None = None) -> pd.DataFrame:
    """Compute the 12 temporal, log, interaction, and ratio features expected by the model."""
    df = df.copy()

    if "satellite_time_ist" in df.columns and df["satellite_time_ist"].notna().any():
        sat_times = pd.to_datetime(df["satellite_time_ist"], errors="coerce")
        valid_mask = sat_times.notna()
        month = sat_times.dt.month
        doy = sat_times.dt.dayofyear
    else:
        valid_mask = pd.Series([False] * len(df), index=df.index)
        month = pd.Series([np.nan] * len(df), index=df.index)
        doy = pd.Series([np.nan] * len(df), index=df.index)

    target_dt = pd.to_datetime(fallback_date_str) if fallback_date_str else pd.Timestamp("2025-11-11")
    final_month = np.where(valid_mask, month, target_dt.month)
    final_doy = np.where(valid_mask, doy, target_dt.dayofyear)

    df["month_sin"] = np.sin(2 * np.pi * final_month / 12)
    df["month_cos"] = np.cos(2 * np.pi * final_month / 12)
    df["doy_sin"] = np.sin(2 * np.pi * final_doy / 365)
    df["doy_cos"] = np.cos(2 * np.pi * final_doy / 365)

    trop_no2 = df["tropospheric_NO2_column_number_density"]
    df["log_tropomi"] = np.log1p(trop_no2 * 1e5)
    df["trop_x_pop_density_5km"] = trop_no2 * df["population_density_5km"]
    df["trop_x_built_5km"] = trop_no2 * df["built_5km"]
    df["trop_x_road_density_3km"] = trop_no2 * df["road_density_3km"]

    df["built_to_green_5km"] = df["built_5km"] / (
        df["trees_5km"] + df["grass_5km"] + df["crops_5km"] + 0.001
    )
    df["road_to_green_3km"] = df["road_density_3km"] / (df["NDVI_3km"] + 0.001)
    df["pop_gradient_1_to_5"] = df["population_density_1km"] / (df["population_density_5km"] + 1)
    df["clear_sky"] = (df["cloud_fraction"] < 0.05).astype(int)

    return df


def make_preprocessor(X_sample: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Build a ColumnTransformer for numeric and categorical columns."""
    numerical_cols = X_sample.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X_sample.select_dtypes(include=["object", "category"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numerical_cols),
        ("categorical", categorical_pipeline, categorical_cols),
    ])
    return preprocessor, numerical_cols, categorical_cols


def evaluate_model(
    name: str,
    pipeline,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_full: pd.DataFrame | None = None,
    y_full: pd.Series | None = None,
    n_splits: int = 5,
) -> dict:
    """Fit a model on holdout split and optionally run 5-fold random KFold cross-validation."""
    pipeline.fit(X_tr, y_tr)
    y_pred = pipeline.predict(X_val)

    mae = float(mean_absolute_error(y_val, y_pred))
    mse = float(mean_squared_error(y_val, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_val, y_pred))

    print(f"\n  {name}")
    print(f"  {'─' * 54}")
    print(f"  Holdout MAE:  {mae:.4f} µg/m³")
    print(f"  Holdout RMSE: {rmse:.4f} µg/m³")
    print(f"  Holdout R²:   {r2:.4f}")

    cv_results = None
    if X_full is not None and y_full is not None:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_maes, cv_rmses, cv_r2s = [], [], []
        for t_idx, v_idx in kf.split(X_full, y_full):
            m = clone(pipeline)
            m.fit(X_full.iloc[t_idx], y_full.iloc[t_idx])
            p = m.predict(X_full.iloc[v_idx])
            cv_maes.append(float(mean_absolute_error(y_full.iloc[v_idx], p)))
            cv_rmses.append(float(np.sqrt(mean_squared_error(y_full.iloc[v_idx], p))))
            cv_r2s.append(float(r2_score(y_full.iloc[v_idx], p)))

        print(f"  CV MAE:       {np.mean(cv_maes):.4f} ± {np.std(cv_maes):.4f}")
        print(f"  CV RMSE:      {np.mean(cv_rmses):.4f} ± {np.std(cv_rmses):.4f}")
        print(f"  CV R²:        {np.mean(cv_r2s):.4f} ± {np.std(cv_r2s):.4f}")
        cv_results = {
            "n_splits": n_splits,
            "mean_mae": float(np.mean(cv_maes)),
            "std_mae": float(np.std(cv_maes)),
            "mean_rmse": float(np.mean(cv_rmses)),
            "std_rmse": float(np.std(cv_rmses)),
            "mean_r2": float(np.mean(cv_r2s)),
            "std_r2": float(np.std(cv_r2s)),
            "folds": [
                {"fold": i + 1, "mae": m, "rmse": r, "r2": s}
                for i, (m, r, s) in enumerate(zip(cv_maes, cv_rmses, cv_r2s))
            ],
        }

    return {
        "name": name,
        "holdout": {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2},
        "cv": cv_results,
        "pipeline": pipeline,
        "predictions": y_pred,
    }


def extract_feature_importances(pipeline) -> list[dict]:
    """Extract normalized feature importances from tree or ensemble pipelines."""
    try:
        feat_names_out = []
        importances = []

        if hasattr(pipeline, "named_steps"):
            if "XGBRegressor" in pipeline.named_steps:
                feat_names_out = pipeline.named_steps["preprocessor"].get_feature_names_out()
                importances = pipeline.named_steps["XGBRegressor"].feature_importances_
            elif "LGBMRegressor" in pipeline.named_steps:
                feat_names_out = pipeline.named_steps["preprocessor"].get_feature_names_out()
                raw_imp = pipeline.named_steps["LGBMRegressor"].feature_importances_.astype(float)
                importances = raw_imp / raw_imp.sum() if raw_imp.sum() > 0 else raw_imp
        elif hasattr(pipeline, "estimators_"):
            for est in pipeline.estimators_:
                if hasattr(est, "named_steps"):
                    for step in est.named_steps.values():
                        if hasattr(step, "feature_importances_"):
                            feat_names_out = est.named_steps["preprocessor"].get_feature_names_out()
                            raw_imp = step.feature_importances_.astype(float)
                            importances = raw_imp / raw_imp.sum() if raw_imp.sum() > 0 else raw_imp
                            break
                if len(importances) > 0:
                    break

        if len(feat_names_out) > 0 and len(importances) > 0:
            return [
                {
                    "feature": str(name).replace("numeric__", "").replace("categorical__", ""),
                    "importance": float(imp),
                }
                for name, imp in sorted(zip(feat_names_out, importances), key=lambda x: x[1], reverse=True)
            ]
    except Exception as exc:
        logger.warning(f"Could not extract feature importances: {exc}")
    return []


def train_and_export() -> tuple[object, list[str], str, pd.DataFrame]:
    """Run the full training, comparison, 5-fold random CV, and artifact export pipeline."""
    print("=" * 70)
    print("UNIFIED NO2 MODEL TRAINING & EVALUATION PIPELINE")
    print("=" * 70)

    df_raw = pd.read_csv(INPUT_CSV)
    logger.info(f"Raw observations loaded: {len(df_raw):,}")

    training_parquet_path = DATA_DIR / "training_data.parquet"
    df_raw.to_parquet(training_parquet_path, index=False)
    logger.info(f"Saved training data parquet -> {training_parquet_path}")

    df = df_raw[df_raw["ground_no2"] <= 100].copy().reset_index(drop=True)
    logger.info(f"Filtered (ground_no2 <= 100): {len(df):,}")

    df = add_engineered_features(df)
    data = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    X = data.drop(columns=["ground_no2"])
    y = data["ground_no2"]

    feature_names = list(X.columns)
    logger.info(f"Total features: {len(feature_names)} ({len(ORIG_FEATURES)} base + {len(ENGINEERED_FEATURES)} engineered)")

    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.20, random_state=42)
    logger.info(f"Train samples: {len(X_train):,} | Validation samples: {len(X_valid):,}")

    preprocessor, numerical_cols, categorical_cols = make_preprocessor(X_train)

    # Original 59-feature subset for baseline models
    orig_cols = [c for c in ORIG_FEATURES if c in X_train.columns]
    X_orig = X[orig_cols]
    X_train_orig = X_train[orig_cols]
    X_valid_orig = X_valid[orig_cols]
    orig_preprocessor, _, _ = make_preprocessor(X_train_orig)

    print("\n" + "=" * 70)
    print("MODEL COMPARISONS (80/20 Holdout + 5-Fold Random KFold CV)")
    print("=" * 70)

    # Baseline models (59 original features)
    dummy_res = evaluate_model(
        "DummyRegressor (Baseline)",
        Pipeline([("preprocessor", clone(orig_preprocessor)), ("DummyRegressor", DummyRegressor())]),
        X_train_orig, y_train, X_valid_orig, y_valid,
    )
    lr_res = evaluate_model(
        "LinearRegression",
        Pipeline([("preprocessor", clone(orig_preprocessor)), ("LinearRegression", LinearRegression())]),
        X_train_orig, y_train, X_valid_orig, y_valid,
    )
    baseline_xgb_res = evaluate_model(
        "BASELINE XGBoost (Original 59 features)",
        Pipeline([
            ("preprocessor", clone(orig_preprocessor)),
            ("XGBRegressor", XGBRegressor(
                objective="reg:squarederror", n_estimators=500, learning_rate=0.05,
                max_depth=4, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                gamma=0.1, reg_alpha=0.1, reg_lambda=5,
                random_state=42, n_jobs=-1, tree_method="hist",
            )),
        ]),
        X_train_orig, y_train, X_valid_orig, y_valid, X_orig, y,
    )

    # Engineered-feature models (71 features)
    xgb_eng_res = evaluate_model(
        "XGBoost + Engineered Features (71 features)",
        Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("XGBRegressor", XGBRegressor(
                objective="reg:squarederror", n_estimators=500, learning_rate=0.05,
                max_depth=4, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                gamma=0.1, reg_alpha=0.1, reg_lambda=5,
                random_state=42, n_jobs=-1, tree_method="hist",
            )),
        ]),
        X_train, y_train, X_valid, y_valid, X, y,
    )

    xgb_tuned_pipe = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("XGBRegressor", XGBRegressor(
            objective="reg:squarederror", n_estimators=1200, learning_rate=0.03,
            max_depth=6, min_child_weight=8, subsample=0.75, colsample_bytree=0.6,
            colsample_bylevel=0.8, gamma=0.3, reg_alpha=0.5, reg_lambda=8,
            max_bin=512, random_state=42, n_jobs=-1, tree_method="hist",
        )),
    ])
    xgb_tuned_res = evaluate_model(
        "Tuned XGBoost (deeper, more trees, more regularization)",
        xgb_tuned_pipe, X_train, y_train, X_valid, y_valid, X, y,
    )

    lgbm_res = evaluate_model(
        "LightGBM (1000 trees, num_leaves=50)",
        Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("LGBMRegressor", lgb.LGBMRegressor(
                objective="regression", n_estimators=1000, learning_rate=0.03,
                max_depth=6, num_leaves=50, min_child_samples=20,
                subsample=0.75, colsample_bytree=0.65, reg_alpha=0.5, reg_lambda=5,
                random_state=42, n_jobs=-1, verbose=-1,
            )),
        ]),
        X_train, y_train, X_valid, y_valid, X, y,
    )

    lgbm_tuned_pipe = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("LGBMRegressor", lgb.LGBMRegressor(
            objective="regression", n_estimators=1500, learning_rate=0.025,
            max_depth=7, num_leaves=63, min_child_samples=30,
            subsample=0.7, subsample_freq=1, colsample_bytree=0.6,
            reg_alpha=1.0, reg_lambda=10, min_split_gain=0.05, path_smooth=1.0,
            random_state=42, n_jobs=-1, verbose=-1,
        )),
    ])
    lgbm_tuned_res = evaluate_model(
        "LightGBM Tuned (1500 trees, heavier reg, path_smooth)",
        lgbm_tuned_pipe, X_train, y_train, X_valid, y_valid, X, y,
    )

    stack_pipe = StackingRegressor(
        estimators=[
            ("xgb", Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("model", XGBRegressor(
                    n_estimators=800, learning_rate=0.03, max_depth=5,
                    min_child_weight=6, subsample=0.75, colsample_bytree=0.65,
                    gamma=0.2, reg_alpha=0.3, reg_lambda=6,
                    random_state=42, n_jobs=-1, tree_method="hist",
                )),
            ])),
            ("lgbm", Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("model", lgb.LGBMRegressor(
                    n_estimators=800, learning_rate=0.03, max_depth=6,
                    num_leaves=50, min_child_samples=25, subsample=0.7,
                    colsample_bytree=0.6, reg_alpha=0.5, reg_lambda=8,
                    random_state=42, n_jobs=-1, verbose=-1,
                )),
            ])),
            ("ridge", Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("model", Ridge(alpha=10.0)),
            ])),
        ],
        final_estimator=Ridge(alpha=1.0),
        cv=5,
        n_jobs=-1,
    )
    stack_res = evaluate_model(
        "Stacking Ensemble (XGB + LGBM + Ridge → Ridge meta)",
        stack_pipe, X_train, y_train, X_valid, y_valid, X, y,
    )

    voting_pipe = VotingRegressor(
        estimators=[
            ("xgb_tuned", clone(xgb_tuned_pipe)),
            ("lgbm_tuned", clone(lgbm_tuned_pipe)),
        ],
        n_jobs=-1,
    )
    voting_res = evaluate_model(
        "Voting Ensemble (Tuned XGB + Tuned LGBM average)",
        voting_pipe, X_train, y_train, X_valid, y_valid, X, y,
    )

    all_results = [
        dummy_res, lr_res, baseline_xgb_res,
        xgb_eng_res, xgb_tuned_res, lgbm_res, lgbm_tuned_res,
        stack_res, voting_res,
    ]
    all_results.sort(key=lambda r: r["holdout"]["mae"])

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY (sorted by holdout MAE)")
    print("=" * 70)
    for i, r in enumerate(all_results):
        marker = " ◀ BEST" if i == 0 else ""
        cv_str = ""
        if r["cv"]:
            cv_str = f"  CV MAE: {r['cv']['mean_mae']:.4f}  CV R²: {r['cv']['mean_r2']:.4f}"
        print(f"  {r['name']}")
        print(f"    Holdout MAE: {r['holdout']['mae']:.4f}  RMSE: {r['holdout']['rmse']:.4f}  R²: {r['holdout']['r2']:.4f}{cv_str}{marker}\n")

    best = all_results[0]
    winner_pipeline = best["pipeline"]
    winner_features = orig_cols if best is baseline_xgb_res else feature_names

    # Export artifacts
    model_path = ARTIFACTS_DIR / "model.joblib"
    joblib.dump(winner_pipeline, model_path)
    logger.info(f"Saved best model ({best['name']}) -> {model_path}")

    metadata = {
        "model_name": best["name"],
        "target_variable": "ground_no2",
        "target_unit": "µg/m³",
        "n_features": len(winner_features),
        "features": winner_features,
        "n_training_samples": int(len(X_train)),
        "n_validation_samples": int(len(X_valid)),
        "numerical_features_count": len(numerical_cols) if best is not baseline_xgb_res else len(orig_cols),
        "categorical_features_count": len(categorical_cols),
        "engineered_features": ENGINEERED_FEATURES if best is not baseline_xgb_res else [],
    }
    with open(ARTIFACTS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    val_df = pd.DataFrame({
        "actual": y_valid.values,
        "predicted": best["predictions"],
        "residual": y_valid.values - best["predictions"],
        "station": df.loc[X_valid.index, "station"].values,
        "lat": df.loc[X_valid.index, "lat"].values,
        "lon": df.loc[X_valid.index, "lon"].values,
    })
    val_df.to_parquet(OUTPUTS_DIR / "validation_predictions.parquet", index=False)

    model_comparison = [
        {
            "model": r["name"],
            "mae": r["holdout"]["mae"],
            "rmse": r["holdout"]["rmse"],
            "r2": r["holdout"]["r2"],
        }
        for r in all_results
    ]
    feat_imp = extract_feature_importances(winner_pipeline)
    cv_data = best["cv"] or {"n_splits": 5, "folds": [], "mean_mae": 0.0, "mean_rmse": 0.0, "mean_r2": 0.0}

    metrics_data = {
        "validation_methodology": "Holdout 80/20 & KFold (5-fold random split, shuffle=True)",
        "primary_model": {
            "name": best["name"],
            "holdout_metrics": best["holdout"],
            "cross_validation": cv_data,
        },
        "model_comparison": model_comparison,
        "feature_importances": feat_imp[:25],
    }
    with open(OUTPUTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics_data, f, indent=2)
    logger.info(f"Saved metrics -> {OUTPUTS_DIR / 'metrics.json'}")

    return winner_pipeline, winner_features, best["name"], df


def find_latest_grid_file(search_dir: Path) -> tuple[Path, str]:
    """Find the latest bengaluru_grid_YYYY-MM-DD.csv in search_dir."""
    pattern = re.compile(r"bengaluru_grid_(\d{4}-\d{2}-\d{2})\.csv$")
    candidates = []
    for f in search_dir.glob("bengaluru_grid_*.csv"):
        m = pattern.search(f.name)
        if m:
            date_str = m.group(1)
            try:
                dt = datetime.strptime(date_str, "%Y-%m-%d")
                candidates.append((dt, date_str, f))
            except ValueError:
                continue

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        _, latest_date_str, latest_path = candidates[0]
        return latest_path, latest_date_str

    all_grid_files = list(search_dir.glob("*bengaluru*grid*.csv"))
    if not all_grid_files:
        raise FileNotFoundError(f"No Bengaluru grid CSV files found in {search_dir}")
    latest_file = max(all_grid_files, key=lambda p: p.stat().st_mtime)
    return latest_file, datetime.fromtimestamp(latest_file.stat().st_mtime).strftime("%Y-%m-%d")


def build_synthetic_grid(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Fallback: generate a station-interpolated Bengaluru grid when no real CSV exists."""
    logger.warning("No real Bengaluru grid CSV found; falling back to synthetic station-interpolated grid.")
    lat_min, lat_max = 12.82, 13.14
    lon_min, lon_max = 77.46, 77.76
    step = 0.012
    lats = np.arange(lat_min, lat_max + 1e-5, step)
    lons = np.arange(lon_min, lon_max + 1e-5, step)

    blr_stations = df_clean[df_clean["station"].str.contains("bangalore|bengaluru", case=False, na=False)]
    if blr_stations.empty:
        blr_stations = df_clean

    numeric_cols = [c for c in ORIG_FEATURES if c in blr_stations.columns]
    blr_means = blr_stations[numeric_cols].mean()

    grid_rows = []
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            dists = np.sqrt((blr_stations["lat"] - lat) ** 2 + (blr_stations["lon"] - lon) ** 2)
            weights = 1.0 / (dists + 0.01) ** 2
            weights /= weights.sum()

            cell_features = {}
            for col in numeric_cols:
                if np.issubdtype(blr_stations[col].dtype, np.number):
                    cell_features[col] = float((blr_stations[col] * weights).sum())
                else:
                    cell_features[col] = float(blr_means[col])

            grid_rows.append({
                "cell_id": f"BLR_CELL_{i:02d}_{j:02d}",
                "lat": float(round(lat, 5)),
                "lon": float(round(lon, 5)),
                **cell_features,
            })
    return pd.DataFrame(grid_rows)


def generate_geojson(df: pd.DataFrame, target_date_str: str, model_name: str) -> dict:
    """Build a Leaflet-compatible GeoJSON FeatureCollection with polygon grid cells."""
    lats = sorted(df["lat"].unique())
    step = round(lats[1] - lats[0], 4) if len(lats) > 1 else 0.012
    half_step = step / 2.0

    min_lat, max_lat = float(df["lat"].min()), float(df["lat"].max())
    min_lon, max_lon = float(df["lon"].min()), float(df["lon"].max())

    features = []
    for _, row in df.iterrows():
        lat = float(row["lat"])
        lon = float(row["lon"])
        pred_val = float(row["predicted_no2"])
        coords = [
            [round(lon - half_step, 5), round(lat - half_step, 5)],
            [round(lon + half_step, 5), round(lat - half_step, 5)],
            [round(lon + half_step, 5), round(lat + half_step, 5)],
            [round(lon - half_step, 5), round(lat + half_step, 5)],
            [round(lon - half_step, 5), round(lat - half_step, 5)],
        ]
        cell_id = str(row.get("cell_id") or row.get("station") or f"CELL_{lat:.3f}_{lon:.3f}")
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [coords]},
            "properties": {
                "cell_id": cell_id,
                "center_lat": round(lat, 5),
                "center_lon": round(lon, 5),
                "predicted_no2": pred_val,
                "unit": "µg/m³",
                "satellite_no2": float(round(row["tropospheric_NO2_column_number_density"] * 1e5, 3)),
                "pop_density_3km": float(round(row.get("population_density_3km", 0.0), 1)),
                "road_density_3km": float(round(row.get("road_density_3km", 0.0), 2)),
                "built_3km": float(round(row.get("built_3km", 0.0), 3)),
            },
        })

    return {
        "type": "FeatureCollection",
        "bbox": [
            round(min_lon - half_step, 4),
            round(min_lat - half_step, 4),
            round(max_lon + half_step, 4),
            round(max_lat + half_step, 4),
        ],
        "metadata": {
            "region": "Bengaluru Metropolitan Area",
            "date": target_date_str,
            "grid_resolution_deg": step,
            "total_cells": len(features),
            "target": "ground_no2",
            "unit": "µg/m³",
            "model": model_name,
        },
        "features": features,
    }


def update_bengaluru_grid(
    model,
    expected_features: list[str],
    model_name: str,
    df_clean: pd.DataFrame | None = None,
    grid_file: str | None = None,
    date_str: str | None = None,
):
    """Update bengaluru_grid.parquet and bengaluru_predictions.geojson using real CSV or synthetic fallback."""
    print("\n" + "=" * 70)
    print("UPDATING BENGALURU SPATIAL PREDICTIONS")
    print("=" * 70)

    source_name = "synthetic_interpolated_grid"
    try:
        if grid_file is not None:
            grid_path = Path(grid_file)
            if not grid_path.exists():
                raise FileNotFoundError(f"Specified grid file does not exist: {grid_path}")
            if not date_str:
                m = re.search(r"(\d{4}-\d{2}-\d{2})", grid_path.name)
                date_str = m.group(1) if m else datetime.now().strftime("%Y-%m-%d")
        elif date_str is not None:
            grid_path = DATA_PROCESSED_DIR / f"bengaluru_grid_{date_str}.csv"
            if not grid_path.exists():
                raise FileNotFoundError(f"No grid file found for date {date_str} at {grid_path}")
        else:
            grid_path, date_str = find_latest_grid_file(DATA_PROCESSED_DIR)

        source_name = grid_path.name
        logger.info(f"Target grid file: {source_name} (Observation Date: {date_str})")
        grid_df = pd.read_csv(grid_path)
        if "cell_id" not in grid_df.columns:
            grid_df["cell_id"] = (
                grid_df["station"] if "station" in grid_df.columns
                else [f"BLR_CELL_{i:04d}" for i in range(len(grid_df))]
            )
    except FileNotFoundError as exc:
        if grid_file is not None or date_str is not None:
            raise
        if df_clean is None:
            training_pq = DATA_DIR / "training_data.parquet"
            if not training_pq.exists():
                raise exc
            df_clean = pd.read_parquet(training_pq)
            df_clean = df_clean[df_clean["ground_no2"] <= 100].copy()
        date_str = date_str or datetime.now().strftime("%Y-%m-%d")
        grid_df = build_synthetic_grid(df_clean)

    grid_df = add_engineered_features(grid_df, fallback_date_str=date_str)

    missing_features = [f for f in expected_features if f not in grid_df.columns]
    if missing_features:
        raise ValueError(f"Missing required model features: {missing_features[:5]} (total missing: {len(missing_features)})")

    preds = model.predict(grid_df[expected_features])
    grid_df["predicted_no2"] = np.round(preds, 2)

    out_parquet = DATA_DIR / "bengaluru_grid.parquet"
    grid_df.to_parquet(out_parquet, index=False)

    out_geojson = OUTPUTS_DIR / "bengaluru_predictions.geojson"
    geojson_data = generate_geojson(grid_df, date_str, model_name)
    with open(out_geojson, "w") as f:
        json.dump(geojson_data, f)

    print("\n" + "=" * 65)
    print("PIPELINE COMPLETE!")
    print(f"  • Active model:     {model_name}")
    print(f"  • Grid source:      {source_name}")
    print(f"  • Observation date: {date_str}")
    print(f"  • Total grid cells: {len(grid_df)}")
    print(f"  • NO₂ predictions:  {preds.min():.2f} to {preds.max():.2f} µg/m³")
    print(f"  • Parquet output:   {out_parquet}")
    print(f"  • GeoJSON output:   {out_geojson}")
    print("=" * 65 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Unified training, evaluation, and Bengaluru spatial prediction pipeline."
    )
    parser.add_argument("--file", type=str, default=None, help="Explicit path to Bengaluru grid CSV file.")
    parser.add_argument("--date", type=str, default=None, help="Date string (YYYY-MM-DD) for grid selection / fallback.")
    parser.add_argument("--grid-only", action="store_true", help="Skip training and only update Bengaluru grid using existing model.joblib.")
    args = parser.parse_args()

    if args.grid_only:
        model_path = ARTIFACTS_DIR / "model.joblib"
        meta_path = ARTIFACTS_DIR / "model_metadata.json"
        if not model_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"Model artifacts not found in {ARTIFACTS_DIR}. Run without --grid-only first.")
        model = joblib.load(model_path)
        with open(meta_path) as f:
            meta = json.load(f)
        update_bengaluru_grid(
            model=model,
            expected_features=meta["features"],
            model_name=meta.get("model_name", "Trained Model"),
            grid_file=args.file,
            date_str=args.date,
        )
    else:
        model, features, model_name, df_clean = train_and_export()
        update_bengaluru_grid(
            model=model,
            expected_features=features,
            model_name=model_name,
            df_clean=df_clean,
            grid_file=args.file,
            date_str=args.date,
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)
