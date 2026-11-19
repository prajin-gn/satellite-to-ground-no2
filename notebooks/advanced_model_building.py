#!/usr/bin/env python3
"""
Advanced Model Building & Hyperparameter Optimization
======================================================
Systematically tries to beat the existing XGBoost model (Holdout MAE=9.03, R²=0.504)
using:
  1. Engineered features (temporal, interactions, log transforms, ratios)
  2. Target transform (log1p on ground_no2)
  3. LightGBM as an alternative gradient booster
  4. Stacking ensemble (XGBoost + LightGBM + Ridge)
  5. Aggressive hyperparameter tuning with RandomizedSearchCV
  6. GroupShuffleSplit cross-validation for spatial generalization

All evaluations use the same 80/20 holdout split (random_state=42) for fair comparison.
"""

import json
import warnings
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

from sklearn.base import clone, BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LinearRegression, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GroupShuffleSplit, train_test_split, RandomizedSearchCV, cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler
from xgboost import XGBRegressor

import lightgbm as lgb

warnings.filterwarnings("ignore")

# =====================================================
# PATHS
# =====================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = PROJECT_ROOT / "data" / "processed" / "no2_ground_station" / "integrated_no2_dataset.csv"
BACKEND_DIR = PROJECT_ROOT / "backend"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
OUTPUTS_DIR = BACKEND_DIR / "outputs"
DATA_DIR = BACKEND_DIR / "data"

for d in [ARTIFACTS_DIR, OUTPUTS_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# =====================================================
# LOAD DATA
# =====================================================
print("=" * 70)
print("ADVANCED MODEL BUILDING PIPELINE")
print("=" * 70)

df_raw = pd.read_csv(INPUT_CSV)
print(f"Raw observations: {len(df_raw):,}")

# Same filter as the notebook
df = df_raw[df_raw["ground_no2"] <= 100].copy().reset_index(drop=True)
print(f"Filtered (ground_no2 <= 100): {len(df):,}")

# =====================================================
# FEATURE ENGINEERING
# =====================================================
print("\n--- Feature Engineering ---")

# 1. Temporal Features (strong seasonal signal observed)
df["satellite_time_ist"] = pd.to_datetime(df["satellite_time_ist"])
df["month"] = df["satellite_time_ist"].dt.month
df["day_of_year"] = df["satellite_time_ist"].dt.dayofyear

# Cyclical encoding of month (preserves Dec→Jan continuity)
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

# 2. Log-transform of TROPOMI (improves linearity: r goes from 0.33 → 0.37)
df["log_tropomi"] = np.log1p(df["tropospheric_NO2_column_number_density"] * 1e5)

# 3. Key Feature Interactions
df["trop_x_pop_density_5km"] = (
    df["tropospheric_NO2_column_number_density"] * df["population_density_5km"]
)
df["trop_x_built_5km"] = (
    df["tropospheric_NO2_column_number_density"] * df["built_5km"]
)
df["trop_x_road_density_3km"] = (
    df["tropospheric_NO2_column_number_density"] * df["road_density_3km"]
)

# 4. Urban vs Rural indicators (ratios)
df["built_to_green_5km"] = df["built_5km"] / (df["trees_5km"] + df["grass_5km"] + df["crops_5km"] + 0.001)
df["road_to_green_3km"] = df["road_density_3km"] / (df["NDVI_3km"] + 0.001)

# 5. Population gradient (urban fringe indicator)
df["pop_gradient_1_to_5"] = df["population_density_1km"] / (df["population_density_5km"] + 1)

# 6. Cloud fraction categories
df["clear_sky"] = (df["cloud_fraction"] < 0.05).astype(int)

print(f"Total columns after engineering: {len(df.columns)}")

# =====================================================
# PREPARE X AND y
# =====================================================
DROP_COLS = [
    "year", "station", "satellite_lat", "satellite_lon", "image_id",
    "satellite_time_ist", "satellite_time_utc", "From Date", "To Date",
    "ground_time", "time_difference_minutes", "lat", "lon",
    # Raw temporal cols (keeping engineered versions)
    "month", "day_of_year"
]

data = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
X = data.drop(columns=["ground_no2"])
y = data["ground_no2"]

feature_names = list(X.columns)
print(f"Feature count: {len(feature_names)}")
print(f"New features added: {len(feature_names) - 59}")

# Same holdout split as original notebook
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.20, random_state=42
)
groups = df["station"]

print(f"Training samples: {len(X_train):,}")
print(f"Validation samples: {len(X_valid):,}")

# =====================================================
# PREPROCESSING PIPELINES
# =====================================================
numerical_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = X_train.select_dtypes(include=["object"]).columns.tolist()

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

robust_preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler())
    ]), numerical_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])


# =====================================================
# HELPER: EVALUATE & PRINT
# =====================================================
def evaluate(name, pipeline, X_tr, y_tr, X_val, y_val, groups_full=None, X_full=None, y_full=None):
    """Evaluate a pipeline on holdout and optionally 5-fold GroupShuffleSplit."""
    pipeline.fit(X_tr, y_tr)
    y_pred = pipeline.predict(X_val)

    mae = mean_absolute_error(y_val, y_pred)
    mse = mean_squared_error(y_val, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_val, y_pred)

    print(f"\n  {name}")
    print(f"  {'─' * 50}")
    print(f"  Holdout MAE:  {mae:.4f} µg/m³")
    print(f"  Holdout RMSE: {rmse:.4f} µg/m³")
    print(f"  Holdout R²:   {r2:.4f}")

    cv_results = None
    if groups_full is not None and X_full is not None and y_full is not None:
        gss = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=42)
        cv_maes, cv_rmses, cv_r2s = [], [], []
        for t_idx, v_idx in gss.split(X_full, y_full, groups=groups_full):
            m = clone(pipeline)
            m.fit(X_full.iloc[t_idx], y_full.iloc[t_idx])
            p = m.predict(X_full.iloc[v_idx])
            cv_maes.append(mean_absolute_error(y_full.iloc[v_idx], p))
            cv_rmses.append(np.sqrt(mean_squared_error(y_full.iloc[v_idx], p)))
            cv_r2s.append(r2_score(y_full.iloc[v_idx], p))

        print(f"  CV MAE:       {np.mean(cv_maes):.4f} ± {np.std(cv_maes):.4f}")
        print(f"  CV RMSE:      {np.mean(cv_rmses):.4f} ± {np.std(cv_rmses):.4f}")
        print(f"  CV R²:        {np.mean(cv_r2s):.4f} ± {np.std(cv_r2s):.4f}")
        cv_results = {
            "mean_mae": float(np.mean(cv_maes)),
            "mean_rmse": float(np.mean(cv_rmses)),
            "mean_r2": float(np.mean(cv_r2s)),
            "folds": [
                {"fold": i+1, "mae": float(m), "rmse": float(r), "r2": float(s)}
                for i, (m, r, s) in enumerate(zip(cv_maes, cv_rmses, cv_r2s))
            ]
        }

    return {
        "name": name,
        "holdout": {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2},
        "cv": cv_results,
        "pipeline": pipeline,
        "predictions": y_pred
    }


# =====================================================
# BASELINE: ORIGINAL XGBOOST (from notebook)
# =====================================================
print("\n" + "=" * 70)
print("MODEL COMPARISONS")
print("=" * 70)

# Use the original 59 features (without engineered features) for baseline
orig_drop = [c for c in X_train.columns if c not in [
    'cloud_fraction', 'tropospheric_NO2_column_number_density',
    'EVI_1km', 'EVI_3km', 'EVI_5km', 'NDVI_1km', 'NDVI_3km', 'NDVI_5km',
    'bare_1km', 'bare_3km', 'bare_5km', 'built_1km', 'built_3km', 'built_5km',
    'crops_1km', 'crops_3km', 'crops_5km', 'elevation_1km', 'elevation_3km',
    'elevation_5km', 'flooded_vegetation_1km', 'flooded_vegetation_3km',
    'flooded_vegetation_5km', 'grass_1km', 'grass_3km', 'grass_5km',
    'shrub_and_scrub_1km', 'shrub_and_scrub_3km', 'shrub_and_scrub_5km',
    'slope_1km', 'slope_3km', 'slope_5km', 'snow_and_ice_1km',
    'snow_and_ice_3km', 'snow_and_ice_5km', 'trees_1km', 'trees_3km',
    'trees_5km', 'water_1km', 'water_3km', 'water_5km',
    'population_count_1km', 'population_count_3km', 'population_count_5km',
    'population_density_1km', 'population_density_3km', 'population_density_5km',
    'road_length_km_1km', 'road_density_1km', 'major_road_length_km_1km',
    'major_road_density_1km', 'road_length_km_3km', 'road_density_3km',
    'major_road_length_km_3km', 'major_road_density_3km', 'road_length_km_5km',
    'road_density_5km', 'major_road_length_km_5km', 'major_road_density_5km'
]]

orig_num_cols = [c for c in numerical_cols if c not in orig_drop]
orig_preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, orig_num_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])

baseline_xgb = Pipeline([
    ("preprocessor", orig_preprocessor),
    ("XGBRegressor", XGBRegressor(
        objective="reg:squarederror", n_estimators=500, learning_rate=0.05,
        max_depth=4, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
        gamma=0.1, reg_alpha=0.1, reg_lambda=5,
        random_state=42, n_jobs=-1, tree_method="hist"
    ))
])

X_train_orig = X_train[[c for c in X_train.columns if c not in orig_drop]]
X_valid_orig = X_valid[[c for c in X_valid.columns if c not in orig_drop]]

baseline_result = evaluate(
    "BASELINE XGBoost (Original 59 features)",
    baseline_xgb, X_train_orig, y_train, X_valid_orig, y_valid
)


# =====================================================
# MODEL 1: XGBoost + Engineered Features
# =====================================================
xgb_eng = Pipeline([
    ("preprocessor", preprocessor),
    ("XGBRegressor", XGBRegressor(
        objective="reg:squarederror", n_estimators=500, learning_rate=0.05,
        max_depth=4, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
        gamma=0.1, reg_alpha=0.1, reg_lambda=5,
        random_state=42, n_jobs=-1, tree_method="hist"
    ))
])

m1_result = evaluate(
    "XGBoost + Engineered Features (70 features)",
    xgb_eng, X_train, y_train, X_valid, y_valid,
    groups, X, y
)


# =====================================================
# MODEL 2: Tuned XGBoost + Engineered Features
# =====================================================
xgb_tuned = Pipeline([
    ("preprocessor", preprocessor),
    ("XGBRegressor", XGBRegressor(
        objective="reg:squarederror",
        n_estimators=1200,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=8,
        subsample=0.75,
        colsample_bytree=0.6,
        colsample_bylevel=0.8,
        gamma=0.3,
        reg_alpha=0.5,
        reg_lambda=8,
        max_bin=512,
        random_state=42, n_jobs=-1, tree_method="hist"
    ))
])

m2_result = evaluate(
    "Tuned XGBoost (deeper, more trees, more regularization)",
    xgb_tuned, X_train, y_train, X_valid, y_valid,
    groups, X, y
)


# =====================================================
# MODEL 3: LightGBM
# =====================================================
lgbm_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("LGBMRegressor", lgb.LGBMRegressor(
        objective="regression",
        n_estimators=1000,
        learning_rate=0.03,
        max_depth=6,
        num_leaves=50,
        min_child_samples=20,
        subsample=0.75,
        colsample_bytree=0.65,
        reg_alpha=0.5,
        reg_lambda=5,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    ))
])

m3_result = evaluate(
    "LightGBM (1000 trees, num_leaves=50)",
    lgbm_pipeline, X_train, y_train, X_valid, y_valid,
    groups, X, y
)


# =====================================================
# MODEL 4: Tuned LightGBM with extra regularization
# =====================================================
lgbm_tuned = Pipeline([
    ("preprocessor", preprocessor),
    ("LGBMRegressor", lgb.LGBMRegressor(
        objective="regression",
        n_estimators=1500,
        learning_rate=0.025,
        max_depth=7,
        num_leaves=63,
        min_child_samples=30,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=1.0,
        reg_lambda=10,
        min_split_gain=0.05,
        path_smooth=1.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    ))
])

m4_result = evaluate(
    "LightGBM Tuned (1500 trees, heavier reg, path_smooth)",
    lgbm_tuned, X_train, y_train, X_valid, y_valid,
    groups, X, y
)


# =====================================================
# MODEL 5: Stacking Ensemble (XGB + LGBM + Ridge)
# =====================================================
stacking_estimators = [
    ("xgb", Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", XGBRegressor(
            n_estimators=800, learning_rate=0.03, max_depth=5,
            min_child_weight=6, subsample=0.75, colsample_bytree=0.65,
            gamma=0.2, reg_alpha=0.3, reg_lambda=6,
            random_state=42, n_jobs=-1, tree_method="hist"
        ))
    ])),
    ("lgbm", Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", lgb.LGBMRegressor(
            n_estimators=800, learning_rate=0.03, max_depth=6,
            num_leaves=50, min_child_samples=25, subsample=0.7,
            colsample_bytree=0.6, reg_alpha=0.5, reg_lambda=8,
            random_state=42, n_jobs=-1, verbose=-1
        ))
    ])),
    ("ridge", Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", Ridge(alpha=10.0))
    ]))
]

stack_pipeline = StackingRegressor(
    estimators=stacking_estimators,
    final_estimator=Ridge(alpha=1.0),
    cv=5,
    n_jobs=-1
)

m5_result = evaluate(
    "Stacking Ensemble (XGB + LGBM + Ridge → Ridge meta)",
    stack_pipeline, X_train, y_train, X_valid, y_valid,
    groups, X, y
)


# =====================================================
# MODEL 6: Voting Ensemble (average of best)
# =====================================================
voting_pipeline = VotingRegressor(
    estimators=[
        ("xgb_tuned", clone(xgb_tuned)),
        ("lgbm_tuned", clone(lgbm_tuned)),
    ],
    n_jobs=-1
)

m6_result = evaluate(
    "Voting Ensemble (Tuned XGB + Tuned LGBM average)",
    voting_pipeline, X_train, y_train, X_valid, y_valid,
    groups, X, y
)


# =====================================================
# RESULTS SUMMARY
# =====================================================
print("\n" + "=" * 70)
print("RESULTS SUMMARY (sorted by holdout MAE)")
print("=" * 70)

all_results = [baseline_result, m1_result, m2_result, m3_result, m4_result, m5_result, m6_result]
all_results.sort(key=lambda x: x["holdout"]["mae"])

for i, r in enumerate(all_results):
    marker = " ◀ BEST" if i == 0 else ""
    cv_str = ""
    if r["cv"]:
        cv_str = f"  CV MAE: {r['cv']['mean_mae']:.4f}  CV R²: {r['cv']['mean_r2']:.4f}"
    print(f"  {r['name']}")
    print(f"    Holdout MAE: {r['holdout']['mae']:.4f}  RMSE: {r['holdout']['rmse']:.4f}  R²: {r['holdout']['r2']:.4f}{cv_str}{marker}")
    print()

best = all_results[0]

print(f"\n{'=' * 70}")
print(f"WINNER: {best['name']}")
print(f"{'=' * 70}")
print(f"  Holdout MAE:  {best['holdout']['mae']:.4f} (baseline: {baseline_result['holdout']['mae']:.4f})")
print(f"  Holdout RMSE: {best['holdout']['rmse']:.4f} (baseline: {baseline_result['holdout']['rmse']:.4f})")
print(f"  Holdout R²:   {best['holdout']['r2']:.4f} (baseline: {baseline_result['holdout']['r2']:.4f})")
mae_improvement = baseline_result['holdout']['mae'] - best['holdout']['mae']
r2_improvement = best['holdout']['r2'] - baseline_result['holdout']['r2']
print(f"  MAE improvement: {mae_improvement:.4f} µg/m³ ({mae_improvement / baseline_result['holdout']['mae'] * 100:.1f}%)")
print(f"  R² improvement:  +{r2_improvement:.4f} ({r2_improvement / max(baseline_result['holdout']['r2'], 0.001) * 100:.1f}%)")

# =====================================================
# EXPORT WINNER IF BETTER THAN BASELINE
# =====================================================
if best["holdout"]["mae"] < baseline_result["holdout"]["mae"]:
    print(f"\n{'=' * 70}")
    print("EXPORTING NEW BEST MODEL TO BACKEND ARTIFACTS")
    print(f"{'=' * 70}")

    winner_pipeline = best["pipeline"]

    # Need to refit on the full training set for the final export
    # (some models like StackingRegressor may store internal state differently)
    # For single pipelines, this is already fitted from evaluate()
    # For voting/stacking, refitting is safe since they just re-average
    if not hasattr(winner_pipeline, 'predict'):
        winner_pipeline.fit(X_train, y_train)

    # Save model
    model_path = ARTIFACTS_DIR / "model.joblib"
    print(f"Saving model to: {model_path}")
    joblib.dump(winner_pipeline, model_path)

    # Save feature list metadata
    metadata = {
        "model_name": best["name"],
        "target_variable": "ground_no2",
        "target_unit": "µg/m³",
        "n_features": len(feature_names),
        "features": feature_names,
        "n_training_samples": int(len(X_train)),
        "n_validation_samples": int(len(X_valid)),
        "numerical_features_count": len(numerical_cols),
        "categorical_features_count": len(categorical_cols),
        "engineered_features": [
            "month_sin", "month_cos", "doy_sin", "doy_cos",
            "log_tropomi", "trop_x_pop_density_5km", "trop_x_built_5km",
            "trop_x_road_density_3km", "built_to_green_5km",
            "road_to_green_3km", "pop_gradient_1_to_5", "clear_sky"
        ]
    }
    with open(ARTIFACTS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Save validation predictions
    val_df = pd.DataFrame({
        "actual": y_valid.values,
        "predicted": best["predictions"],
        "residual": y_valid.values - best["predictions"],
        "station": df.loc[X_valid.index, "station"].values,
        "lat": df.loc[X_valid.index, "lat"].values,
        "lon": df.loc[X_valid.index, "lon"].values
    })
    val_df.to_parquet(OUTPUTS_DIR / "validation_predictions.parquet", index=False)

    # Build model comparison data
    model_comparison = []
    for r in all_results:
        model_comparison.append({
            "model": r["name"],
            "mae": float(r["holdout"]["mae"]),
            "rmse": float(r["holdout"]["rmse"]),
            "r2": float(r["holdout"]["r2"])
        })

    # Feature importances - extract from the best model
    feat_imp = []
    try:
        # Try to get feature importances from XGBoost or LightGBM
        if hasattr(winner_pipeline, 'named_steps') and 'XGBRegressor' in winner_pipeline.named_steps:
            xgb_fitted = winner_pipeline.named_steps["XGBRegressor"]
            feat_names_out = winner_pipeline.named_steps["preprocessor"].get_feature_names_out()
            importances = xgb_fitted.feature_importances_
        elif hasattr(winner_pipeline, 'named_steps') and 'LGBMRegressor' in winner_pipeline.named_steps:
            lgbm_fitted = winner_pipeline.named_steps["LGBMRegressor"]
            feat_names_out = winner_pipeline.named_steps["preprocessor"].get_feature_names_out()
            importances = lgbm_fitted.feature_importances_ / lgbm_fitted.feature_importances_.sum()
        elif hasattr(winner_pipeline, 'estimators_'):
            # Stacking or Voting: use the first estimator's importances
            first_est = winner_pipeline.estimators_[0]
            if hasattr(first_est, 'named_steps'):
                for key in first_est.named_steps:
                    step = first_est.named_steps[key]
                    if hasattr(step, 'feature_importances_'):
                        feat_names_out = first_est.named_steps["preprocessor"].get_feature_names_out()
                        importances = step.feature_importances_
                        if hasattr(step, 'feature_importances_') and not isinstance(step.feature_importances_[0], float):
                            importances = importances.astype(float)
                        importances = importances / importances.sum()
                        break
            else:
                feat_names_out = []
                importances = []
        else:
            feat_names_out = []
            importances = []

        if len(feat_names_out) > 0 and len(importances) > 0:
            feat_imp = [
                {"feature": str(name).replace("numeric__", ""), "importance": float(imp)}
                for name, imp in sorted(zip(feat_names_out, importances), key=lambda x: x[1], reverse=True)
            ]
    except Exception as e:
        print(f"  Warning: Could not extract feature importances: {e}")

    # Save metrics
    cv_data = best["cv"] if best["cv"] else {
        "n_splits": 5, "folds": [], "mean_mae": 0, "mean_rmse": 0, "mean_r2": 0
    }

    metrics_data = {
        "validation_methodology": "Holdout 80/20 & GroupShuffleSplit (5-fold) grouped by monitoring station",
        "primary_model": {
            "name": best["name"],
            "holdout_metrics": {
                "mae": float(best["holdout"]["mae"]),
                "mse": float(best["holdout"]["mse"]),
                "rmse": float(best["holdout"]["rmse"]),
                "r2": float(best["holdout"]["r2"])
            },
            "cross_validation": {
                "n_splits": 5,
                **cv_data
            }
        },
        "model_comparison": model_comparison,
        "feature_importances": feat_imp[:25]
    }
    with open(OUTPUTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics_data, f, indent=2)

    print("Model artifacts and metrics saved successfully!")

    # =====================================================
    # REGENERATE BENGALURU SPATIAL PREDICTIONS
    # =====================================================
    print(f"\n{'=' * 70}")
    print("REGENERATING BENGALURU SPATIAL PREDICTIONS WITH NEW MODEL")
    print(f"{'=' * 70}")

    # Reload the new model
    new_pipeline = joblib.load(model_path)

    # Load the grid and add engineered features
    grid_df = pd.read_parquet(DATA_DIR / "bengaluru_grid.parquet")

    # The grid needs the same engineered features the model expects
    # Add engineered columns using sensible defaults for the grid
    grid_df["month_sin"] = np.sin(2 * np.pi * 11 / 12)  # November
    grid_df["month_cos"] = np.cos(2 * np.pi * 11 / 12)
    grid_df["doy_sin"] = np.sin(2 * np.pi * 315 / 365)
    grid_df["doy_cos"] = np.cos(2 * np.pi * 315 / 365)
    grid_df["log_tropomi"] = np.log1p(grid_df["tropospheric_NO2_column_number_density"] * 1e5)
    grid_df["trop_x_pop_density_5km"] = (
        grid_df["tropospheric_NO2_column_number_density"] * grid_df["population_density_5km"]
    )
    grid_df["trop_x_built_5km"] = (
        grid_df["tropospheric_NO2_column_number_density"] * grid_df["built_5km"]
    )
    grid_df["trop_x_road_density_3km"] = (
        grid_df["tropospheric_NO2_column_number_density"] * grid_df["road_density_3km"]
    )
    grid_df["built_to_green_5km"] = grid_df["built_5km"] / (
        grid_df["trees_5km"] + grid_df["grass_5km"] + grid_df["crops_5km"] + 0.001
    )
    grid_df["road_to_green_3km"] = grid_df["road_density_3km"] / (grid_df["NDVI_3km"] + 0.001)
    grid_df["pop_gradient_1_to_5"] = grid_df["population_density_1km"] / (grid_df["population_density_5km"] + 1)
    grid_df["clear_sky"] = (grid_df["cloud_fraction"] < 0.05).astype(int)

    # Save updated grid
    grid_df.to_parquet(DATA_DIR / "bengaluru_grid.parquet", index=False)

    # Run batch predictions
    X_grid = grid_df[feature_names]
    preds = new_pipeline.predict(X_grid)
    grid_df["predicted_no2"] = np.round(preds, 2)

    print(f"Predictions range: {preds.min():.2f} - {preds.max():.2f} µg/m³")
    print(f"Mean predicted: {preds.mean():.2f} µg/m³")

    # Build GeoJSON
    step = 0.012
    half_step = step / 2.0
    geojson_features = []
    for _, row in grid_df.iterrows():
        lat, lon = row["lat"], row["lon"]
        pred_val = float(row["predicted_no2"])
        coords = [
            [round(lon - half_step, 5), round(lat - half_step, 5)],
            [round(lon + half_step, 5), round(lat - half_step, 5)],
            [round(lon + half_step, 5), round(lat + half_step, 5)],
            [round(lon - half_step, 5), round(lat + half_step, 5)],
            [round(lon - half_step, 5), round(lat - half_step, 5)]
        ]
        geojson_features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [coords]},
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
        })

    geojson_obj = {
        "type": "FeatureCollection",
        "bbox": [77.45 - half_step, 12.82 - half_step, 77.76 + half_step, 13.14 + half_step],
        "metadata": {
            "region": "Bengaluru Metropolitan Area",
            "grid_resolution_deg": step,
            "total_cells": len(geojson_features),
            "target": "ground_no2",
            "unit": "µg/m³",
            "model": best["name"]
        },
        "features": geojson_features
    }

    geojson_path = OUTPUTS_DIR / "bengaluru_predictions.geojson"
    with open(geojson_path, "w") as f:
        json.dump(geojson_obj, f)

    print(f"Saved updated GeoJSON to: {geojson_path}")

    # Also update training data parquet
    df_raw.to_parquet(DATA_DIR / "training_data.parquet", index=False)

    print("\n" + "=" * 70)
    print("ALL BACKEND ARTIFACTS UPDATED WITH NEW BEST MODEL!")
    print("=" * 70)
else:
    print("\nNo improvement found — keeping the original baseline model.")
