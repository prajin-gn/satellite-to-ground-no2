#!/usr/bin/env python3
"""
Update Bengaluru Prediction Grid & GeoJSON
===========================================
Inspects `/data/processed/no2_ground_station/` for the latest available Bengaluru
grid dataset (e.g. `bengaluru_grid_YYYY-MM-DD.csv`), applies required feature
engineering, performs batch inference using the active trained regression pipeline,
and saves:
  1. `backend/data/bengaluru_grid.parquet` (used for location-based prediction lookup)
  2. `backend/outputs/bengaluru_predictions.geojson` (used for the Spatial Map view)

Supports passing a specific date or file, or automatically detecting the newest file.

Usage:
    python backend/scripts/update_bengaluru_grid.py
    python backend/scripts/update_bengaluru_grid.py --file path/to/bengaluru_grid_2026-01-01.csv
    python backend/scripts/update_bengaluru_grid.py --date 2026-01-01
"""

import argparse
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("update_bengaluru_grid")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "no2_ground_station"
BACKEND_DIR = PROJECT_ROOT / "backend"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
OUTPUTS_DIR = BACKEND_DIR / "outputs"
DATA_DIR = BACKEND_DIR / "data"


def find_latest_grid_file(search_dir: Path) -> tuple[Path, str]:
    """
    Finds the latest bengaluru_grid_YYYY-MM-DD.csv file in the target directory.
    Sorts primarily by parsed date, falling back to file modification time.
    """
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

    if not candidates:
        # Fallback to any bengaluru_grid*.csv by mtime
        all_grid_files = list(search_dir.glob("*bengaluru*grid*.csv"))
        if not all_grid_files:
            raise FileNotFoundError(f"No Bengaluru grid CSV files found in {search_dir}")
        latest_file = max(all_grid_files, key=lambda p: p.stat().st_mtime)
        return latest_file, datetime.fromtimestamp(latest_file.stat().st_mtime).strftime("%Y-%m-%d")

    # Sort by date descending
    candidates.sort(key=lambda x: x[0], reverse=True)
    latest_dt, latest_date_str, latest_path = candidates[0]
    return latest_path, latest_date_str


def add_engineered_features(df: pd.DataFrame, target_date_str: str) -> pd.DataFrame:
    """Computes all required temporal and interaction features expected by the model."""
    df = df.copy()

    # Parse date from satellite_time_ist if present, else use target_date_str
    if "satellite_time_ist" in df.columns and df["satellite_time_ist"].notna().any():
        sat_times = pd.to_datetime(df["satellite_time_ist"], errors="coerce")
        valid_mask = sat_times.notna()
        month = sat_times.dt.month
        doy = sat_times.dt.dayofyear
    else:
        valid_mask = pd.Series([False] * len(df))

    # Fallback to target date for any missing/unparsed dates
    target_dt = pd.to_datetime(target_date_str)
    fallback_month = target_dt.month
    fallback_doy = target_dt.dayofyear

    final_month = np.where(valid_mask, month, fallback_month)
    final_doy = np.where(valid_mask, doy, fallback_doy)

    # Cyclical temporal encodings
    df["month_sin"] = np.sin(2 * np.pi * final_month / 12)
    df["month_cos"] = np.cos(2 * np.pi * final_month / 12)
    df["doy_sin"] = np.sin(2 * np.pi * final_doy / 365)
    df["doy_cos"] = np.cos(2 * np.pi * final_doy / 365)

    # Satellite NO2 transforms & interactions
    trop_no2 = df["tropospheric_NO2_column_number_density"]
    df["log_tropomi"] = np.log1p(trop_no2 * 1e5)
    df["trop_x_pop_density_5km"] = trop_no2 * df["population_density_5km"]
    df["trop_x_built_5km"] = trop_no2 * df["built_5km"]
    df["trop_x_road_density_3km"] = trop_no2 * df["road_density_3km"]

    # Spatial ratio indicators
    df["built_to_green_5km"] = df["built_5km"] / (
        df["trees_5km"] + df["grass_5km"] + df["crops_5km"] + 0.001
    )
    df["road_to_green_3km"] = df["road_density_3km"] / (df["NDVI_3km"] + 0.001)
    df["pop_gradient_1_to_5"] = df["population_density_1km"] / (df["population_density_5km"] + 1)
    df["clear_sky"] = (df["cloud_fraction"] < 0.05).astype(int)

    return df


def generate_geojson(df: pd.DataFrame, target_date_str: str, model_name: str) -> dict:
    """Builds a Leaflet-compatible GeoJSON FeatureCollection with polygon grid cells."""
    lats = sorted(df["lat"].unique())
    step = round(lats[1] - lats[0], 4) if len(lats) > 1 else 0.012
    half_step = step / 2.0

    min_lat, max_lat = df["lat"].min(), df["lat"].max()
    min_lon, max_lon = df["lon"].min(), df["lon"].max()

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
            [round(lon - half_step, 5), round(lat - half_step, 5)]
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
                "built_3km": float(round(row.get("built_3km", 0.0), 3))
            }
        })

    return {
        "type": "FeatureCollection",
        "bbox": [
            round(min_lon - half_step, 4),
            round(min_lat - half_step, 4),
            round(max_lon + half_step, 4),
            round(max_lat + half_step, 4)
        ],
        "metadata": {
            "region": "Bengaluru Metropolitan Area",
            "date": target_date_str,
            "grid_resolution_deg": step,
            "total_cells": len(features),
            "target": "ground_no2",
            "unit": "µg/m³",
            "model": model_name
        },
        "features": features
    }


def update_grid(grid_file: Path | None = None, date_str: str | None = None):
    # 1. Determine input file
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

    logger.info(f"Target grid file: {grid_path.name} (Observation Date: {date_str})")

    # 2. Load model and metadata
    model_path = ARTIFACTS_DIR / "model.joblib"
    meta_path = ARTIFACTS_DIR / "model_metadata.json"

    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Model artifacts not found in {ARTIFACTS_DIR}. Run training/export first.")

    logger.info(f"Loading fitted regression model from {model_path}...")
    model = joblib.load(model_path)
    with open(meta_path) as f:
        meta = json.load(f)

    expected_features = meta["features"]
    model_name = meta.get("model_name", "Trained Model")
    logger.info(f"Model: {model_name} (expects {len(expected_features)} features)")

    # 3. Read raw grid
    df = pd.read_csv(grid_path)
    logger.info(f"Loaded {len(df)} grid records from {grid_path.name}")

    if "cell_id" not in df.columns:
        df["cell_id"] = df["station"] if "station" in df.columns else [f"BLR_CELL_{i:04d}" for i in range(len(df))]

    # 4. Feature engineering
    logger.info("Computing engineered temporal & spatial interaction features...")
    df = add_engineered_features(df, date_str)

    # 5. Check and align features
    missing_features = [f for f in expected_features if f not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required model features: {missing_features[:5]} (total missing: {len(missing_features)})")

    # 6. Batch inference
    logger.info("Running batch model inference...")
    X = df[expected_features]
    preds = model.predict(X)
    df["predicted_no2"] = np.round(preds, 2)

    logger.info(
        f"Predictions complete. Range: {preds.min():.2f} - {preds.max():.2f} µg/m³ "
        f"(Mean: {preds.mean():.2f} µg/m³, Median: {np.median(preds):.2f} µg/m³)"
    )

    # 7. Save backend Parquet
    out_parquet = DATA_DIR / "bengaluru_grid.parquet"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)
    logger.info(f"Saved backend grid parquet -> {out_parquet}")

    # 8. Generate & save GeoJSON
    out_geojson = OUTPUTS_DIR / "bengaluru_predictions.geojson"
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    geojson_data = generate_geojson(df, date_str, model_name)
    with open(out_geojson, "w") as f:
        json.dump(geojson_data, f)
    logger.info(f"Saved prediction GeoJSON -> {out_geojson} ({len(geojson_data['features'])} cells)")

    print("\n" + "=" * 65)
    print("BACKEND DATA PREPARATION COMPLETE!")
    print(f"  • Source file:      {grid_path.name}")
    print(f"  • Observation date: {date_str}")
    print(f"  • Total grid cells: {len(df)}")
    print(f"  • NO₂ predictions:  {preds.min():.2f} to {preds.max():.2f} µg/m³")
    print(f"  • Parquet output:   {out_parquet}")
    print(f"  • GeoJSON output:   {out_geojson}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inspect latest Bengaluru grid data and update backend prediction artifacts."
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Explicit path to grid CSV file (default: automatically finds newest in data/processed/no2_ground_station/)"
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Date string (YYYY-MM-DD) to select specific file or override temporal feature context"
    )

    args = parser.parse_args()
    try:
        update_grid(grid_file=args.file, date_str=args.date)
    except Exception as e:
        logger.error(f"Error updating grid: {e}", exc_info=True)
        sys.exit(1)
