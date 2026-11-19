import logging
import math
from typing import Optional, Any
import numpy as np
import pandas as pd

from app.config import settings
from app.ml.inference import predict_no2

logger = logging.getLogger(__name__)


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0  # Earth radius in kilometers
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c


class PredictionService:
    _instance: Optional["PredictionService"] = None
    _grid_df: Optional[pd.DataFrame] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(PredictionService, cls).__new__(cls)
        return cls._instance

    def load_grid(self):
        if self._grid_df is not None:
            return

        grid_path = settings.BENGALURU_GRID_PATH
        if not grid_path.exists():
            raise FileNotFoundError(f"Bengaluru grid not found at {grid_path}")

        logger.info(f"Loading Bengaluru spatial prediction grid from {grid_path}...")
        self._grid_df = pd.read_parquet(grid_path)
        logger.info(f"Loaded {len(self._grid_df)} grid cells.")

    @property
    def grid_df(self) -> pd.DataFrame:
        if self._grid_df is None:
            self.load_grid()
        return self._grid_df

    def get_observation_date(self) -> Optional[str]:
        grid = self.grid_df
        if "satellite_time_ist" in grid.columns:
            valid_dates = grid["satellite_time_ist"].dropna()
            if not valid_dates.empty:
                val = str(valid_dates.iloc[0])
                return val.split(" ")[0] if " " in val else val[:10]
        # Check GeoJSON metadata as fallback
        try:
            geojson_path = settings.BENGALURU_GEOJSON_PATH
            if geojson_path.exists():
                import json
                with open(geojson_path) as f:
                    meta = json.load(f).get("metadata", {})
                    if "date" in meta:
                        return meta["date"]
        except Exception:
            pass
        return None

    def get_grid_info(self) -> dict[str, Any]:
        grid = self.grid_df
        obs_date = self.get_observation_date()
        return {
            "total_cells": len(grid),
            "observation_date": obs_date,
            "bounds": {
                "min_lat": float(grid["lat"].min()),
                "max_lat": float(grid["lat"].max()),
                "min_lon": float(grid["lon"].min()),
                "max_lon": float(grid["lon"].max())
            }
        }

    def is_within_bengaluru(self, lat: float, lon: float) -> bool:
        return (
            settings.BENGALURU_MIN_LAT <= lat <= settings.BENGALURU_MAX_LAT
            and settings.BENGALURU_MIN_LON <= lon <= settings.BENGALURU_MAX_LON
        )

    def predict_location(self, lat: float, lon: float) -> dict[str, Any]:
        # 1. Geographic boundary validation
        if not self.is_within_bengaluru(lat, lon):
            return {
                "latitude": lat,
                "longitude": lon,
                "predicted_no2": 0.0,
                "unit": "µg/m³",
                "status": "error",
                "message": (
                    f"Selected location ({lat:.4f}, {lon:.4f}) is outside the supported Bengaluru region "
                    f"[{settings.BENGALURU_MIN_LAT} - {settings.BENGALURU_MAX_LAT}°N, "
                    f"{settings.BENGALURU_MIN_LON} - {settings.BENGALURU_MAX_LON}°E]. "
                    "Pre-downloaded satellite and environmental features are strictly available for Bengaluru only."
                )
            }

        # 2. Nearest grid cell retrieval
        grid = self.grid_df
        # Vectorized Euclidean approx distance to find candidate
        dists = (grid["lat"] - lat) ** 2 + (grid["lon"] - lon) ** 2
        nearest_idx = dists.idxmin()
        nearest_row = grid.loc[nearest_idx]

        dist_km = haversine_distance_km(lat, lon, nearest_row["lat"], nearest_row["lon"])

        # 3. Model inference using exact preprocessed pipeline
        feature_dict = nearest_row.to_dict()
        pred_array = predict_no2(feature_dict)
        predicted_val = float(round(pred_array[0], 2))

        # Format key feature indicators for frontend inspection
        inspection_features = {
            "satellite_no2_scaled": float(round(nearest_row["tropospheric_NO2_column_number_density"] * 1e5, 3)),
            "cloud_fraction": float(round(nearest_row.get("cloud_fraction", 0.0), 3)),
            "population_density_3km": float(round(nearest_row.get("population_density_3km", 0.0), 1)),
            "population_count_3km": int(round(nearest_row.get("population_count_3km", 0.0))),
            "road_density_3km": float(round(nearest_row.get("road_density_3km", 0.0), 2)),
            "major_road_density_3km": float(round(nearest_row.get("major_road_density_3km", 0.0), 2)),
            "built_3km": float(round(nearest_row.get("built_3km", 0.0), 3)),
            "trees_3km": float(round(nearest_row.get("trees_3km", 0.0), 3)),
            "crops_3km": float(round(nearest_row.get("crops_3km", 0.0), 3)),
            "water_3km": float(round(nearest_row.get("water_3km", 0.0), 3)),
            "NDVI_3km": float(round(nearest_row.get("NDVI_3km", 0.0), 3)),
            "elevation_3km": float(round(nearest_row.get("elevation_3km", 0.0), 1))
        }

        # Extract observation date if available
        obs_date = None
        if "satellite_time_ist" in nearest_row and pd.notna(nearest_row["satellite_time_ist"]):
            val = str(nearest_row["satellite_time_ist"])
            obs_date = val.split(" ")[0] if " " in val else val[:10]
        else:
            obs_date = self.get_observation_date()

        return {
            "latitude": lat,
            "longitude": lon,
            "predicted_no2": predicted_val,
            "unit": "µg/m³",
            "status": "success",
            "nearest_cell_id": str(nearest_row["cell_id"]),
            "distance_km": float(round(dist_km, 3)),
            "observation_date": obs_date,
            "features": inspection_features
        }


prediction_service = PredictionService()
