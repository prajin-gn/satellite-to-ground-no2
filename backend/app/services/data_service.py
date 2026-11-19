import logging
import math
from typing import Optional, Any
import numpy as np
import pandas as pd

from app.config import settings

logger = logging.getLogger(__name__)


class DataService:
    _instance: Optional["DataService"] = None
    _df: Optional[pd.DataFrame] = None
    _stations_df: Optional[pd.DataFrame] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(DataService, cls).__new__(cls)
        return cls._instance

    def load_data(self):
        if self._df is not None:
            return

        path = settings.TRAINING_DATA_PATH
        logger.info(f"Loading training data from {path}...")
        if not path.exists():
            raise FileNotFoundError(f"Training data not found at {path}")

        df = pd.read_parquet(path)
        # Ensure numeric ground_no2
        df["ground_no2"] = pd.to_numeric(df["ground_no2"], errors="coerce")
        df = df[df["ground_no2"].notna()].reset_index(drop=True)
        self._df = df

        # Build stations aggregate table
        agg_funcs = {
            "lat": "first",
            "lon": "first",
            "ground_no2": ["count", "mean", "min", "max"],
            "tropospheric_NO2_column_number_density": "mean"
        }
        st_agg = df.groupby("station").agg(agg_funcs)
        st_agg.columns = [
            "lat", "lon", "observation_count", "mean_ground_no2",
            "min_ground_no2", "max_ground_no2", "mean_satellite_no2"
        ]
        st_agg = st_agg.reset_index()
        # Scale satellite for human readability in metadata
        st_agg["mean_ground_no2"] = st_agg["mean_ground_no2"].round(2)
        st_agg["min_ground_no2"] = st_agg["min_ground_no2"].round(2)
        st_agg["max_ground_no2"] = st_agg["max_ground_no2"].round(2)
        st_agg["mean_satellite_no2"] = (st_agg["mean_satellite_no2"] * 1e5).round(3)
        self._stations_df = st_agg
        logger.info(f"Loaded {len(df):,} observations across {len(st_agg)} stations.")

    @property
    def df(self) -> pd.DataFrame:
        if self._df is None:
            self.load_data()
        return self._df

    @property
    def stations_df(self) -> pd.DataFrame:
        if self._stations_df is None:
            self.load_data()
        return self._stations_df

    def get_dashboard_summary(self) -> dict[str, Any]:
        df = self.df
        st_df = self.stations_df

        # Ground NO2 histogram buckets
        g_vals = df[df["ground_no2"] <= 100]["ground_no2"].dropna()
        g_counts, g_bin_edges = np.histogram(g_vals, bins=15)
        ground_distribution = [
            {
                "range": f"{round(g_bin_edges[i], 1)} - {round(g_bin_edges[i+1], 1)}",
                "count": int(g_counts[i]),
                "bin_mid": float((g_bin_edges[i] + g_bin_edges[i+1]) / 2)
            }
            for i in range(len(g_counts))
        ]

        # Satellite NO2 histogram buckets
        s_vals = (df["tropospheric_NO2_column_number_density"] * 1e5).dropna()
        s_counts, s_bin_edges = np.histogram(s_vals, bins=15)
        satellite_distribution = [
            {
                "range": f"{round(s_bin_edges[i], 2)} - {round(s_bin_edges[i+1], 2)}",
                "count": int(s_counts[i]),
                "bin_mid": float((s_bin_edges[i] + s_bin_edges[i+1]) / 2)
            }
            for i in range(len(s_counts))
        ]

        return {
            "total_stations": int(len(st_df)),
            "total_observations": int(len(df)),
            "mean_ground_no2": float(round(df["ground_no2"].mean(), 2)),
            "ground_no2_distribution": ground_distribution,
            "satellite_no2_distribution": satellite_distribution,
            "bengaluru_stations_count": int(st_df["station"].str.contains("bangalore|bengaluru", case=False).sum())
        }

    def get_stations(self) -> list[dict[str, Any]]:
        return self.stations_df.to_dict(orient="records")

    def get_station_detail(self, station_name: str) -> Optional[dict[str, Any]]:
        st_row = self.stations_df[self.stations_df["station"] == station_name]
        if st_row.empty:
            return None

        st_info = st_row.iloc[0].to_dict()
        obs = self.df[self.df["station"] == station_name].copy()

        # Key static environmental features from the first row
        first_row = obs.iloc[0]
        feature_keys = [
            "population_density_1km", "population_density_3km", "population_density_5km",
            "population_count_3km", "road_density_1km", "road_density_3km", "road_density_5km",
            "major_road_density_3km", "built_3km", "trees_3km", "crops_3km", "water_3km",
            "elevation_3km", "slope_3km", "NDVI_3km", "EVI_3km"
        ]
        features = {}
        for k in feature_keys:
            if k in first_row and pd.notna(first_row[k]):
                features[k] = float(round(first_row[k], 4))

        # Recent 10 observations
        recent_cols = [
            "satellite_time_ist", "ground_no2", "tropospheric_NO2_column_number_density",
            "cloud_fraction", "time_difference_minutes"
        ]
        available_recent_cols = [c for c in recent_cols if c in obs.columns]
        recent = obs[available_recent_cols].head(10).to_dict(orient="records")
        for r in recent:
            if "tropospheric_NO2_column_number_density" in r:
                r["tropospheric_NO2_column_number_density"] = float(round(r["tropospheric_NO2_column_number_density"] * 1e5, 3))
            if "ground_no2" in r:
                r["ground_no2"] = float(round(r["ground_no2"], 2))

        return {
            "station": st_info["station"],
            "lat": st_info["lat"],
            "lon": st_info["lon"],
            "observation_count": int(st_info["observation_count"]),
            "mean_ground_no2": float(st_info["mean_ground_no2"]),
            "min_ground_no2": float(st_info["min_ground_no2"]),
            "max_ground_no2": float(st_info["max_ground_no2"]),
            "mean_satellite_no2": float(st_info["mean_satellite_no2"]),
            "features": features,
            "recent_observations": recent
        }

    def get_paginated_observations(
        self,
        station: Optional[str] = None,
        year: Optional[int] = None,
        min_no2: Optional[float] = None,
        max_no2: Optional[float] = None,
        page: int = 1,
        page_size: int = 50
    ) -> dict[str, Any]:
        df = self.df

        if station:
            df = df[df["station"] == station]
        if year:
            df = df[df["year"] == year]
        if min_no2 is not None:
            df = df[df["ground_no2"] >= min_no2]
        if max_no2 is not None:
            df = df[df["ground_no2"] <= max_no2]

        total = len(df)
        page = max(1, page)
        page_size = min(max(10, page_size), 200)
        total_pages = math.ceil(total / page_size) if total > 0 else 1

        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size

        display_cols = [
            "station", "lat", "lon", "year", "satellite_time_ist",
            "ground_no2", "tropospheric_NO2_column_number_density",
            "cloud_fraction", "population_density_3km", "road_density_3km",
            "built_3km", "trees_3km", "elevation_3km", "NDVI_3km"
        ]
        avail_cols = [c for c in display_cols if c in df.columns]
        page_df = df[avail_cols].iloc[start_idx:end_idx].copy()

        # Format numeric floats
        if "tropospheric_NO2_column_number_density" in page_df.columns:
            page_df["tropospheric_NO2_column_number_density"] = (
                page_df["tropospheric_NO2_column_number_density"] * 1e5
            ).round(3)

        records = page_df.to_dict(orient="records")

        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "data": records
        }


data_service = DataService()
