import json
import logging
from typing import Optional, Any
from app.config import settings

logger = logging.getLogger(__name__)


class SpatialService:
    _instance: Optional["SpatialService"] = None
    _geojson_cache: Optional[dict[str, Any]] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(SpatialService, cls).__new__(cls)
        return cls._instance

    def get_bengaluru_geojson(self) -> dict[str, Any]:
        if self._geojson_cache is not None:
            return self._geojson_cache

        geojson_path = settings.BENGALURU_GEOJSON_PATH
        if not geojson_path.exists():
            raise FileNotFoundError(f"Bengaluru GeoJSON predictions not found at {geojson_path}")

        logger.info(f"Loading Bengaluru GeoJSON from {geojson_path}...")
        with open(geojson_path, "r") as f:
            data = json.load(f)

        self._geojson_cache = data
        return self._geojson_cache


spatial_service = SpatialService()
