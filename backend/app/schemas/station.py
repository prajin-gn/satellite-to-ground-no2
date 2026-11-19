from typing import Optional, Any
from pydantic import BaseModel, Field


class StationSummary(BaseModel):
    station: str
    lat: float
    lon: float
    state: Optional[str] = None
    observation_count: int
    mean_ground_no2: float
    max_ground_no2: float
    min_ground_no2: float
    mean_satellite_no2: float


class StationDetail(BaseModel):
    station: str
    lat: float
    lon: float
    observation_count: int
    mean_ground_no2: float
    mean_satellite_no2: float
    features: dict[str, Any]
    recent_observations: list[dict[str, Any]]


class ObservationFilter(BaseModel):
    station: Optional[str] = None
    year: Optional[int] = None
    min_no2: Optional[float] = None
    max_no2: Optional[float] = None
    page: int = 1
    page_size: int = 50


class PaginatedObservations(BaseModel):
    total: int
    page: int
    page_size: int
    total_pages: int
    data: list[dict[str, Any]]
