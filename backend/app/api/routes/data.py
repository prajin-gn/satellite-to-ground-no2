from typing import Optional
from fastapi import APIRouter, HTTPException, Query

from app.services.data_service import data_service
from app.schemas.station import PaginatedObservations

router = APIRouter(prefix="/data", tags=["Data Explorer"])


@router.get("/stations")
def get_stations():
    return data_service.get_stations()


@router.get("/stations/{station_id}")
def get_station_detail(station_id: str):
    detail = data_service.get_station_detail(station_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Monitoring station '{station_id}' not found.")
    return detail


@router.get("/observations")
def get_observations(
    station: Optional[str] = Query(None, description="Filter by station name"),
    year: Optional[int] = Query(None, description="Filter by year (e.g. 2018 or 2019)"),
    min_no2: Optional[float] = Query(None, description="Minimum ground NO2 (µg/m³)"),
    max_no2: Optional[float] = Query(None, description="Maximum ground NO2 (µg/m³)"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(50, ge=1, le=200, description="Items per page")
):
    return data_service.get_paginated_observations(
        station=station,
        year=year,
        min_no2=min_no2,
        max_no2=max_no2,
        page=page,
        page_size=page_size
    )
