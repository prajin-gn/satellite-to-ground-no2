from fastapi import APIRouter
from app.services.spatial_service import spatial_service

router = APIRouter(prefix="/spatial", tags=["Spatial Map"])


@router.get("/bengaluru")
def get_bengaluru_spatial_map():
    return spatial_service.get_bengaluru_geojson()
