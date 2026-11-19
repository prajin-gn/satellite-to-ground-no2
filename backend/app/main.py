import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.ml.model_loader import model_registry
from app.services.data_service import data_service
from app.services.metrics_service import metrics_service
from app.services.prediction_service import prediction_service
from app.services.spatial_service import spatial_service

from app.api.routes import dashboard, data, metrics, predict, spatial

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("backend")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing NO2 Dashboard Backend services...")
    try:
        model_registry.load()
        data_service.load_data()
        metrics_service.load_metrics()
        prediction_service.load_grid()
        spatial_service.get_bengaluru_geojson()
        logger.info("All model artifacts and spatial datasets loaded successfully.")
    except Exception as e:
        logger.error(f"Error during application startup initialization: {e}", exc_info=True)
    yield
    logger.info("Shutting down backend services.")


app = FastAPI(
    title=settings.PROJECT_NAME,
    description="FastAPI Backend for AI-Based Spatial Downscaling of Satellite NO₂ Maps",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow Vite dev servers
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Health endpoint
@app.get("/api/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model_registry.is_loaded,
        "dataset_loaded": data_service._df is not None,
        "version": "1.0.0"
    }

# API Routers
app.include_router(dashboard.router, prefix=settings.API_V1_STR)
app.include_router(data.router, prefix=settings.API_V1_STR)
app.include_router(metrics.router, prefix=settings.API_V1_STR)
app.include_router(predict.router, prefix=settings.API_V1_STR)
app.include_router(spatial.router, prefix=settings.API_V1_STR)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=True)
