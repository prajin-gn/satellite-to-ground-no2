import json
import logging
from pathlib import Path
from typing import Optional, Any

import joblib
from app.config import settings

logger = logging.getLogger(__name__)


class ModelRegistry:
    _instance: Optional["ModelRegistry"] = None
    pipeline: Any = None
    metadata: dict[str, Any] = {}
    is_loaded: bool = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelRegistry, cls).__new__(cls)
        return cls._instance

    def load(self):
        if self.is_loaded:
            return

        model_path = settings.MODEL_PATH
        meta_path = settings.MODEL_METADATA_PATH

        if not model_path.exists():
            logger.error(f"Model file not found at: {model_path}")
            raise FileNotFoundError(f"Model file not found: {model_path}")

        logger.info(f"Loading trained regression pipeline from {model_path}...")
        self.pipeline = joblib.load(model_path)

        if meta_path.exists():
            with open(meta_path, "r") as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {"features": []}

        self.is_loaded = True
        logger.info("Model pipeline loaded successfully.")

    def get_features(self) -> list[str]:
        if "features" in self.metadata and self.metadata["features"]:
            return self.metadata["features"]
        if self.pipeline is not None and hasattr(self.pipeline, "named_steps"):
            prep = self.pipeline.named_steps.get("preprocessor")
            if prep and hasattr(prep, "transformers"):
                return list(prep.transformers[0][2])
        return []


model_registry = ModelRegistry()
