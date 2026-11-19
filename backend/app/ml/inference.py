import logging
import numpy as np
import pandas as pd
from typing import Union, Dict, Any

from app.ml.model_loader import model_registry

logger = logging.getLogger(__name__)


def predict_no2(features_input: Union[dict[str, Any], pd.DataFrame]) -> np.ndarray:
    """
    Run ground-level NO2 inference using the fitted pipeline.
    Validates features and enforces strict column alignment.
    """
    if not model_registry.is_loaded:
        model_registry.load()

    pipeline = model_registry.pipeline
    expected_features = model_registry.get_features()

    if isinstance(features_input, dict):
        df = pd.DataFrame([features_input])
    else:
        df = features_input.copy()

    # Check for missing features
    missing = [f for f in expected_features if f not in df.columns]
    if missing:
        raise ValueError(f"Missing required model features for prediction: {missing[:5]} (total missing: {len(missing)})")

    # Order columns exactly
    X = df[expected_features]

    preds = pipeline.predict(X)
    return preds
