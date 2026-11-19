import json
import logging
from typing import Optional, Any
import numpy as np
import pandas as pd

from app.config import settings

logger = logging.getLogger(__name__)


class MetricsService:
    _instance: Optional["MetricsService"] = None
    _metrics: Optional[dict[str, Any]] = None
    _val_df: Optional[pd.DataFrame] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(MetricsService, cls).__new__(cls)
        return cls._instance

    def load_metrics(self):
        if self._metrics is not None:
            return

        metrics_file = settings.METRICS_PATH
        if not metrics_file.exists():
            raise FileNotFoundError(f"Metrics file not found at {metrics_file}")

        with open(metrics_file, "r") as f:
            self._metrics = json.load(f)

        val_file = settings.VALIDATION_PREDICTIONS_PATH
        if val_file.exists():
            self._val_df = pd.read_parquet(val_file)

    def get_metrics(self) -> dict[str, Any]:
        if self._metrics is None:
            self.load_metrics()
        return self._metrics

    def get_validation_chart_data(self, sample_size: int = 400) -> dict[str, Any]:
        if self._val_df is None:
            self.load_metrics()

        if self._val_df is None or self._val_df.empty:
            return {}

        df = self._val_df
        # Sample for smooth browser chart rendering
        if len(df) > sample_size:
            sample_df = df.sample(n=sample_size, random_state=42).copy()
        else:
            sample_df = df.copy()

        scatter_actual_vs_predicted = [
            {"x": float(round(r["actual"], 2)), "y": float(round(r["predicted"], 2))}
            for _, r in sample_df.iterrows()
        ]

        scatter_residuals_vs_predicted = [
            {"x": float(round(r["predicted"], 2)), "y": float(round(r["residual"], 2))}
            for _, r in sample_df.iterrows()
        ]

        # Residual histogram distribution
        residuals = df["residual"].dropna()
        counts, bin_edges = np.histogram(residuals, bins=25)
        residual_distribution = [
            {
                "range": f"{round(bin_edges[i], 1)} - {round(bin_edges[i+1], 1)}",
                "count": int(counts[i]),
                "bin_mid": float(round((bin_edges[i] + bin_edges[i+1]) / 2, 2))
            }
            for i in range(len(counts))
        ]

        # Actual vs Predicted distribution curves
        act_counts, act_bins = np.histogram(df["actual"], bins=20)
        pred_counts, pred_bins = np.histogram(df["predicted"], bins=20)
        distribution_comparison = {
            "bins": [round(b, 1) for b in act_bins[:-1]],
            "actual_counts": [int(c) for c in act_counts],
            "predicted_counts": [int(c) for c in pred_counts]
        }

        min_val = float(min(df["actual"].min(), df["predicted"].min()))
        max_val = float(max(df["actual"].max(), df["predicted"].max()))

        return {
            "total_validation_samples": int(len(df)),
            "scatter_actual_vs_predicted": scatter_actual_vs_predicted,
            "scatter_residuals_vs_predicted": scatter_residuals_vs_predicted,
            "residual_distribution": residual_distribution,
            "distribution_comparison": distribution_comparison,
            "diagonal_line": {
                "min": round(min_val, 1),
                "max": round(max_val, 1)
            }
        }


metrics_service = MetricsService()
