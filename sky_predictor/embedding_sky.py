from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .geometry import angular_sep_from_unit, normalize_vectors, unit_vectors


@dataclass
class EmbeddingSkyFit:
    sigma_rad: float
    mean_error_rad: float
    median_error_rad: float


class EmbeddingSkyRegressor:
    """Ridge baseline mapping waveform/matching embeddings to sky unit vectors.

    This is the fastest diagnostic model. It answers whether the learned
    waveform embedding contains recoverable sky-location information.
    """

    def __init__(self, min_sigma_rad: float = 0.03, alphas: np.ndarray | None = None) -> None:
        self.min_sigma_rad = float(min_sigma_rad)
        self.alphas = alphas if alphas is not None else np.logspace(-4, 3, 12)
        self.model = make_pipeline(StandardScaler(), RidgeCV(alphas=self.alphas))
        self.fit_info: EmbeddingSkyFit | None = None

    def fit(self, train_obs: pd.DataFrame, train_emb: np.ndarray, val_obs: pd.DataFrame, val_emb: np.ndarray) -> EmbeddingSkyFit:
        """Fit on train embeddings and estimate angular-error scale on validation."""
        self.model.fit(train_emb.astype(np.float32), unit_vectors(train_obs))
        pred = self.predict_unit(val_emb)
        err = angular_sep_from_unit(pred, unit_vectors(val_obs))
        info = EmbeddingSkyFit(
            sigma_rad=float(max(self.min_sigma_rad, np.median(err))),
            mean_error_rad=float(np.mean(err)),
            median_error_rad=float(np.median(err)),
        )
        self.fit_info = info
        return info

    def predict_unit(self, emb: np.ndarray) -> np.ndarray:
        """Predict normalized sky unit vectors from embeddings."""
        return normalize_vectors(self.model.predict(emb.astype(np.float32)))
