from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler


@dataclass
class PairOverlapConfig:
    pca_dim: int = 64
    max_iter: int = 260
    learning_rate: float = 0.06
    max_leaf_nodes: int = 31
    target_clip_min: float = -80.0
    target_clip_max: float = 4.0
    random_state: int = 42


class PairSkyOverlapRegressor:
    """Predict pair-level log sky overlap from event features.

    Event features are formed by concatenating waveform summary features and
    matching embeddings, then projecting through PCA. Pair features are
    ``abs(z_i-z_j)`` and ``z_i*z_j``.
    """

    def __init__(self, cfg: PairOverlapConfig | None = None) -> None:
        self.cfg = cfg or PairOverlapConfig()
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=self.cfg.pca_dim, svd_solver="randomized", random_state=self.cfg.random_state)
        self.regressor = HistGradientBoostingRegressor(
            max_iter=self.cfg.max_iter,
            learning_rate=self.cfg.learning_rate,
            max_leaf_nodes=self.cfg.max_leaf_nodes,
            l2_regularization=1e-4,
            random_state=self.cfg.random_state,
        )

    def fit_event_space(self, stats_x: np.ndarray, emb: np.ndarray) -> np.ndarray:
        """Fit scaler/PCA on event-level features and return projected vectors."""
        x = np.concatenate([stats_x.astype(np.float32), emb.astype(np.float32)], axis=1)
        return self.pca.fit_transform(self.scaler.fit_transform(x)).astype(np.float32)

    def transform_event_space(self, stats_x: np.ndarray, emb: np.ndarray) -> np.ndarray:
        """Project event-level features with the fitted scaler/PCA."""
        x = np.concatenate([stats_x.astype(np.float32), emb.astype(np.float32)], axis=1)
        return self.pca.transform(self.scaler.transform(x)).astype(np.float32)

    @staticmethod
    def pair_features(z: np.ndarray, a: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Build symmetric pair features from projected event vectors."""
        za = z[a]
        zc = z[c]
        return np.concatenate([np.abs(za - zc), za * zc], axis=1).astype(np.float32)

    def fit_overlap(self, z: np.ndarray, a: np.ndarray, c: np.ndarray, y_log_overlap: np.ndarray) -> None:
        """Fit the regressor on sampled pairs and target log-overlap labels."""
        y = np.clip(y_log_overlap, self.cfg.target_clip_min, self.cfg.target_clip_max)
        self.regressor.fit(self.pair_features(z, a, c), y)

    def predict_overlap(self, z: np.ndarray, a: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Predict log sky overlap for sampled pairs."""
        return self.regressor.predict(self.pair_features(z, a, c)).astype(np.float32)
