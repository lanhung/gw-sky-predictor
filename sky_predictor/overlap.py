from __future__ import annotations

import numpy as np
import pandas as pd

from .geometry import angular_sep_from_unit, unit_vectors

EPS = 1e-8


def log_gaussian_overlap_from_unit(mu_i: np.ndarray, mu_j: np.ndarray, sigma_i: float, sigma_j: float) -> np.ndarray:
    """Approximate log overlap between two circular Gaussian sky posteriors.

    This is a local tangent-plane approximation. It is suitable for a compact
    predicted-sky feature, but it is not a replacement for a detector-produced
    HEALPix skymap overlap.
    """
    sep = angular_sep_from_unit(mu_i, mu_j)
    var = sigma_i * sigma_i + sigma_j * sigma_j
    return (-np.log(2.0 * np.pi * var) - (sep * sep) / (2.0 * var)).astype(np.float32)


def grid_centers(ra_bins: int = 36, dec_bins: int = 18) -> np.ndarray:
    """Return RA/Dec centers for a coarse rectangular sky grid."""
    ra_edges = np.linspace(0.0, 2.0 * np.pi, ra_bins + 1)
    dec_edges = np.linspace(-0.5 * np.pi, 0.5 * np.pi, dec_bins + 1)
    ra = 0.5 * (ra_edges[:-1] + ra_edges[1:])
    dec = 0.5 * (dec_edges[:-1] + dec_edges[1:])
    rr, dd = np.meshgrid(ra, dec)
    return np.column_stack([rr.reshape(-1), dd.reshape(-1)]).astype(np.float32)


def grid_center_units(ra_bins: int = 36, dec_bins: int = 18) -> np.ndarray:
    """Return Cartesian unit vectors for the coarse sky-grid centers."""
    centers = grid_centers(ra_bins=ra_bins, dec_bins=dec_bins)
    return np.column_stack([
        np.cos(centers[:, 1]) * np.cos(centers[:, 0]),
        np.cos(centers[:, 1]) * np.sin(centers[:, 0]),
        np.sin(centers[:, 1]),
    ]).astype(np.float32)


def soft_skymap_labels(obs: pd.DataFrame, center_unit: np.ndarray, sigma: float = 0.28) -> np.ndarray:
    """Create soft grid labels centered on true RA/Dec.

    True RA/Dec are used only as supervised training labels. Downstream rerank
    should consume predicted maps or overlaps, not direct true coordinates.
    """
    true = unit_vectors(obs).astype(np.float32)
    sep = np.arccos(np.clip(true @ center_unit.T, -1.0, 1.0))
    logits = -(sep * sep) / (2.0 * sigma * sigma)
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits).astype(np.float32)
    p /= np.maximum(p.sum(axis=1, keepdims=True), EPS)
    return p


def map_center_error(prob: np.ndarray, obs: pd.DataFrame, center_unit: np.ndarray) -> np.ndarray:
    """Angular error between predicted map centroid and true RA/Dec."""
    mu = prob @ center_unit
    mu /= np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), EPS)
    true = unit_vectors(obs).astype(np.float32)
    return angular_sep_from_unit(mu, true)


def log_map_overlap(prob: np.ndarray, a: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Log dot-product overlap between two predicted discrete skymaps."""
    return np.log(np.sum(prob[a] * prob[c], axis=1) + EPS).astype(np.float32)
