from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-8


def unit_vectors_from_radec(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Convert spherical sky coordinates in radians to Cartesian unit vectors."""
    return np.column_stack([
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec),
    ]).astype(np.float32)


def unit_vectors(obs: pd.DataFrame, ra_col: str = "ra", dec_col: str = "dec") -> np.ndarray:
    """Read RA/Dec columns from a catalog frame and convert them to unit vectors."""
    return unit_vectors_from_radec(
        obs[ra_col].to_numpy(dtype=np.float64),
        obs[dec_col].to_numpy(dtype=np.float64),
    )


def normalize_vectors(x: np.ndarray) -> np.ndarray:
    """Normalize rows of an array to unit length with an epsilon guard."""
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norm, EPS)).astype(np.float32)


def angular_sep_from_unit(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Great-circle angular separation for matching arrays of unit vectors."""
    return np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)).astype(np.float32)


def radec_from_unit(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert Cartesian unit vectors back to RA/Dec in radians."""
    v = normalize_vectors(vec)
    ra = np.mod(np.arctan2(v[:, 1], v[:, 0]), 2.0 * np.pi)
    dec = np.arcsin(np.clip(v[:, 2], -1.0, 1.0))
    return ra.astype(np.float32), dec.astype(np.float32)
