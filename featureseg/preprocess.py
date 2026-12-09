"""Scaling of attribution matrices before HMM fitting.

Both scalings normalise first and then take absolute values (sign is folded).

zscore         per sample s:  z = |(a - mean_s) / sd_s|          (sd with ddof=0;
               a constant sample gives all zeros)
global_robust  whole matrix:  z = |(a - median) / (1.4826 * MAD)|  (scale 1 if MAD ~ 0)
"""
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SCALINGS = ("zscore", "global_robust")


def robust_global_params(raw: pd.DataFrame) -> Tuple[float, float]:
    """(median, 1.4826 * MAD) over all values of the matrix."""
    arr = raw.to_numpy(dtype=float)
    median = float(np.median(arr))
    scale = 1.4826 * float(np.median(np.abs(arr - median)))
    return median, (scale if scale > 1e-12 else 1.0)


def scale_row(values: np.ndarray, scaling: str, params: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Scale one sample's attribution vector; returns shape (n_bins, 1)."""
    x = np.asarray(values, dtype=float).reshape(-1, 1)
    if scaling == "zscore":
        return np.abs(StandardScaler().fit_transform(x))
    if scaling == "global_robust":
        median, scale = params
        return np.abs((x - median) / scale)
    raise ValueError(f"unknown scaling {scaling!r}; choose from {SCALINGS}")


def scale_matrix(raw: pd.DataFrame, scaling: str):
    """Scale every sample and stack them for pooled fitting.

    Returns X (n_samples * n_bins, 1), lengths (one entry per sample) and the
    global parameters (None for zscore).
    """
    params = robust_global_params(raw) if scaling == "global_robust" else None
    vals = raw.to_numpy(dtype=float)
    X = np.vstack([scale_row(row, scaling, params) for row in vals])
    lengths = np.full(vals.shape[0], vals.shape[1], dtype=int)
    return X, lengths, params
