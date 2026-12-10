"""Reliability analysis: Cronbach's alpha with bootstrap 95% confidence interval."""
from __future__ import annotations

import numpy as np
import pandas as pd


def cronbach_alpha(df: pd.DataFrame) -> float:
    """Compute Cronbach's alpha for a DataFrame of item scores (rows=participants, cols=items)."""
    if df is None or df.empty:
        raise ValueError("DataFrame is empty.")
    clean = df.dropna()
    if len(clean) < 2 or clean.shape[1] < 2:
        raise ValueError("Need at least 2 participants and 2 items for Cronbach's alpha.")

    arr = clean.to_numpy(dtype=float)
    k = arr.shape[1]
    item_vars = arr.var(axis=0, ddof=1)
    total_var = arr.sum(axis=1).var(axis=0, ddof=1)
    if total_var == 0:
        return 0.0
    return float((k / (k - 1.0)) * (1.0 - item_vars.sum() / total_var))


def alpha(df: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Return (alpha, ci_low, ci_high) using percentile bootstrap."""
    point = cronbach_alpha(df)
    clean = df.dropna()
    rng = np.random.default_rng(seed)
    n = len(clean)
    boot_vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = clean.iloc[idx]
        try:
            boot_vals.append(cronbach_alpha(sample))
        except ValueError:
            continue
    if not boot_vals:
        return (point, point, point)
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return (round(point, 4), round(float(lo), 4), round(float(hi), 4))
