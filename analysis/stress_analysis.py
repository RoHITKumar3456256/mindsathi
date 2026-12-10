"""Paired pre/post PSS-4 stress analysis (sign-safe d_z, CI, Wilcoxon)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


def ensure_export_dir() -> Path:
    export_dir = Path(__file__).resolve().parent.parent / "data" / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    return export_dir


def analyze(df: pd.DataFrame, min_pairs: int = 10) -> dict:
    """Run paired pre/post PSS-4 analysis.

    Keeps the sign of change (post - pre): negative means stress decreased.
    Refuses to run on fewer than `min_pairs` complete pairs.
    """
    ensure_export_dir()
    if df is None or df.empty:
        raise ValueError("No session data available for analysis.")

    paired = df[["pre_pss", "post_pss"]].dropna()
    n = len(paired)
    if n < min_pairs:
        raise ValueError(f"Insufficient paired observations: {n} < {min_pairs} required.")

    pre = paired["pre_pss"].to_numpy(dtype=float)
    post = paired["post_pss"].to_numpy(dtype=float)
    diff = post - pre  # negative = reduction in stress

    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    d_z = float(mean_diff / sd_diff) if sd_diff > 0 else 0.0

    # 95% CI for d_z using normal approximation
    se_d = float(np.sqrt(1.0 / n + (d_z ** 2) / (2.0 * n)))
    ci_low = d_z - 1.96 * se_d
    ci_high = d_z + 1.96 * se_d

    t_stat, p_val = stats.ttest_rel(post, pre)
    try:
        w_stat, w_p = stats.wilcoxon(diff)
    except ValueError:
        w_stat, w_p = 0.0, 1.0

    return {
        "n_pairs": int(n),
        "pre_mean": round(float(np.mean(pre)), 3),
        "post_mean": round(float(np.mean(post)), 3),
        "mean_change": round(mean_diff, 3),
        "d_z": round(d_z, 4),
        "d_z_ci_low": round(ci_low, 4),
        "d_z_ci_high": round(ci_high, 4),
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 6),
        "wilcoxon_stat": round(float(w_stat), 4),
        "wilcoxon_p": round(float(w_p), 6),
    }


analyze_stress_reduction = analyze
