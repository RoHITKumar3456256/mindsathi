"""Reliability and power utilities (fixes D11: no Cronbach's alpha, plus sample-size tables)."""
import numpy as np
from scipy import stats


def cronbach_alpha(items) -> float:
    """items: 2-D array-like, rows = respondents, columns = scale items."""
    x = np.asarray(items, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2 or x.shape[0] < 2:
        raise ValueError("need at least 2 respondents and 2 items")
    k = x.shape[1]
    item_var = x.var(axis=0, ddof=1).sum()
    total_var = x.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return float("nan")
    return float(k / (k - 1) * (1 - item_var / total_var))


def cronbach_alpha_ci(items, n_boot: int = 5000, seed: int = 0, level: float = 0.95):
    """Percentile bootstrap CI for alpha (resampling respondents)."""
    x = np.asarray(items, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        try:
            a = cronbach_alpha(x[idx])
        except ValueError:
            continue
        if np.isfinite(a):
            vals.append(a)
    lo, hi = np.percentile(vals, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def paired_power(n: int, d: float, alpha: float = 0.05) -> float:
    """Exact power of a two-sided paired t-test (noncentral t)."""
    df = n - 1
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    nc = d * np.sqrt(n)
    return float(1 - stats.nct.cdf(tcrit, df, nc) + stats.nct.cdf(-tcrit, df, nc))


def required_pairs(d: float, power: float = 0.80, alpha: float = 0.05) -> int:
    n = 3
    while paired_power(n, d, alpha) < power:
        n += 1
    return n


def with_attrition(n: int, dropout: float = 0.20) -> int:
    return int(np.ceil(n / (1 - dropout)))


def zero_miss_upper_bound(n: int, level: float = 0.95) -> float:
    """Exact (Clopper-Pearson) one-sided upper bound on the miss rate when 0 of n were missed."""
    return float(1 - (1 - level) ** (1 / n))


def n_for_zero_miss_bound(bound: float, level: float = 0.95) -> int:
    n = 1
    while zero_miss_upper_bound(n, level) > bound:
        n += 1
    return n


def power_table():
    rows = []
    for d in (0.2, 0.3, 0.5, 0.8):
        n80, n90 = required_pairs(d, 0.80), required_pairs(d, 0.90)
        rows.append({"d": d, "n_80": n80, "n_90": n90, "recruit_80_20pct_dropout": with_attrition(n80)})
    return rows


if __name__ == "__main__":
    for r in power_table():
        print(r)
    print("n for <5% miss bound:", n_for_zero_miss_bound(0.05), " <2%:", n_for_zero_miss_bound(0.02))
