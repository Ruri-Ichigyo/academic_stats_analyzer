"""Small, explicit statistical utilities for the experiment layer.

Everything here is descriptive or exploratory.  None of these functions turns a
measurement into an authorship / AI-origin probability.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Sequence

import numpy as np
from scipy.stats import kruskal, spearmanr

DEFAULT_SEED = 42
_EPSILON = 1e-12


def finite_array(values: Iterable[float]) -> np.ndarray:
    """Return finite float values as a one-dimensional NumPy array."""

    array = np.asarray(list(values), dtype=float).ravel()
    return array[np.isfinite(array)]


def bootstrap_ci(
    values: Iterable[float],
    statistic: str = "median",
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for a median or mean.

    Returns ``(nan, nan)`` when fewer than three finite values are available.
    The resampling is seeded, so identical inputs produce identical intervals.
    """

    array = finite_array(values)
    if len(array) < 3 or n_boot <= 0:
        return math.nan, math.nan
    if statistic not in {"median", "mean"}:
        raise ValueError("statistic must be 'median' or 'mean'")
    if not 0.0 < ci < 1.0:
        raise ValueError("ci must lie between 0 and 1")

    rng = np.random.default_rng(seed)
    statistics: list[np.ndarray] = []
    chunk = max(1, min(n_boot, 5_000_000 // max(1, len(array))))
    remaining = n_boot
    reducer = np.median if statistic == "median" else np.mean
    while remaining > 0:
        size = min(chunk, remaining)
        indices = rng.integers(0, len(array), size=(size, len(array)))
        statistics.append(reducer(array[indices], axis=1))
        remaining -= size
    distribution = np.concatenate(statistics)
    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(distribution, [alpha, 1.0 - alpha])
    return float(low), float(high)


def robust_scale(median: float, mad: float, iqr: float) -> float:
    """Robust scale with a documented fallback chain.

    ``1.4826 * MAD`` is the consistency constant for normal data.  When MAD is
    zero (many tied values), fall back to ``IQR / 1.349``.  If both are zero,
    return NaN so callers do not divide by zero.
    """

    if np.isfinite(mad) and mad > 0:
        return float(1.4826 * mad)
    if np.isfinite(iqr) and iqr > 0:
        return float(iqr / 1.349)
    return math.nan


def robust_summary(
    values: Iterable[float],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Median-centred descriptive summary with a bootstrap CI."""

    array = finite_array(values)
    n = len(array)
    if n == 0:
        return {
            "n_values": 0, "mean": math.nan, "sd": math.nan,
            "median": math.nan, "q25": math.nan, "q75": math.nan,
            "iqr": math.nan, "mad": math.nan, "scale": math.nan,
            "ci_low": math.nan, "ci_high": math.nan,
        }
    q25, median, q75 = np.quantile(array, [0.25, 0.50, 0.75])
    median = float(median)
    q25 = float(q25)
    q75 = float(q75)
    mad = float(np.median(np.abs(array - median)))
    iqr = q75 - q25
    low, high = bootstrap_ci(array, "median", n_boot=n_boot, ci=ci, seed=seed)
    return {
        "n_values": int(n),
        "mean": float(np.mean(array)),
        "sd": float(np.std(array, ddof=1)) if n > 1 else math.nan,
        "median": median,
        "q25": q25,
        "q75": q75,
        "iqr": float(iqr),
        "mad": mad,
        "scale": robust_scale(median, mad, iqr),
        "ci_low": low,
        "ci_high": high,
    }


def robust_z(value: float, median: float, scale: float) -> float:
    """Robust z-score using a precomputed robust scale."""

    if not all(np.isfinite([value, median, scale])) or scale <= 0:
        return math.nan
    return float((value - median) / scale)


def normalized_change(new_value: float, base_value: float, scale: float) -> float:
    """Absolute change normalized by a robust baseline scale.

    Falls back to ``|base|`` and then to a tiny epsilon, so features centred at
    zero do not explode when the scale is degenerate.
    """

    if not np.isfinite(new_value) or not np.isfinite(base_value):
        return math.nan
    denominator = scale if np.isfinite(scale) and scale > 0 else abs(base_value)
    if denominator <= _EPSILON:
        return 0.0 if abs(new_value - base_value) <= _EPSILON else math.inf
    return float(abs(new_value - base_value) / denominator)


def benjamini_hochberg(pvalues: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted p-values, preserving input order.

    NaNs are preserved.  The adjusted values are monotone and capped at 1.
    """

    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full(p.shape, math.nan, dtype=float)
    finite_mask = np.isfinite(p)
    if not np.any(finite_mask):
        return adjusted

    finite = p[finite_mask]
    n = len(finite)
    order = np.argsort(finite, kind="stable")
    ranked = finite[order]
    raw = ranked * n / np.arange(1, n + 1)
    monotone = np.minimum.accumulate(raw[::-1])[::-1]
    monotone = np.clip(monotone, 0.0, 1.0)
    restored = np.empty(n, dtype=float)
    restored[order] = monotone
    adjusted[finite_mask] = restored
    return adjusted


def kruskal_effect(groups: Sequence[Iterable[float]]) -> dict[str, float]:
    """Kruskal-Wallis test with two rank effect sizes.

    - ``epsilon_squared``: rank epsilon squared, ``H * (n + 1) / (n^2 - 1)``.
    - ``eta_squared_h``: ``(H - k + 1) / (n - k)``, clipped to [0, 1].
    """

    arrays = [finite_array(group) for group in groups]
    arrays = [array for array in arrays if len(array) > 0]
    n_total = int(sum(len(array) for array in arrays))
    k = len(arrays)
    result = {
        "n_total": n_total,
        "n_groups": k,
        "kruskal_h": math.nan,
        "kruskal_df": float(max(0, k - 1)),
        "p_value": math.nan,
        "epsilon_squared": math.nan,
        "eta_squared_h": math.nan,
    }
    if k < 2 or n_total <= k:
        return result

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            h_stat, p_value = kruskal(*arrays)
        except ValueError:
            return result
    if not np.isfinite(h_stat):
        return result

    epsilon_squared = h_stat * (n_total + 1) / (n_total ** 2 - 1)
    eta_squared = (h_stat - k + 1) / (n_total - k)
    result.update(
        {
            "kruskal_h": float(h_stat),
            "p_value": float(p_value),
            "epsilon_squared": float(min(1.0, max(0.0, epsilon_squared))),
            "eta_squared_h": float(min(1.0, max(0.0, eta_squared))),
        }
    )
    return result


def bootstrap_kruskal_epsilon(
    groups: Sequence[Iterable[float]],
    n_boot: int = 500,
    ci: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Percentile bootstrap CI for rank epsilon squared.

    Resampling is stratified within each group; group sizes are preserved.
    This is an exploratory interval and does not repair non-independence.
    """

    arrays = [finite_array(group) for group in groups]
    arrays = [array for array in arrays if len(array) > 0]
    if len(arrays) < 2 or n_boot <= 0:
        return math.nan, math.nan

    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(n_boot):
        sample = [
            rng.choice(array, size=len(array), replace=True) for array in arrays
        ]
        estimate = kruskal_effect(sample)["epsilon_squared"]
        if np.isfinite(estimate):
            estimates.append(float(estimate))
    if len(estimates) < 2:
        return math.nan, math.nan
    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(estimates, [alpha, 1.0 - alpha])
    return float(low), float(high)


def spearman_analysis(
    x_values: Iterable[float],
    y_values: Iterable[float],
    n_boot: int = 500,
    ci: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Spearman correlation with pairwise deletion and bootstrap CI."""

    x = np.asarray(list(x_values), dtype=float)
    y = np.asarray(list(y_values), dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    n = len(x)
    result = {
        "n": int(n),
        "spearman_rho": math.nan,
        "p_value": math.nan,
        "ci_low": math.nan,
        "ci_high": math.nan,
    }
    if n < 4:
        return result

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho, p_value = spearmanr(x, y)
    if not np.isfinite(rho):
        return result
    result["spearman_rho"] = float(rho)
    result["p_value"] = float(p_value)

    if n_boot <= 0:
        return result
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(n_boot):
        indices = rng.integers(0, n, size=n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimate, _ = spearmanr(x[indices], y[indices])
        if np.isfinite(estimate):
            estimates.append(float(estimate))
    if len(estimates) >= 2:
        alpha = (1.0 - ci) / 2.0
        low, high = np.quantile(estimates, [alpha, 1.0 - alpha])
        result["ci_low"] = float(low)
        result["ci_high"] = float(high)
    return result


def sensitivity_label(abs_rho: float) -> str:
    """Conventional, clearly heuristic labels for length sensitivity."""

    if not np.isfinite(abs_rho):
        return "unknown"
    if abs_rho >= 0.5:
        return "high"
    if abs_rho >= 0.3:
        return "moderate"
    return "low"


def effect_size_label(epsilon_squared: float) -> str:
    """Heuristic rank effect-size labels (0.01 / 0.06 / 0.14)."""

    if not np.isfinite(epsilon_squared):
        return "unknown"
    if epsilon_squared >= 0.14:
        return "large"
    if epsilon_squared >= 0.06:
        return "medium"
    if epsilon_squared >= 0.01:
        return "small"
    return "negligible"
