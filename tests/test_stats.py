from __future__ import annotations

import math

import numpy as np
import pytest

from academic_stats.stats import (
    benjamini_hochberg,
    bootstrap_ci,
    bootstrap_kruskal_epsilon,
    effect_size_label,
    kruskal_effect,
    normalized_change,
    robust_scale,
    robust_summary,
    robust_z,
    sensitivity_label,
    spearman_analysis,
)


def test_benjamini_hochberg_known_values():
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03, 0.2])
    expected = [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.2]
    assert adjusted == pytest.approx(expected)


def test_benjamini_hochberg_preserves_nan_positions():
    adjusted = benjamini_hochberg([0.01, math.nan, 0.03])
    assert adjusted[0] == pytest.approx(0.02)
    assert math.isnan(adjusted[1])
    assert adjusted[2] == pytest.approx(0.03)


def test_bootstrap_is_seeded_and_contains_center():
    values = [1, 2, 3, 4, 5, 6, 7]
    first = bootstrap_ci(values, n_boot=200, seed=7)
    second = bootstrap_ci(values, n_boot=200, seed=7)
    assert first == second
    low, high = first
    assert low <= np.median(values) <= high
    assert math.isnan(bootstrap_ci([1, 2], n_boot=100)[0])


def test_robust_summary_and_z():
    summary = robust_summary([1, 2, 3, 4, 5], n_boot=50)
    assert summary["median"] == 3
    assert summary["mad"] == 1
    assert summary["scale"] == pytest.approx(1.4826)
    assert summary["ci_low"] <= 3 <= summary["ci_high"]
    assert robust_z(5, 3, 1.4826) == pytest.approx(2 / 1.4826)
    assert math.isnan(robust_z(5, 3, math.nan))


def test_robust_scale_fallbacks():
    assert robust_scale(10, 2, 5) == pytest.approx(2 * 1.4826)
    assert robust_scale(10, 0, 2.698) == pytest.approx(2.0)
    assert math.isnan(robust_scale(10, 0, 0))
    assert normalized_change(12, 10, 2) == pytest.approx(1.0)
    assert math.isinf(normalized_change(10, 0, 0))
    assert math.isinf(normalized_change(1, 0, 0))


def test_kruskal_effect_sizes():
    result = kruskal_effect([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    assert result["n_total"] == 9
    assert result["kruskal_h"] == pytest.approx(7.2)
    assert result["p_value"] < 0.05
    assert result["epsilon_squared"] == pytest.approx(0.9)
    assert result["eta_squared_h"] == pytest.approx(0.8667, rel=1e-3)
    assert 0 <= result["epsilon_squared"] <= 1
    assert 0 <= result["eta_squared_h"] <= 1


def test_kruskal_identical_groups_have_no_effect():
    result = kruskal_effect([[1, 2, 3], [1, 2, 3], [1, 2, 3]])
    assert result["kruskal_h"] == pytest.approx(0.0)
    assert result["p_value"] == pytest.approx(1.0)
    assert result["epsilon_squared"] == pytest.approx(0.0)


def test_bootstrap_kruskal_interval_is_ordered():
    low, high = bootstrap_kruskal_epsilon(
        [[1, 2, 3], [4, 5, 6], [7, 8, 9]], n_boot=30, seed=3
    )
    assert 0 <= low <= high <= 1


def test_spearman_analysis_perfect_relationship():
    x = list(range(20))
    y = [2 * value for value in x]
    result = spearman_analysis(x, y, n_boot=30, seed=1)
    assert result["spearman_rho"] == pytest.approx(1.0)
    assert result["n"] == 20
    assert result["ci_low"] == pytest.approx(1.0)
    assert result["ci_high"] == pytest.approx(1.0)


def test_spearman_handles_missing_pairs():
    result = spearman_analysis([1, 2, math.nan, 4], [2, 4, 6, math.nan], n_boot=0)
    assert result["n"] == 2
    assert math.isnan(result["spearman_rho"])


def test_labels():
    assert sensitivity_label(0.9) == "high"
    assert sensitivity_label(0.4) == "moderate"
    assert sensitivity_label(0.1) == "low"
    assert sensitivity_label(math.nan) == "unknown"
    assert effect_size_label(0.2) == "large"
    assert effect_size_label(0.08) == "medium"
    assert effect_size_label(0.02) == "small"
    assert effect_size_label(0.001) == "negligible"
