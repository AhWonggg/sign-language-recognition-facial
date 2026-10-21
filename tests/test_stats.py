"""Paired statistical tests (src/stats.py) on small hand-checkable inputs."""

from __future__ import annotations

import numpy as np
import pytest

from src import stats


def test_mcnemar_counts_only_discordant_clips() -> None:
    a = np.array([1, 1, 1, 0, 0, 1], dtype=bool)
    b = np.array([1, 0, 0, 0, 1, 1], dtype=bool)
    res = stats.mcnemar_exact(a, b)
    assert (res.a_only_correct, res.b_only_correct) == (2, 1)
    # Binomial(3, 0.5): P(X <= 1) * 2 = 1.0
    assert res.p_value == pytest.approx(1.0)


def test_mcnemar_identical_models_give_p_one_and_lopsided_gives_small_p() -> None:
    same = np.array([1, 0, 1, 1], dtype=bool)
    assert stats.mcnemar_exact(same, same).p_value == 1.0
    a = np.ones(20, dtype=bool)
    b = np.zeros(20, dtype=bool)
    assert stats.mcnemar_exact(a, b).p_value < 1e-5


def test_mcnemar_rejects_unpaired_input() -> None:
    with pytest.raises(ValueError):
        stats.mcnemar_exact(np.ones(3, bool), np.ones(4, bool))


def test_holm_matches_the_textbook_procedure() -> None:
    adjusted = stats.holm([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])


def test_cluster_bootstrap_ci_contains_zero_for_equal_models_and_excludes_it_for_dominant() -> None:
    rng = np.random.default_rng(1)
    clusters = np.repeat(np.arange(10), 10)
    a = rng.random(100) < 0.8
    res_same = stats.cluster_bootstrap_diff(a, a, clusters, n_boot=2000)
    assert res_same.observed_diff == 0.0
    assert res_same.ci_low <= 0.0 <= res_same.ci_high

    better = np.ones(100, dtype=bool)
    worse = np.zeros(100, dtype=bool)
    res = stats.cluster_bootstrap_diff(better, worse, clusters, n_boot=2000)
    assert res.observed_diff == 1.0 and res.ci_low > 0
    assert res.n_clusters == 10


def test_cluster_bootstrap_averages_over_seeds_first() -> None:
    clusters = np.array([0, 0, 1, 1])
    a = np.array([[1, 1, 1, 1], [0, 0, 0, 0]], dtype=bool)  # 2 seeds, mean 0.5
    b = np.zeros((2, 4), dtype=bool)
    res = stats.cluster_bootstrap_diff(a, b, clusters, n_boot=500)
    assert res.observed_diff == pytest.approx(0.5)


def test_wilcoxon_reports_that_five_seeds_cannot_reach_p_below_0_05() -> None:
    res = stats.wilcoxon_paired([0.9, 0.91, 0.92, 0.93, 0.94], [0.8, 0.81, 0.82, 0.83, 0.84])
    assert res["min_attainable_p"] == pytest.approx(0.0625)
    assert res["p_value"] >= res["min_attainable_p"] - 1e-12


def test_wilson_interval_brackets_the_proportion() -> None:
    low, high = stats.wilson_interval(109, 126)
    assert low < 109 / 126 < high
    assert 0 <= low and high <= 1
