"""Paired statistical comparisons of two classifiers evaluated on the same
held-out clips.

Three complementary tests are used by scripts/analyze_custom10_seeds.py, each
with a different unit of analysis:

* exact McNemar (one seed of model A vs the same seed of model B) - the unit is
  the test clip; only clips the two models disagree on carry information.
  Assumes clips are independent, which they are not entirely (13 test
  signers each contribute several clips), so it is reported per seed as a
  consistency check rather than as the headline result.
* signer-cluster paired bootstrap of the seed-averaged difference - resamples
  test *signers* (with all their clips) so within-signer correlation is kept,
  and averages over seeds so seed noise is included. This is the primary
  comparison: a 95% CI that excludes 0 is the evidence of a difference.
* Wilcoxon signed-rank on the per-seed accuracies - the unit is the training
  run. With 5 seeds the smallest attainable exact two-sided p is 0.0625, so it
  can never reach p < 0.05; it is reported for completeness only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


@dataclass
class McNemarResult:
    a_only_correct: int  # clips A gets right and B gets wrong
    b_only_correct: int
    p_value: float

    def to_json(self) -> dict:
        return asdict(self)


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> McNemarResult:
    """Exact (binomial) two-sided McNemar test on paired correctness vectors."""
    correct_a = np.asarray(correct_a, dtype=bool)
    correct_b = np.asarray(correct_b, dtype=bool)
    if correct_a.shape != correct_b.shape:
        raise ValueError("correctness vectors must be paired (same shape)")
    b = int((correct_a & ~correct_b).sum())
    c = int((~correct_a & correct_b).sum())
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return McNemarResult(a_only_correct=b, b_only_correct=c, p_value=p)


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    phat = successes / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return (float(centre - half), float(centre + half))


@dataclass
class BootstrapResult:
    observed_diff: float
    ci_low: float
    ci_high: float
    p_value: float  # two-sided, from the bootstrap distribution
    n_boot: int
    n_clusters: int

    def to_json(self) -> dict:
        return asdict(self)


def cluster_bootstrap_diff(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 10000,
    seed: int = 0,
) -> BootstrapResult:
    """Paired bootstrap of mean(correct_a) - mean(correct_b), resampling
    whole clusters (signers).

    correct_a / correct_b: (n_clips,) or (n_seeds, n_clips) correctness; with
    seeds, each clip's value is first averaged over seeds, so the statistic is
    the seed-averaged accuracy difference. Columns must be the same clips in
    the same order as `clusters`."""
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    if a.ndim == 2:
        a = a.mean(axis=0)
    if b.ndim == 2:
        b = b.mean(axis=0)
    clusters = np.asarray(clusters)
    if not (a.shape == b.shape == clusters.shape):
        raise ValueError("correctness and cluster arrays must be paired")

    diff = a - b
    unique = np.unique(clusters)
    # Per-cluster sums and counts make each resample O(n_clusters).
    sums = np.array([diff[clusters == u].sum() for u in unique])
    counts = np.array([(clusters == u).sum() for u in unique])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(unique), size=(n_boot, len(unique)))
    boot = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)

    observed = float(diff.mean())
    low, high = np.percentile(boot, [2.5, 97.5])
    # Two-sided p: how often the resampled difference falls on the other side of 0.
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return BootstrapResult(
        observed_diff=observed,
        ci_low=float(low),
        ci_high=float(high),
        p_value=float(min(1.0, p)),
        n_boot=n_boot,
        n_clusters=len(unique),
    )


def wilcoxon_paired(values_a: list[float], values_b: list[float]) -> dict:
    """Wilcoxon signed-rank on per-seed metrics. Returns the statistic, p and
    the smallest p the sample size can produce, so a reader can see when the
    test has no power."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    n = len(a)
    min_p = 2 / 2**n if n else float("nan")
    if n < 2 or np.allclose(a, b):
        return {"n": n, "statistic": float("nan"), "p_value": 1.0, "min_attainable_p": min_p}
    res = stats.wilcoxon(a, b, zero_method="zsplit")
    return {"n": n, "statistic": float(res.statistic), "p_value": float(res.pvalue), "min_attainable_p": min_p}
