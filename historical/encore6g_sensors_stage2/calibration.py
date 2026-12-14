"""Exact task-specific calibration for a fixed adaptive acquisition path.

These functions do not establish exchangeability of drive-test snapshots.
The rank calculation has a finite-sample interpretation only when the training
and policy choices are independent of exchangeable calibration/test units.
"""
import math
import numpy as np
from benchmark.primitives import evaluate_paths, metric_values

SCALE_FLOOR = 1e-6


def normalize_scales(paths):
    """Use the same strictly positive hidden-beam scales for score and replay."""
    hidden = np.isfinite(paths.prefix_excess_mean)
    paths.prefix_excess_sd[hidden] = np.maximum(paths.prefix_excess_sd[hidden], SCALE_FLOOR)
    return paths


def prefix_thresholds(paths, delta):
    normalize_scales(paths)
    hidden = np.isfinite(paths.prefix_excess_mean)
    threshold = np.full_like(paths.prefix_excess_mean, np.inf)
    np.divide(float(delta) - paths.prefix_excess_mean, paths.prefix_excess_sd,
              out=threshold, where=hidden)
    # The full-scan prefix has threshold +inf, so it always stops.
    return threshold.min(axis=2)


def critical_scores(paths, delta):
    """Failure iff q <= score (in exact arithmetic); empty bad-prefix max=-inf.

    Regret is nonincreasing because each prefix contains all preceding queries
    and the selected beam is the measured maximum. This property is essential.
    """
    if np.any(np.diff(paths.prefix_regret, axis=1) > 1e-7):
        raise ValueError("Critical calibration requires nonincreasing prefix regret")
    thresholds = prefix_thresholds(paths, delta)
    bad = paths.prefix_regret > float(delta) + 1e-7
    return np.where(bad, thresholds, -np.inf).max(axis=1)


def simultaneous_path_scores(paths, powers):
    """Reference residual scores cover every hidden beam at every path prefix."""
    normalize_scales(paths)
    n, b = powers.shape
    out = np.full(n, -np.inf)
    row = np.arange(n)
    for k in range(b - 1):
        best = paths.prefix_choice[:, k]
        actual = powers - powers[row, best, None]
        hidden = np.isfinite(paths.prefix_excess_mean[:, k])
        score = np.full((n, b), -np.inf)
        np.divide(actual - paths.prefix_excess_mean[:, k], paths.prefix_excess_sd[:, k],
                  out=score, where=hidden)
        out = np.maximum(out, score.max(axis=1))
    return out


def rank_threshold(scores, alpha, correction=True):
    """One-sided upper rank threshold; ties guarded, domain q>=0.

    Strict q>critical score is necessary because the stopping predicate uses
    <=. The small finite numerical guard is not a statistical adjustment.
    """
    score = np.asarray(scores, dtype=float)
    if len(score) == 0 or np.isnan(score).any() or not 0 < alpha < 1:
        raise ValueError("Invalid calibration scores or target")
    k = math.ceil((len(score) + (1 if correction else 0)) * (1 - alpha))
    if k > len(score):
        return np.inf
    q = float(np.partition(score, k - 1)[k - 1])
    if np.isneginf(q):
        return 0.0
    if np.isposinf(q):
        return np.inf
    return max(0.0, q + max(1e-9, abs(q) * 1e-12))


def calibrated_threshold(paths, data, delta=3., alpha=.05, mode="critical"):
    if mode == "critical":
        scores = critical_scores(paths, delta)
        return rank_threshold(scores, alpha), scores
    if mode == "path_residual":
        scores = simultaneous_path_scores(paths, data["powers"])
        return rank_threshold(scores, alpha), scores
    if mode == "worst_day_critical":
        scores = critical_scores(paths, delta)
        qs = [rank_threshold(scores[data["date"] == d], alpha) for d in np.unique(data["date"])]
        return max(qs), scores
    raise ValueError(mode)


def assert_score_identity(paths, delta=3., thresholds=(0., .25, .75, 1., 1.5, 2., 3., 4.)):
    scores = critical_scores(paths, delta)
    comparisons = 0
    for q in thresholds:
        result = evaluate_paths(paths, delta, q)
        actual = result["regret_db"] > delta + 1e-7
        expected = q <= scores
        close = np.isfinite(scores) & (np.abs(scores - q) < 1e-8)
        if np.any(actual[~close] != expected[~close]):
            raise AssertionError("Critical-score failure equivalence failed")
        comparisons += int((~close).sum())
    return {"comparisons": comparisons, "identity_passed": True}

