"""Paid arbitrary-codebook replay with a capped adaptive path and full fallback.

This module is separate from the sealed stage2 implementation. It preserves
its conditional Gaussian formulas and calibration convention, while allowing
more beams and a final paid jump from the adaptive budget to a complete scan.
No function loads a dataset. Powers must already be in a consistent additive
unit such as dB; converting an external dataset's units is the caller's job.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import math
from typing import Mapping

import numpy as np

SCALE_FLOOR = 1e-6
VARIANCE_TARGET_FLOOR = 1e-10
VIOLATION_TOLERANCE = 1e-7


def _powers(data):
    power = np.asarray(data["powers"] if isinstance(data, Mapping) else data, dtype=float)
    if power.ndim != 2 or len(power) == 0 or power.shape[1] < 2:
        raise ValueError("Expected a nonempty complete array with shape (N,B), B>=2.")
    if not np.isfinite(power).all():
        raise ValueError("Complete replay powers must be finite; no missing-value imputation.")
    return power


def _metadata(data, n):
    out = {}
    if isinstance(data, Mapping):
        for key in ("date", "cell", "cell_id", "measurement_id", "row_id", "session"):
            if key in data:
                value = np.asarray(data[key])
                if value.ndim != 1 or len(value) != n:
                    raise ValueError(f"Metadata {key} must have one value per record.")
                out[key] = value.copy()
    return out


def _mask_indices(mask, b):
    mask = int(mask)
    if mask <= 0 or mask >= 1 << b:
        raise ValueError("Mask must be nonempty and contain only available beams.")
    selected = np.asarray([i for i in range(b) if mask & (1 << i)], dtype=int)
    hidden = np.asarray([i for i in range(b) if not mask & (1 << i)], dtype=int)
    return selected, hidden


@dataclass
class GaussianPowerModel:
    mean: np.ndarray
    covariance: np.ndarray
    relative: bool
    rank: np.ndarray
    anchor: int | None = None
    shrinkage: float | None = None
    max_cache_entries: int = 256
    cache: OrderedDict = field(default_factory=OrderedDict, repr=False)

    def __post_init__(self):
        self.mean = np.asarray(self.mean, dtype=float).copy()
        self.covariance = np.asarray(self.covariance, dtype=float).copy()
        self.rank = np.asarray(self.rank, dtype=int).copy()
        self.n_beams = len(self.mean)
        b = self.n_beams
        if b < 2 or self.covariance.shape != (b, b):
            raise ValueError("Incompatible Gaussian dimensions.")
        if sorted(self.rank.tolist()) != list(range(b)):
            raise ValueError("rank must be a permutation of beam indices.")
        if not np.isfinite(self.mean).all() or not np.isfinite(self.covariance).all():
            raise ValueError("Nonfinite model parameters.")
        if not np.allclose(self.covariance, self.covariance.T, atol=1e-9):
            raise ValueError("Covariance must be symmetric.")
        self.anchor = int(self.rank[0]) if self.anchor is None else int(self.anchor)
        if not 0 <= self.anchor < b or self.max_cache_entries < 0:
            raise ValueError("Invalid anchor or cache size.")
        self.cache = OrderedDict(self.cache)

    def parameters_for_mask(self, mask):
        mask = int(mask)
        if mask in self.cache:
            self.cache.move_to_end(mask)
            return self.cache[mask]
        b = self.n_beams
        selected, hidden = _mask_indices(mask, b)
        if self.relative:
            anchor = self.anchor if self.anchor in selected else int(selected[0])
            others = selected[selected != anchor]
            design = np.zeros((len(others), b))
            if len(others):
                design[np.arange(len(others)), others] = 1.
                design[:, anchor] = -1.
        else:
            anchor, others = -1, selected
            design = np.eye(b)[selected]
        if len(design):
            gram = design @ self.covariance @ design.T
            gain = np.linalg.solve(gram, design @ self.covariance).T
            covariance = self.covariance - gain @ design @ self.covariance
        else:
            gain = np.zeros((b, 0))
            covariance = self.covariance.copy()
        covariance = (covariance + covariance.T) / 2.
        params = selected, hidden, anchor, others, design, gain, covariance
        if self.max_cache_entries:
            self.cache[mask] = params
            while len(self.cache) > self.max_cache_entries:
                self.cache.popitem(last=False)
        return params

    def conditional(self, mask, observed):
        observed = np.asarray(observed, dtype=float)
        one = observed.ndim == 1
        rows = observed[None, :] if one else observed
        if rows.ndim != 2 or rows.shape[1] != self.n_beams:
            raise ValueError("Observed values must have shape (B,) or (N,B).")
        selected, hidden, anchor, others, design, gain, covariance = self.parameters_for_mask(mask)
        if not np.isfinite(rows[:, selected]).all():
            raise ValueError("A paid observation is missing.")
        if len(hidden) and not np.isnan(rows[:, hidden]).all():
            raise ValueError("Every unqueried value must be hidden with NaN.")
        values = rows[:, others] - rows[:, anchor, None] if self.relative else rows[:, selected]
        mean = self.mean[None, :] + (values - self.mean @ design.T) @ gain.T
        return (mean[0] if one else mean), covariance.copy()


def fit_gaussian(training_data, relative=True, shrinkage=.1, anchor=None,
                 max_cache_entries=256):
    """Fit only the explicitly supplied training matrix; support arbitrary B."""
    power = _powers(training_data)
    if len(power) < 2 or not 0 < shrinkage <= 1:
        raise ValueError("At least two training rows and 0<shrinkage<=1 are required.")
    b = power.shape[1]
    if relative:
        values = power - power.mean(axis=1, keepdims=True)
        projection, dimension = np.eye(b) - np.ones((b, b)) / b, b - 1
    else:
        values = power
        projection, dimension = np.eye(b), b
    empirical = np.cov(values, rowvar=False, ddof=1)
    scale = max(float(np.trace(empirical) / dimension), VARIANCE_TARGET_FLOOR)
    covariance = (1 - shrinkage) * empirical + shrinkage * scale * projection
    rank = np.argsort(-power.mean(axis=0), kind="stable")
    return GaussianPowerModel(values.mean(axis=0), covariance, bool(relative), rank,
                              anchor=anchor, shrinkage=float(shrinkage),
                              max_cache_entries=max_cache_entries)


def _conditional_excess(model, mask, observed):
    n, b = observed.shape
    selected, hidden = _mask_indices(mask, b)
    best = selected[np.argmax(observed[:, selected], axis=1)]
    if not len(hidden):
        return best, hidden, np.empty((n, 0)), np.empty((n, 0))
    mean, raw_cov = model.conditional(int(mask), observed)
    mean, raw_cov = np.asarray(mean, dtype=float), np.asarray(raw_cov, dtype=float)
    if mean.shape != (n, b):
        raise ValueError("conditional mean must have shape (N,B).")
    if raw_cov.shape == (b, b):
        covariance = np.broadcast_to(raw_cov, (n, b, b))
    elif raw_cov.shape == (n, b, b):
        covariance = raw_cov
    else:
        raise ValueError("conditional covariance must have shape (B,B) or (N,B,B).")
    if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
        raise ValueError("Nonfinite conditional moments.")
    rows = np.arange(n)
    diagonal = np.diagonal(covariance, axis1=1, axis2=2)
    if model.relative:
        excess = mean[:, hidden] - mean[rows, best, None]
        variance = (diagonal[:, hidden] + diagonal[rows, best, None]
                    - 2 * covariance[rows[:, None], best[:, None], hidden[None, :]])
    else:
        excess = mean[:, hidden] - observed[rows, best, None]
        variance = diagonal[:, hidden]
    if np.min(variance) < -1e-7:
        raise ValueError("Materially negative excess-power variance.")
    return best, hidden, excess, np.sqrt(np.maximum(variance, 0.))


@dataclass
class PathTrace:
    """K stopping prefixes; query_order always contains the complete B-beam order.

    For budget m<B, K=m+1 and prefix_cost=[1,...,m,B]. Only the final
    prefix exposes the remaining B-m powers together. Masks use Python ints
    in object arrays, so bit 63 and codebooks beyond 64 beams do not overflow.
    """
    query_order: np.ndarray
    prefix_choice: np.ndarray
    prefix_masks: np.ndarray
    prefix_excess_mean: np.ndarray
    prefix_excess_sd: np.ndarray
    prefix_regret: np.ndarray
    prefix_cost: np.ndarray
    metadata: dict
    acquisition: str
    acquisition_beta: float
    max_adaptive_queries: int

    @property
    def n_beams(self):
        return self.query_order.shape[1]

    @property
    def n_rows(self):
        return self.query_order.shape[0]

    @property
    def n_prefixes(self):
        return self.prefix_choice.shape[1]


def generate_paths(data, model, acquisition="ucb", beta=1., max_adaptive_queries=16):
    """Generate a fixed causal path, then one explicitly paid complete fallback.

    The stopping multiplier is deliberately absent from this API. After m
    scalar adaptive queries, a policy either stops at cost m or falls back to
    all B queries. No stop at m+1,...,B-1 is available in that fallback.
    """
    power = _powers(data)
    n, b = power.shape
    if int(model.n_beams) != b:
        raise ValueError("Model and power dimensions differ.")
    if acquisition not in ("ucb", "fixedrank"):
        raise ValueError("Supported acquisitions are ucb and fixedrank.")
    if not np.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative.")
    if (isinstance(max_adaptive_queries, (bool, np.bool_))
            or int(max_adaptive_queries) != max_adaptive_queries or max_adaptive_queries < 1):
        raise ValueError("max_adaptive_queries must be a positive integer.")
    adaptive = min(int(max_adaptive_queries), b)
    has_fallback = adaptive < b
    kmax = adaptive + int(has_fallback)
    costs = np.arange(1, adaptive + 1, dtype=int)
    if has_fallback:
        costs = np.r_[costs, b]
    rank = np.asarray(model.rank, dtype=int)
    if sorted(rank.tolist()) != list(range(b)):
        raise ValueError("Model rank must be a beam permutation.")
    anchor = int(model.anchor)
    if not 0 <= anchor < b:
        raise ValueError("Invalid model anchor.")
    order = np.full((n, b), -1, dtype=int)
    choices = np.full((n, kmax), -1, dtype=int)
    prefix_masks = np.zeros((n, kmax), dtype=object)
    means = np.full((n, kmax, b), -np.inf)
    scales = np.zeros((n, kmax, b))
    chosen_power = np.full((n, kmax), np.nan)
    revealed = np.full((n, b), np.nan)
    masks = np.zeros(n, dtype=object)
    rows_all = np.arange(n)
    next_beams = np.full(n, anchor, dtype=int)
    for depth in range(adaptive):
        if not np.isnan(revealed[rows_all, next_beams]).all():
            raise AssertionError("Attempted to acquire a beam twice.")
        # This is the sole scalar revelation before the explicit full fallback.
        revealed[rows_all, next_beams] = power[rows_all, next_beams]
        order[:, depth] = next_beams
        masks |= np.asarray([1 << int(beam) for beam in next_beams], dtype=object)
        prefix_masks[:, depth] = masks
        proposed = np.full(n, -1, dtype=int)
        for mask in np.unique(masks):
            rows = np.flatnonzero(masks == mask)
            best, hidden, excess, sd = _conditional_excess(model, int(mask), revealed[rows])
            choices[rows, depth] = best
            chosen_power[rows, depth] = revealed[rows, best]
            if not len(hidden):
                continue
            means[np.ix_(rows, [depth], hidden)] = excess[:, None, :]
            scales[np.ix_(rows, [depth], hidden)] = sd[:, None, :]
            if depth + 1 < adaptive:
                if acquisition == "fixedrank":
                    next_one = next(int(candidate) for candidate in rank if candidate in hidden)
                    proposed[rows] = next_one
                else:
                    proposed[rows] = hidden[np.argmax(excess + float(beta) * sd, axis=1)]
        next_beams = proposed
    if has_fallback:
        # Remaining indices are recorded in fixed training-rank order. They
        # form one complete fallback, with no intermediate stopping decision.
        for row in range(n):
            order[row, adaptive:] = [int(beam) for beam in rank if not int(masks[row]) & (1 << int(beam))]
        revealed[:, :] = power
        choices[:, -1] = np.argmax(revealed, axis=1)
        chosen_power[:, -1] = revealed[rows_all, choices[:, -1]]
        prefix_masks[:, -1] = (1 << b) - 1
    if not np.all(np.sort(order, axis=1) == np.arange(b)[None, :]):
        raise AssertionError("The recorded complete order must acquire each beam once.")
    if not np.all(order[:, 0] == anchor):
        raise AssertionError("The initial paid query differs from the declared anchor.")
    # Full-vector maxima are evaluation labels, accessed after paths are fixed.
    regrets = np.maximum(power.max(axis=1, keepdims=True) - chosen_power, 0.)
    if not np.all(regrets[:, -1] == 0.):
        raise AssertionError("Complete acquisition must have zero regret.")
    return PathTrace(order, choices, prefix_masks, means, scales, regrets, costs,
                     _metadata(data, n), acquisition, float(beta), adaptive)


def normalize_scales(paths):
    hidden = np.isfinite(paths.prefix_excess_mean)
    paths.prefix_excess_sd[hidden] = np.maximum(paths.prefix_excess_sd[hidden], SCALE_FLOOR)
    return paths


def prefix_thresholds(paths, delta):
    normalize_scales(paths)
    hidden = np.isfinite(paths.prefix_excess_mean)
    thresholds = np.full_like(paths.prefix_excess_mean, np.inf)
    np.divide(float(delta) - paths.prefix_excess_mean, paths.prefix_excess_sd,
              out=thresholds, where=hidden)
    return thresholds.min(axis=2)


def critical_scores(paths, delta=3.):
    if np.any(np.diff(paths.prefix_regret, axis=1) > VIOLATION_TOLERANCE):
        raise ValueError("Critical calibration requires nonincreasing regret.")
    bad = paths.prefix_regret > float(delta) + VIOLATION_TOLERANCE
    return np.where(bad, prefix_thresholds(paths, delta), -np.inf).max(axis=1)


def simultaneous_path_scores(paths, data):
    power = _powers(data)
    if power.shape != (paths.n_rows, paths.n_beams):
        raise ValueError("Score powers must match the fixed path records.")
    normalize_scales(paths)
    scores = np.full(paths.n_rows, -np.inf)
    rows = np.arange(paths.n_rows)
    for prefix in range(paths.n_prefixes - 1):
        best = paths.prefix_choice[:, prefix]
        actual = power - power[rows, best, None]
        hidden = np.isfinite(paths.prefix_excess_mean[:, prefix])
        residual = np.full_like(power, -np.inf)
        np.divide(actual - paths.prefix_excess_mean[:, prefix],
                  paths.prefix_excess_sd[:, prefix], out=residual, where=hidden)
        scores = np.maximum(scores, residual.max(axis=1))
    return scores


def rank_threshold(scores, alpha=.05, correction=True):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(scores) == 0 or np.isnan(scores).any() or not 0 < alpha < 1:
        raise ValueError("Invalid calibration scores or target.")
    rank = math.ceil((len(scores) + (1 if correction else 0)) * (1 - alpha))
    if rank > len(scores):
        return np.inf
    q = float(np.partition(scores, rank - 1)[rank - 1])
    if np.isneginf(q):
        return 0.
    if np.isposinf(q):
        return np.inf
    return max(0., q + max(1e-9, abs(q) * 1e-12))


def calibrated_threshold(paths, data, delta=3., alpha=.05, mode="critical"):
    if mode == "critical":
        scores = critical_scores(paths, delta)
    elif mode == "path_residual":
        scores = simultaneous_path_scores(paths, data)
    else:
        raise ValueError("mode must be critical or path_residual.")
    return rank_threshold(scores, alpha), scores


def evaluate_paths(paths, delta=3., q_stop=1.):
    if not np.isfinite(delta) or delta < 0 or np.isnan(q_stop) or q_stop < 0:
        raise ValueError("delta must be finite/nonnegative and q_stop nonnegative.")
    normalize_scales(paths)
    if np.isposinf(q_stop):
        depth = np.full(paths.n_rows, paths.n_prefixes - 1, dtype=int)
    else:
        upper = paths.prefix_excess_mean + float(q_stop) * paths.prefix_excess_sd
        passed = upper.max(axis=2) <= delta
        if not passed[:, -1].all():
            raise AssertionError("Full acquisition must always terminate.")
        depth = np.argmax(passed, axis=1)
    rows = np.arange(paths.n_rows)
    cost = paths.prefix_cost[depth]
    chosen = paths.prefix_choice[rows, depth]
    masks = paths.prefix_masks[rows, depth]
    if not all(int(mask) & (1 << int(beam)) for mask, beam in zip(masks, chosen)):
        raise AssertionError("A returned beam was not measured.")
    if not ((cost >= 1) & (cost <= paths.n_beams)).all():
        raise AssertionError("Invalid paid cost.")
    order = paths.query_order.copy()
    order[np.arange(paths.n_beams)[None, :] >= cost[:, None]] = -1
    return {"chosen": chosen, "cost": cost, "query_order": order,
            "queried_mask": masks, "prefix_index": depth,
            "regret_db": paths.prefix_regret[rows, depth].copy(),
            "n_beams": paths.n_beams, "delta": float(delta), "q_stop": float(q_stop),
            "metadata": paths.metadata}


def metric_values(result, delta=None):
    regret, cost = np.asarray(result["regret_db"]), np.asarray(result["cost"])
    delta = float(result.get("delta", 3.) if delta is None else delta)
    b = int(result["n_beams"])
    failure = regret > delta + VIOLATION_TOLERANCE
    return {"n": len(regret), "mean_queries": float(cost.mean()),
            "query_fraction": float(cost.mean() / b),
            "measurement_saving_fraction": float(1 - cost.mean() / b),
            "violation_rate": float(failure.mean()), "violation_count": int(failure.sum()),
            "mean_regret_db": float(regret.mean()), "p95_regret_db": float(np.quantile(regret, .95)),
            "max_regret_db": float(regret.max()),
            "top1_power_match_fraction": float((regret <= 1e-9).mean())}


def slice_trace(paths, rows):
    """Take a row slice/index array, preserving the shared prefix-cost vector."""
    return PathTrace(paths.query_order[rows], paths.prefix_choice[rows],
                     paths.prefix_masks[rows], paths.prefix_excess_mean[rows],
                     paths.prefix_excess_sd[rows], paths.prefix_regret[rows],
                     paths.prefix_cost.copy(), {k: v[rows] for k, v in paths.metadata.items()},
                     paths.acquisition, paths.acquisition_beta, paths.max_adaptive_queries)
