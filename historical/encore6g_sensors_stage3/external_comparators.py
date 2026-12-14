"""Matched one-shot, static-rank and fixed-budget measurement comparators.

All powers supplied here must already use additive units such as dB.
This module never opens a dataset. A complete vector supplies evaluation
labels only; the batch predictor receives just its paid initial observations.
Masks use Python integers, including for a 64-beam complete mask.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np

from generalized_replay import (
    SCALE_FLOOR, VIOLATION_TOLERANCE, _conditional_excess, _metadata, _powers,
)


def _check_delta(delta):
    delta = float(delta)
    if not np.isfinite(delta) or delta < 0:
        raise ValueError("delta must be finite and nonnegative.")
    return delta


def _integer(value, name, lower=1, upper=None):
    if (isinstance(value, (bool, np.bool_)) or not np.isscalar(value)
            or not np.isfinite(value) or int(value) != value):
        raise ValueError(f"{name} must be an integer.")
    value = int(value)
    if value < lower or (upper is not None and value > upper):
        raise ValueError(f"{name} is outside its allowed range.")
    return value


def _rank(rank, b):
    raw = np.asarray(rank)
    if raw.ndim != 1 or len(raw) != b:
        raise ValueError("rank must contain exactly one entry per beam.")
    if not np.issubdtype(raw.dtype, np.integer):
        if not np.issubdtype(raw.dtype, np.number) or not np.isfinite(raw).all():
            raise ValueError("rank must contain finite integer beam indices.")
        if not np.equal(raw, np.floor(raw)).all():
            raise ValueError("rank contains noninteger entries.")
    rank = raw.astype(int, copy=True)
    if not np.array_equal(np.sort(rank), np.arange(b)):
        raise ValueError("rank must be a permutation of the beam indices.")
    return rank


def _copy_metadata(data, n):
    metadata = _metadata(data, n)
    if isinstance(data, Mapping):
        for key in ("sequence_id", "sequence_ids", "sequence", "seq_index"):
            if key in data:
                values = np.asarray(data[key])
                if values.ndim != 1 or len(values) != n:
                    raise ValueError(f"Metadata {key} must have one value per record.")
                metadata[key] = values.copy()
    return metadata


@dataclass
class BatchTrace:
    initial_beams: np.ndarray
    initial_mask: int
    initial_choice: np.ndarray
    initial_best_power: np.ndarray
    hidden: np.ndarray
    excess_mean: np.ndarray
    excess_sd: np.ndarray
    rank: np.ndarray
    _evaluation_powers: np.ndarray
    metadata: dict

    @property
    def n_rows(self):
        return self._evaluation_powers.shape[0]

    @property
    def n_beams(self):
        return self._evaluation_powers.shape[1]

    @property
    def initial_count(self):
        return len(self.initial_beams)


def batch_predictions(data, model, initial_count=2):
    """Condition once on the initial paid training-ranked probes.

    There are no posterior updates while the resulting batch is acquired.
    Complete powers retained in the trace are only for offline evaluation.
    """
    power = _powers(data)
    n, b = power.shape
    if int(model.n_beams) != b:
        raise ValueError("Model and power dimensions differ.")
    m = _integer(initial_count, "initial_count", upper=b)
    rank = _rank(model.rank, b)
    initial = rank[:m].copy()
    initial_mask = sum(1 << int(beam) for beam in initial)
    observed = np.full((n, b), np.nan)
    observed[:, initial] = power[:, initial]
    choice, hidden, mean, sd = _conditional_excess(model, initial_mask, observed)
    if not np.isfinite(mean).all() or not np.isfinite(sd).all() or (sd < 0).any():
        raise ValueError("Batch moments must be finite, with nonnegative scales.")
    return BatchTrace(
        initial, initial_mask, choice.copy(), observed[np.arange(n), choice].copy(),
        hidden.copy(), mean.copy(), np.maximum(sd, SCALE_FLOOR), rank,
        power.copy(), _copy_metadata(data, n),
    )


def _batch_thresholds(trace, delta):
    delta = _check_delta(delta)
    if trace.excess_mean.shape != (trace.n_rows, len(trace.hidden)):
        raise ValueError("Invalid batch moment shape.")
    if trace.excess_sd.shape != trace.excess_mean.shape:
        raise ValueError("Invalid batch scale shape.")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        threshold = (delta - trace.excess_mean) / np.maximum(trace.excess_sd, SCALE_FLOOR)
    if not np.isfinite(threshold).all():
        raise ValueError("Nonfinite inverse batch thresholds.")
    return threshold


def evaluate_batch(trace, delta=3., q=1.):
    """Query the entire predetermined batch and return its strongest paid beam.

    Inclusion uses the inverse inequality q > (delta-mu)/sd. This is
    algebraically mu+q*sd>delta and keeps exact threshold ties consistent
    with batch_critical_scores: failure iff q <= critical score.
    """
    delta = _check_delta(delta)
    q = float(q)
    if np.isnan(q) or q < 0:
        raise ValueError("q must be nonnegative.")
    threshold = _batch_thresholds(trace, delta)
    n, b = trace.n_rows, trace.n_beams
    queried = np.zeros((n, b), dtype=bool)
    queried[:, trace.initial_beams] = True
    queried[:, trace.hidden] = True if np.isposinf(q) else q > threshold
    cost = queried.sum(axis=1).astype(int)
    choice = np.argmax(np.where(queried, trace._evaluation_powers, -np.inf), axis=1)
    masks = np.asarray([
        sum(1 << int(beam) for beam in np.flatnonzero(row)) for row in queried
    ], dtype=object)
    order = np.full((n, b), -1, dtype=int)
    # A batch has no observed-value-dependent within-batch ordering.
    for row in range(n):
        paid = trace.rank[queried[row, trace.rank]]
        order[row, :len(paid)] = paid
    rows = np.arange(n)
    regret = np.maximum(trace._evaluation_powers.max(axis=1)
                        - trace._evaluation_powers[rows, choice], 0.)
    return {
        "chosen": choice, "cost": cost, "query_order": order,
        "queried_mask": masks, "regret_db": regret, "n_beams": b,
        "delta": delta, "q_stop": q, "metadata": trace.metadata,
        "initial_count": trace.initial_count,
    }


def batch_critical_scores(trace, delta=3.):
    """Exact final-regret failure threshold for a single conditional batch.

    If initialization is acceptable, the score is -infinity. Otherwise,
    one acceptable hidden beam suffices, so the score is the MINIMUM
    inverse threshold among acceptable hidden beams. Equality fails because
    batch inclusion is strict. The same evaluation tolerance is used here.
    """
    delta = _check_delta(delta)
    threshold = _batch_thresholds(trace, delta)
    best = trace._evaluation_powers.max(axis=1)
    initial_bad = best - trace.initial_best_power > delta + VIOLATION_TOLERANCE
    scores = np.full(trace.n_rows, -np.inf)
    if not initial_bad.any():
        return scores
    good_hidden = (best[:, None] - trace._evaluation_powers[:, trace.hidden]
                   <= delta + VIOLATION_TOLERANCE)
    if not good_hidden[initial_bad].any(axis=1).all():
        raise AssertionError("A bad initialization must leave an acceptable hidden beam.")
    scores[initial_bad] = np.where(good_hidden[initial_bad],
                                   threshold[initial_bad], np.inf).min(axis=1)
    return scores


@dataclass
class RankTrace:
    """All static prefixes without allocating unused N-by-B-by-B moments."""
    query_order: np.ndarray
    prefix_choice: np.ndarray
    prefix_masks: np.ndarray
    prefix_regret: np.ndarray
    prefix_cost: np.ndarray
    metadata: dict
    acquisition: str = "static_rank"

    @property
    def n_beams(self):
        return self.query_order.shape[1]

    @property
    def n_rows(self):
        return self.query_order.shape[0]

    @property
    def n_prefixes(self):
        return self.prefix_choice.shape[1]


def rank_trace(powers, rank):
    """Build complete static prefixes; accepts a power array or data mapping."""
    power = _powers(powers)
    n, b = power.shape
    rank = _rank(rank, b)
    order = np.broadcast_to(rank, (n, b)).copy()
    choices = np.empty((n, b), dtype=int)
    masks = np.empty((n, b), dtype=object)
    best_power = np.full(n, -np.inf)
    best_beam = np.full(n, -1, dtype=int)
    measured_max = np.empty((n, b))
    mask = 0
    for depth, beam in enumerate(rank):
        # Match np.argmax over ascending beam indices for exact power ties.
        improves = ((power[:, beam] > best_power)
                    | ((power[:, beam] == best_power) & (beam < best_beam)))
        best_beam[improves] = int(beam)
        best_power[improves] = power[improves, beam]
        mask |= 1 << int(beam)
        choices[:, depth] = best_beam
        masks[:, depth] = mask
        measured_max[:, depth] = best_power
    regret = np.maximum(power.max(axis=1, keepdims=True) - measured_max, 0.)
    return RankTrace(order, choices, masks, regret, np.arange(1, b + 1),
                     _copy_metadata(powers, n))


def train_greedy_coverage_rank(powers, delta):
    """Fit a static beam order to the explicitly supplied TRAINING powers.

    Select maximum newly covered training rows within delta of their best.
    Ties use lower mean regret of the proposed complete prefix, then lower
    beam index. This rule continues unchanged after every row is covered.
    """
    power = _powers(powers)
    delta = _check_delta(delta)
    n, b = power.shape
    oracle = power.max(axis=1)
    acceptable = oracle[:, None] - power <= delta + VIOLATION_TOLERANCE
    covered = np.zeros(n, dtype=bool)
    best = np.full(n, -np.inf)
    remaining = list(range(b))
    chosen = []
    while remaining:
        candidates = np.asarray(remaining, dtype=int)
        new_coverage = (acceptable[:, candidates] & ~covered[:, None]).sum(axis=0)
        proposed = np.maximum(best[:, None], power[:, candidates])
        proposed_mean_regret = (oracle[:, None] - proposed).mean(axis=0)
        priority = np.lexsort((candidates, proposed_mean_regret, -new_coverage))
        beam = int(candidates[priority[0]])
        chosen.append(beam)
        remaining.remove(beam)
        covered |= acceptable[:, beam]
        best = np.maximum(best, power[:, beam])
    return np.asarray(chosen, dtype=int)


def fixed_budget_result(path, k, delta=3.):
    """Evaluate an existing permitted prefix at exactly k paid observations.

    For a capped adaptive trace, 17 is invalid if allowed costs are
    1,...,16,64. Requesting 64 selects its explicitly charged full fallback.
    """
    k = _integer(k, "k", upper=path.n_beams)
    delta = _check_delta(delta)
    costs = np.asarray(path.prefix_cost)
    matches = np.flatnonzero(costs == k)
    if costs.ndim != 1 or len(matches) != 1:
        raise ValueError("k must equal one unique permitted prefix_cost.")
    depth = int(matches[0])
    n, b = path.n_rows, path.n_beams
    chosen = path.prefix_choice[:, depth].copy()
    masks = path.prefix_masks[:, depth].copy()
    if not all(int(mask).bit_count() == k for mask in masks):
        raise AssertionError("The prefix mask count differs from the paid budget.")
    if not all(int(mask) & (1 << int(beam)) for mask, beam in zip(masks, chosen)):
        raise AssertionError("A returned beam was not paid for.")
    order = path.query_order.copy()
    order[:, k:] = -1
    return {
        "chosen": chosen, "cost": np.full(n, k, dtype=int), "query_order": order,
        "queried_mask": masks, "prefix_index": np.full(n, depth, dtype=int),
        "regret_db": path.prefix_regret[:, depth].copy(), "n_beams": b,
        "delta": delta, "metadata": path.metadata, "fixed_k": k,
    }


def group_max_scores(row_scores, sequence_ids):
    """Return one maximum score per sequence in np.unique sequence order.

    Infinite scores are allowed; NaNs and missing sequence IDs are not.
    This groups calibration losses and makes no exchangeability assertion.
    """
    scores = np.asarray(row_scores, dtype=float)
    ids = np.asarray(sequence_ids)
    if (scores.ndim != 1 or ids.ndim != 1 or len(scores) == 0
            or len(ids) != len(scores) or np.isnan(scores).any()):
        raise ValueError("Scores and sequence IDs must be aligned nonempty vectors.")
    if np.issubdtype(ids.dtype, np.number):
        if not np.isfinite(ids).all():
            raise ValueError("Sequence IDs must be nonmissing.")
    elif any(value is None or (isinstance(value, (float, np.floating))
                               and not np.isfinite(value)) for value in ids):
        raise ValueError("Sequence IDs must be nonmissing.")
    unique, inverse = np.unique(ids, return_inverse=True)
    maxima = np.full(len(unique), -np.inf)
    np.maximum.at(maxima, inverse, scores)
    return maxima


def rank_budget(sufficient_costs_per_sequence, alpha, B):
    """Corrected rank of sequence-level sufficient costs; equality is valid.

    The j-th order statistic is itself the budget, not one above it, since
    failure is budget < required_cost. A rank beyond n returns known full
    acquisition B rather than an unavailable or falsely cheap budget.
    """
    b = _integer(B, "B")
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one.")
    costs = np.asarray(sufficient_costs_per_sequence, dtype=float)
    if (costs.ndim != 1 or len(costs) == 0 or not np.isfinite(costs).all()
            or not np.equal(costs, np.floor(costs)).all()
            or (costs < 1).any() or (costs > b).any()):
        raise ValueError("Sufficient costs must be finite integers between 1 and B.")
    rank = math.ceil((len(costs) + 1) * (1 - alpha))
    return b if rank > len(costs) else int(np.partition(costs, rank - 1)[rank - 1])
