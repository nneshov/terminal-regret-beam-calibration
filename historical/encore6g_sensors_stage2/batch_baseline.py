"""One-shot calibrated candidate-set adapter with fully paid scalar queries.

This is NOT an exact reproduction of SCAN-BEST: it uses the same fitted power
models and initial paid observations as this study, rather than a sub-6 GHz
channel estimate. Conditional excess moments are calculated once. The selected
batch is fixed before any of its powers are revealed; no posterior update or
early exit occurs within that batch.

The predictor receives only a masked array. Complete powers retained in the
trace are used exclusively for offline calibration labels and replay outcomes.
No function in this module reads a dataset or fits a model.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np

from benchmark.primitives import (
    _conditional_excess, _metadata, _powers, VIOLATION_TOLERANCE,
)
from calibration import SCALE_FLOOR, rank_threshold


@dataclass
class BatchTrace:
    initial_count: int
    rank: np.ndarray
    initial_indices: np.ndarray
    hidden_indices: np.ndarray
    initial_observed: np.ndarray
    initial_choice: np.ndarray
    excess_mean: np.ndarray
    excess_sd: np.ndarray
    metadata: dict
    _evaluation_powers: np.ndarray

    @property
    def n_rows(self):
        return self.initial_observed.shape[0]

    @property
    def n_beams(self):
        return self.initial_observed.shape[1]


def batch_predictions(data, model, initial_count=1):
    """Pay rank[:initial_count] and compute conditional excess moments once.

    Remaining powers are hidden with NaN at the sole model call. Keeping an
    oracle array in the returned offline trace does not make it a model input.
    """
    power = _powers(data)
    n, b = power.shape
    if (not isinstance(initial_count, (int, np.integer))
            or isinstance(initial_count, bool) or not 1 <= initial_count < b):
        raise ValueError("initial_count must be an integer from one to B-1")
    rank = np.asarray(model.rank, dtype=int)
    if getattr(model, "n_beams", b) != b or sorted(rank.tolist()) != list(range(b)):
        raise ValueError("The model and replay beam universe must agree")
    initial = rank[:initial_count].copy()
    mask = sum(1 << int(beam) for beam in initial)
    observed = np.full((n, b), np.nan)
    observed[:, initial] = power[:, initial]
    best, hidden, mean, sd = _conditional_excess(model, mask, observed)
    # Identical positive scales must be used for calibration and deployment.
    sd = np.maximum(sd, SCALE_FLOOR)
    return BatchTrace(
        initial_count=int(initial_count), rank=rank.copy(),
        initial_indices=initial, hidden_indices=hidden.copy(),
        initial_observed=observed, initial_choice=best.copy(),
        excess_mean=mean.copy(), excess_sd=sd.copy(),
        metadata=_metadata(data, n), _evaluation_powers=power.copy(),
    )


def _check_delta(delta):
    if not np.isfinite(delta) or delta < 0:
        raise ValueError("delta must be finite and nonnegative")
    return float(delta)


def batch_thresholds(trace, delta):
    """Per-hidden-beam threshold, using only the already paid observations."""
    delta = _check_delta(delta)
    if not np.isfinite(trace.excess_mean).all() or not np.isfinite(trace.excess_sd).all():
        raise ValueError("Nonfinite conditional excess moments")
    if np.any(trace.excess_sd < SCALE_FLOOR):
        raise ValueError("Scale floor must be applied before score and replay")
    return (delta - trace.excess_mean) / trace.excess_sd


def batch_query_mask(trace, delta=3., q_stop=1.):
    """Choose the whole batch without inspecting any unmeasured true power.

    q > (delta-mu)/sd is algebraically mu+q*sd > delta. The inverse form
    specifies strict ties consistently with the critical-score calculation,
    avoiding a floating-point divide/multiply round trip at the boundary.
    """
    delta = _check_delta(delta)
    if np.isnan(q_stop) or q_stop < 0:
        raise ValueError("q_stop must be nonnegative or +infinity")
    include = np.zeros((trace.n_rows, trace.n_beams), dtype=bool)
    include[:, trace.initial_indices] = True
    if np.isposinf(q_stop):
        include[:, trace.hidden_indices] = True
    else:
        include[:, trace.hidden_indices] = float(q_stop) > batch_thresholds(trace, delta)
    return include


def evaluate_batch(trace, delta=3., q_stop=1.):
    """Reveal the fixed batch, pay every entry, then choose its measured max."""
    include = batch_query_mask(trace, delta, q_stop)
    n, b = include.shape
    # Query-set decisions are complete before the oracle replay array is read.
    power = trace._evaluation_powers
    if power.shape != (n, b) or not np.isfinite(power).all():
        raise ValueError("Invalid complete replay powers")
    if not np.array_equal(power[:, trace.initial_indices],
                          trace.initial_observed[:, trace.initial_indices]):
        raise ValueError("Replay powers differ from the paid initial observations")
    revealed = np.where(include, power, -np.inf)
    chosen = np.argmax(revealed, axis=1)
    cost = include.sum(axis=1).astype(int)
    masks = np.sum(include.astype(np.uint16) * (1 << np.arange(b))[None, :],
                   axis=1).astype(np.uint16)
    # The initial probes come first; all batch probes then use fixed rank order.
    # This serialization records costs only and makes no feedback-round claim.
    ranked_include = include[:, trace.rank]
    position = np.cumsum(ranked_include, axis=1) - 1
    rows, rank_positions = np.nonzero(ranked_include)
    order = np.full((n, b), -1, dtype=int)
    order[rows, position[rows, rank_positions]] = trace.rank[rank_positions]
    if not np.all((masks & (1 << chosen)) != 0):
        raise AssertionError("An unpaid beam was selected")
    if not ((cost >= trace.initial_count) & (cost <= b)).all():
        raise AssertionError("Incorrect scalar-query accounting")
    regret = np.maximum(power.max(axis=1) - power[np.arange(n), chosen], 0.)
    return dict(chosen=chosen, cost=cost, query_order=order, queried_mask=masks,
                regret_db=regret, n_beams=b, delta=float(delta), q_stop=float(q_stop),
                initial_count=trace.initial_count, kind="batch", metadata=trace.metadata)


def batch_critical_scores(trace, delta=3.):
    """Exact offline failure threshold for the fixed one-shot candidate set.

    A row already acceptable after initialization has score -infinity.
    Otherwise at least one acceptable hidden beam must be included. Since beam
    b is included iff q > T_b, failure occurs iff q <= min_{acceptable b} T_b.
    Acceptability uses the same regret tolerance as benchmark.metric_values.
    """
    delta = _check_delta(delta)
    power = trace._evaluation_powers
    maximum = power.max(axis=1)
    initial_regret = maximum - power[np.arange(trace.n_rows), trace.initial_choice]
    bad_initial = initial_regret > delta + VIOLATION_TOLERANCE
    # Subtract first, matching regret-based metrics also at tolerance boundaries.
    acceptable_hidden = ((maximum[:, None] - power[:, trace.hidden_indices])
                         <= delta + VIOLATION_TOLERANCE)
    thresholds = batch_thresholds(trace, delta)
    scores = np.where(acceptable_hidden, thresholds, np.inf).min(axis=1)
    if np.any(bad_initial & ~np.isfinite(scores)):
        raise AssertionError("A bad initial set must have an acceptable hidden beam")
    return np.where(bad_initial, scores, -np.inf)


def calibrated_batch_threshold(trace, data=None, delta=3., alpha=.05, mode="critical"):
    scores = batch_critical_scores(trace, delta)
    if mode == "critical":
        return rank_threshold(scores, alpha), scores
    if mode == "worst_day_critical":
        metadata = trace.metadata if data is None else data
        if not isinstance(metadata, Mapping) or "date" not in metadata:
            raise ValueError("Worst-day calibration requires dates")
        dates = np.asarray(metadata["date"])
        if dates.shape != (trace.n_rows,):
            raise ValueError("Dates and trace rows must align")
        return max(rank_threshold(scores[dates == day], alpha)
                   for day in np.unique(dates)), scores
    raise ValueError(f"Unknown batch calibration mode: {mode}")


def assert_batch_score_identity(trace, delta=3., thresholds=None):
    scores = batch_critical_scores(trace, delta)
    if thresholds is None:
        thresholds = (0., .25, .75, 1., 1.5, 2., 3., 4., np.inf)
    comparisons = 0
    for q in thresholds:
        actual = evaluate_batch(trace, delta, q)["regret_db"] > delta + VIOLATION_TOLERANCE
        expected = float(q) <= scores
        if not np.array_equal(actual, expected):
            raise AssertionError(f"Batch critical-score identity failed at q={q}")
        comparisons += trace.n_rows
    return {"identity_passed": True, "comparisons": int(comparisons)}


def run_self_checks():
    """Synthetic checks only: no dataset reads, training or external access."""
    class AuditedModel:
        def __init__(self, b, relative=False, row_covariance=False):
            self.n_beams = b
            self.rank = np.roll(np.arange(b), 2)
            self.relative = relative
            self.row_covariance = row_covariance
            self.calls = 0

        def conditional(self, mask, observed):
            self.calls += 1
            paid = np.array([j for j in range(self.n_beams) if mask & (1 << j)])
            hidden = np.array([j for j in range(self.n_beams) if not mask & (1 << j)])
            if not np.isnan(observed[:, hidden]).all():
                raise AssertionError("Unpaid power exposed to predictor")
            if not np.isfinite(observed[:, paid]).all():
                raise AssertionError("Paid power missing")
            anchor = self.rank[0]
            offsets = np.linspace(-2., 7., self.n_beams)
            offsets[anchor] = 0.
            mean = np.broadcast_to(offsets, observed.shape).copy()
            if self.relative:
                mean[:, paid] = observed[:, paid] - observed[:, anchor, None]
            else:
                mean += observed[:, anchor, None]
                mean[:, paid] = observed[:, paid]
            variance = np.linspace(0., 4., self.n_beams)
            variance[paid] = 0.
            covariance = np.diag(variance)
            if self.row_covariance:
                covariance = np.broadcast_to(covariance,
                    (len(observed), self.n_beams, self.n_beams)).copy()
            return mean, covariance

    rng = np.random.default_rng(20261127)
    comparisons = 0
    cases = 0
    for b in (6, 8):
        power = rng.integers(-1050, -600, size=(40, b)).astype(float) / 10.
        power[0] = -90.  # Every beam acceptable, including exact ties.
        for relative, row_cov in ((False, False), (True, False), (True, True)):
            for m in (1, 2):
                model = AuditedModel(b, relative, row_cov)
                data = {"powers": power, "date": np.repeat(["2026-01-01", "2026-01-02"], 20)}
                trace = batch_predictions(data, model, m)
                assert model.calls == 1
                for delta in (1., 3., 6.):
                    c = batch_critical_scores(trace, delta)
                    finite = c[np.isfinite(c) & (c >= 0)]
                    qs = [0., 1., 2., np.inf]
                    for boundary in np.unique(finite):
                        qs.extend((boundary, np.nextafter(boundary, np.inf)))
                        if boundary > 0:
                            qs.append(np.nextafter(boundary, -np.inf))
                    comparisons += assert_batch_score_identity(trace, delta, qs)["comparisons"]
                    for mode in ("critical", "worst_day_critical"):
                        q, _ = calibrated_batch_threshold(trace, delta=delta, alpha=.1, mode=mode)
                        result = evaluate_batch(trace, delta, q)
                        assert np.mean(result["regret_db"] > delta + VIOLATION_TOLERANCE) <= .1
                    full = evaluate_batch(trace, delta, np.inf)
                    assert np.all(full["cost"] == b) and np.all(full["regret_db"] == 0.)
                    assert np.all(full["query_order"][:, :m] == model.rank[:m])
                assert model.calls == 1, "A model was updated during batch replay"
                # Same paid prefix, arbitrarily different hidden powers.
                changed = power.copy()
                changed[:, trace.hidden_indices] += rng.normal(100., 30., (len(power), b-m))
                other = batch_predictions({"powers": changed}, model, m)
                assert model.calls == 2
                assert np.array_equal(trace.excess_mean, other.excess_mean)
                assert np.array_equal(trace.excess_sd, other.excess_sd)
                for q in (0., 1., 3., np.inf):
                    assert np.array_equal(batch_query_mask(trace, 3., q),
                                          batch_query_mask(other, 3., q))
                assert model.calls == 2
                cases += 1

    # Explicit labels just below/at/above the dB-loss tolerance, including a
    # zero predictive variance and exact q-boundary ties.
    b, m, delta = 6, 1, 3.
    model = AuditedModel(b)
    power = np.full((5, b), -100.)
    power[:, 0] = -100. + np.array([delta, delta + .5e-7,
                                  delta + 1e-7, delta + 2e-7, 10.])
    trace = batch_predictions(power, model, m)
    score = batch_critical_scores(trace, delta)
    qs = [0., 1., np.inf]
    for boundary in score[np.isfinite(score) & (score >= 0)]:
        qs.extend((boundary, np.nextafter(boundary, np.inf)))
    comparisons += assert_batch_score_identity(trace, delta, qs)["comparisons"]
    return {"passed": True, "synthetic_cases": cases + 1,
            "identity_comparisons": comparisons,
            "strict_boundary_checks": True, "tolerance_boundary_checks": True,
            "unpaid_power_noninterference": True, "posterior_calls_per_trace": 1,
            "query_accounting": True, "scale_floor": SCALE_FLOOR,
            "violation_tolerance": VIOLATION_TOLERANCE, "dataset_accessed": False}


if __name__ == "__main__":
    import json
    print(json.dumps(run_self_checks(), indent=2))
