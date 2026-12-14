"""Exact finite-label and synthetic-path checks; no data files or model fitting."""
from pathlib import Path
import hashlib
import itertools
import json
import sys

sys.dont_write_bytecode = True
STAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE))
import numpy as np
from benchmark.primitives import PathTrace, evaluate_paths
from calibration import (
    critical_scores, simultaneous_path_scores, rank_threshold, normalize_scales,
)


def synthetic_paths(power):
    """Dyadic arithmetic; adaptive choices use only measured contrasts."""
    n, b = power.shape
    observed = np.full((n, b), np.nan)
    order = np.full((n, b), -1, int)
    choice = np.full((n, b), -1, int)
    masks = np.zeros((n, b), np.uint16)
    mu = np.full((n, b, b), -np.inf)
    sd = np.zeros((n, b, b))
    chosen_power = np.zeros((n, b))
    state_mask = np.zeros(n, np.uint16)
    next_beam = np.zeros(n, int)
    for k in range(b):
        for i in range(n):
            j = int(next_beam[i])
            assert np.isnan(observed[i, j])
            observed[i, j] = power[i, j]
            order[i, k] = j
            state_mask[i] |= 1 << j
            masks[i, k] = state_mask[i]
            selected = np.flatnonzero(np.isfinite(observed[i]))
            hidden = np.flatnonzero(np.isnan(observed[i]))
            best = int(selected[np.argmax(observed[i, selected])])
            choice[i, k] = best
            chosen_power[i, k] = observed[i, best]
            if len(hidden):
                last_contrast = observed[i, j] - observed[i, 0]
                best_contrast = observed[i, best] - observed[i, 0]
                mu[i, k, hidden] = (hidden - b / 2) / 4 + last_contrast / 4 - best_contrast
                sd[i, k, hidden] = np.array([.5, 1., 2., 4.])[(hidden + k) % 4]
                next_beam[i] = hidden[np.argmax(mu[i, k, hidden] + sd[i, k, hidden])]
    regret = power.max(axis=1, keepdims=True) - chosen_power
    return PathTrace(order, choice, masks, mu, sd, regret, {}, "synthetic_fixed", 1., 0.)


def atomic_example():
    power = np.array([[0., 10., -5., -5., -5., -5.]])
    b = 6
    order = np.arange(b)[None, :]
    choice = np.array([[0, 1, 1, 1, 1, 1]])
    masks = np.array([[(1 << (k + 1)) - 1 for k in range(b)]], dtype=np.uint16)
    mu = np.full((1, b, b), -np.inf)
    sd = np.zeros((1, b, b))
    for k in range(b - 1):
        mu[0, k, k + 1:] = 2. if k == 0 else -5.
        sd[0, k, k + 1:] = 1.
    regret = np.array([[10., 0., 0., 0., 0., 0.]])
    paths = PathTrace(order, choice, masks, mu, sd, regret, {}, "atomic_fixed", 1., 0.)
    return power, paths


def main():
    rng = np.random.default_rng(20261127)
    identity_comparisons = 0
    boundary_comparisons = 0
    dominance_comparisons = 0
    for b in (6, 8):
        # Multiples of 1/4, dyadic locations/scales: boundary tests require no
        # discarded near-equality rows or approximate comparisons.
        power = -80. + rng.integers(-32, 33, size=(96, b)) / 4
        paths = synthetic_paths(power)
        assert (np.diff(paths.prefix_regret, axis=1) <= 0).all()
        residual = simultaneous_path_scores(paths, power)
        for delta in (1., 3., 6.):
            scores = critical_scores(paths, delta)
            assert np.all(scores <= residual)
            boundaries = np.unique(scores[np.isfinite(scores) & (scores >= 0)])
            queries = list(np.linspace(0., 8., 33)) + boundaries.tolist()
            for q in queries:
                result = evaluate_paths(paths, delta=delta, q_stop=float(q))
                observed_failure = result["regret_db"] > delta + 1e-7
                predicted_failure = float(q) <= scores
                assert np.array_equal(observed_failure, predicted_failure)
                identity_comparisons += len(scores)
            boundary_comparisons += len(boundaries) * len(scores)
            # Calibrate on the same first 64 synthetic units, compare on all
            # units solely as a deterministic inequality check, not inference.
            for alpha in (.01, .05, .1):
                qc = rank_threshold(scores[:64], alpha)
                qs = rank_threshold(residual[:64], alpha)
                assert qc <= qs
                critical = evaluate_paths(paths, delta, qc)
                simultaneous = evaluate_paths(paths, delta, qs)
                assert np.all(critical["cost"] <= simultaneous["cost"])
                assert np.all(critical["regret_db"] >= simultaneous["regret_db"])
                dominance_comparisons += len(scores)

    # Exhaustive conditional-on-multiset exchangeability check. Uniformly
    # choosing each position as the held-out score represents random ordering
    # of the fixed multiset; no Monte Carlo approximation is used.
    rank_cases = 0
    max_excess = -np.inf
    for n in range(1, 6):
        for multiset in itertools.combinations_with_replacement([-np.inf, -.5, 0., 1.], n + 1):
            scores = np.array(multiset)
            for alpha in (.1, .25, .5, .8):
                failures = 0
                for heldout in range(n + 1):
                    q = rank_threshold(np.delete(scores, heldout), alpha)
                    failures += int(np.isfinite(q) and q <= scores[heldout])
                risk = failures / (n + 1)
                assert risk <= alpha + 1e-14
                max_excess = max(max_excess, risk - alpha)
                rank_cases += 1

    power, atomic = atomic_example()
    score = critical_scores(atomic, 3.)
    assert score[0] == 1.
    unguarded = evaluate_paths(atomic, 3., 1.)
    guarded_q = rank_threshold(np.ones(19), .05)
    guarded = evaluate_paths(atomic, 3., guarded_q)
    assert unguarded["regret_db"][0] == 10.
    assert guarded_q > 1. and guarded["regret_db"][0] == 0.
    path_q = rank_threshold(np.repeat(simultaneous_path_scores(atomic, power), 19), .05)
    path_result = evaluate_paths(atomic, 3., path_q)
    assert guarded["cost"][0] == 2 and path_result["cost"][0] == 6
    for alpha in (.01, .05, .1):
        assert np.isposinf(rank_threshold(np.array([1., 2.]), alpha))
    assert np.isfinite(rank_threshold(np.ones(19), .05))
    assert np.isposinf(rank_threshold(np.ones(18), .05))

    # The implemented additive guard is not the smallest valid floating value.
    guarded_negative = rank_threshold(np.full(19, -5e-10), .05)
    assert guarded_negative > 0 and 0 > -5e-10

    # An implementation guard catches nonmonotone regret instead of silently
    # applying Proposition1 to a different selection rule.
    _, nonmonotone = atomic_example()
    nonmonotone.prefix_regret[0] = [1., 6., 0., 0., 0., 0.]
    try:
        critical_scores(nonmonotone, 2.)
    except ValueError:
        nonmonotone_rejected = True
    else:
        raise AssertionError("Nonmonotone regret was not rejected.")

    # Numerical floor is applied identically to scores and subsequent replay.
    _, floored = atomic_example()
    floored.prefix_excess_sd[np.isfinite(floored.prefix_excess_mean)] = 0
    normalize_scales(floored)
    assert (floored.prefix_excess_sd[np.isfinite(floored.prefix_excess_mean)] > 0).all()
    c = critical_scores(floored, 3.)[0]
    for q in (0., c, c + 1.):
        failure = evaluate_paths(floored, 3., q)["regret_db"][0] > 3. + 1e-7
        assert failure == (q <= c)

    # Exact finite-support illustration of calibration-dependent policy choice.
    atoms = [1., 2., 3., 4.]
    selected_failures = fixed_failures = total = 0
    for c1, c2, new in itertools.product(atoms, repeat=3):
        chosen_q = rank_threshold(np.array([min(c1, c2)]), .5)
        fixed_q = rank_threshold(np.array([c1]), .5)
        selected_failures += int(chosen_q <= new)
        fixed_failures += int(fixed_q <= new)
        total += 1
    selected_risk, fixed_risk = selected_failures / total, fixed_failures / total
    assert fixed_risk <= .5 and selected_risk > .5

    # Replicated calibration rows share one latent day score.
    repeated_day_failures = 0
    for day, new_day in itertools.product(np.arange(1., 9.), repeat=2):
        q = rank_threshold(np.repeat(day, 100), .05)
        repeated_day_failures += int(q <= new_day)
    dependence_risk = repeated_day_failures / 64
    assert dependence_risk > .05

    result = dict(
        status="passed", vector_label_replays_only=True, model_training=False,
        research_data_read=False, root_calibration_modified=False,
        exact_identity_comparisons=identity_comparisons,
        exact_boundary_comparisons_included=boundary_comparisons,
        near_tie_cases_skipped=0,
        critical_vs_path_pointwise_comparisons=dominance_comparisons,
        exhaustive_exchangeable_multiset_cases=rank_cases,
        maximum_excess_over_nominal_in_multiset_checks=float(max_excess),
        atomic_tie=dict(critical_score=1., naive_q_failure=True,
                        guarded_q=guarded_q, guarded_q_failure=False,
                        critical_queries=2, path_residual_queries=6),
        nonmonotone_regret_rejected=nonmonotone_rejected,
        scale_floor_used_consistently=True,
        minimum_19_units_at_five_percent=True,
        two_day_thresholds_infinite_at_all_prespecified_alphas=True,
        additive_guard_not_literal_minimal_float=True,
        calibration_policy_selection_counterexample=dict(
            nominal=.5, fixed_policy_risk=fixed_risk, selected_policy_risk=selected_risk),
        replicated_calibration_row_counterexample=dict(n_rows=100, nominal=.05,
                                                       actual_new_day_risk=dependence_risk),
        source_sha256={name: hashlib.sha256((STAGE / name).read_bytes()).hexdigest()
                       for name in ("calibration.py", "benchmark/primitives.py")},
    )
    out = Path(__file__).resolve().parent / "MATH_CHECKS.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
