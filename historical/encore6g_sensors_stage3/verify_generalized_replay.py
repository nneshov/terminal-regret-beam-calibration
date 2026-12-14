#!/usr/bin/env python3
"""Synthetic checks only. No field data or saved fitted models are loaded."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STAGE2 = HERE.parent / "encore6g_sensors_stage2"
sys.path.insert(0, str(STAGE2))
sys.path.insert(0, str(HERE))
import generalized_replay as new
from benchmark import primitives as old
import calibration as oldcal


def assert_equal(a, b):
    if not np.array_equal(a, b):
        raise AssertionError("Expected arrays to be identical")


def assert_close(a, b, atol=1e-9):
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=atol)


def synthetic_powers(rng, n, b):
    latent = rng.normal(size=(n, 5))
    loadings = np.sin(np.arange(5)[:, None] * .47 + np.arange(b)[None, :] * .31)
    return -90. + rng.normal(0., 10., size=(n, 1)) + 3. * latent @ loadings + rng.normal(0., 2., size=(n, b))


def exact_integer_trace():
    b, m, n = 64, 16, 2
    powers = np.zeros((n, b))
    powers[0, 63] = 8.
    powers[1, 5] = 8.
    cost = np.r_[np.arange(1, m + 1), b]
    order = np.tile(np.arange(b), (n, 1))
    choice = np.zeros((n, m + 1), dtype=int)
    masks = np.zeros((n, m + 1), dtype=object)
    mu = np.full((n, m + 1, b), -np.inf)
    sd = np.zeros((n, m + 1, b))
    regret = np.zeros((n, m + 1))
    thresholds = [0., 2., 1., 4., 3., 6., 5., 8., 7., 10., 9., 12., 11., 14., 13., 16.]
    for k, paid in enumerate(cost):
        masks[:, k] = (1 << int(paid)) - 1
        choice[:, k] = np.argmax(powers[:, :paid], axis=1)
        regret[:, k] = 8. - powers[np.arange(n), choice[:, k]]
        if k < m:
            mu[:, k, paid:] = 3. - thresholds[k]
            sd[:, k, paid:] = 1.
    return new.PathTrace(order, choice, masks, mu, sd, regret, cost, {}, "fixedrank", 1., m), powers


def main():
    rng = np.random.default_rng(20261129)
    sealed_paths = [STAGE2 / "benchmark/primitives.py", STAGE2 / "calibration.py"]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sealed_paths}
    checks = {"stage2_equivalent_models": 0, "stage2_equivalent_paths": 0,
              "stage2_equivalent_replays": 0, "stage2_equivalent_scores": 0,
              "B64_identity_comparisons": 0, "B64_exact_boundary_comparisons": 0,
              "B64_pointwise_order_comparisons": 0,
              "B64_hidden_noninterference_prefixes": 0,
              "masked_input_guards": 0, "B64_common_shift_paths": 0,
              "B64_row_covariance_paths": 0, "B64_fallback_cases": 0}
    for b in (6, 8):
        train = synthetic_powers(rng, 300, b)
        test = synthetic_powers(rng, 80, b)
        for relative in (True, False):
            earlier = old.fit_gaussian(train, relative=relative, shrinkage=.1)
            current = new.fit_gaussian(train, relative=relative, shrinkage=.1)
            assert_equal(earlier.mean, current.mean)
            assert_equal(earlier.covariance, current.covariance)
            checks["stage2_equivalent_models"] += 1
            for acquisition in ("ucb", "fixedrank"):
                before = old.generate_paths(test, earlier, acquisition=acquisition, beta=1.)
                after = new.generate_paths(test, current, acquisition=acquisition, beta=1.,
                                           max_adaptive_queries=b)
                for name in ("query_order", "prefix_choice", "prefix_masks", "prefix_regret"):
                    assert_equal(getattr(before, name), getattr(after, name))
                assert_close(before.prefix_excess_mean, after.prefix_excess_mean)
                assert_close(before.prefix_excess_sd, after.prefix_excess_sd)
                assert_equal(after.prefix_cost, np.arange(1, b + 1))
                checks["stage2_equivalent_paths"] += 1
                for delta in (1., 3., 6.):
                    c0, c1 = oldcal.critical_scores(before, delta), new.critical_scores(after, delta)
                    s0, s1 = oldcal.simultaneous_path_scores(before, test), new.simultaneous_path_scores(after, test)
                    assert_close(c0, c1)
                    assert_close(s0, s1)
                    checks["stage2_equivalent_scores"] += 2 * len(test)
                    for alpha in (.01, .05, .1):
                        assert oldcal.rank_threshold(c0, alpha) == new.rank_threshold(c1, alpha)
                        assert oldcal.rank_threshold(s0, alpha) == new.rank_threshold(s1, alpha)
                    for q in (0., .5, 1., 1.5, 2., 4., np.inf):
                        a = old.evaluate_paths(before, delta, q)
                        z = new.evaluate_paths(after, delta, q)
                        for name in ("chosen", "cost", "query_order", "queried_mask", "regret_db"):
                            assert_equal(a[name], z[name])
                        checks["stage2_equivalent_replays"] += len(test)

    b = 64
    train = synthetic_powers(rng, 400, b)
    test = synthetic_powers(rng, 40, b)
    model = new.fit_gaussian(train, relative=True, shrinkage=.1, max_cache_entries=64)
    paths = new.generate_paths(test, model, max_adaptive_queries=16)
    assert paths.n_beams == 64 and paths.n_prefixes == 17
    assert paths.prefix_masks.dtype == object
    assert_equal(paths.prefix_cost, np.r_[np.arange(1, 17), 64])
    for row in range(paths.n_rows):
        assert_equal(np.sort(paths.query_order[row]), np.arange(64))
        for prefix, cost in enumerate(paths.prefix_cost):
            assert int(paths.prefix_masks[row, prefix]).bit_count() == cost
            assert int(paths.prefix_masks[row, prefix]) & (1 << int(paths.prefix_choice[row, prefix]))
            assert set(paths.query_order[row, :cost]) == {
                beam for beam in range(64) if int(paths.prefix_masks[row, prefix]) & (1 << beam)}
    assert paths.prefix_masks[0, -1] == (1 << 64) - 1
    assert len(model.cache) <= model.max_cache_entries
    for q in (1e12, np.inf):
        outcome = new.evaluate_paths(paths, delta=3., q_stop=q)
        assert_equal(outcome["cost"], np.full(40, 64))
        assert_equal(outcome["regret_db"], np.zeros(40))
        assert_equal(outcome["query_order"], paths.query_order)
        checks["B64_fallback_cases"] += 40
    one_query = new.generate_paths(test[:2], model, max_adaptive_queries=1)
    assert_equal(one_query.prefix_cost, np.array([1, 64]))
    assert_equal(new.evaluate_paths(one_query, q_stop=np.inf)["cost"], np.array([64, 64]))
    checks["B64_fallback_cases"] += 2

    for delta in (1., 3., 6.):
        c = new.critical_scores(paths, delta)
        s = new.simultaneous_path_scores(paths, test)
        assert np.all(c <= s + 1e-9)
        for q in np.r_[np.linspace(0., 5., 51), 10., np.inf]:
            outcome = new.evaluate_paths(paths, delta, q)
            actual = outcome["regret_db"] > delta + 1e-7
            expected = q <= c if np.isfinite(q) else np.zeros(len(test), bool)
            assert_equal(actual, expected)
            assert set(outcome["cost"]).issubset(set(paths.prefix_cost))
            checks["B64_identity_comparisons"] += len(test)
        for alpha in (.05, .1):
            qc, qs = new.rank_threshold(c, alpha), new.rank_threshold(s, alpha)
            assert qc <= qs
            rc, rs = new.evaluate_paths(paths, delta, qc), new.evaluate_paths(paths, delta, qs)
            assert np.all(rc["cost"] <= rs["cost"])
            assert np.all(rc["regret_db"] + 1e-9 >= rs["regret_db"])
            checks["B64_pointwise_order_comparisons"] += len(test)

    exact, exact_powers = exact_integer_trace()
    c = new.critical_scores(exact, 3.)
    assert_equal(c, np.array([16., 4.]))
    for q in (0., 1., 3., 4., 5., 15., 16., 17., np.inf):
        out = new.evaluate_paths(exact, 3., q)
        expected = q <= c if np.isfinite(q) else np.zeros(2, bool)
        assert_equal(out["regret_db"] > 3., expected)
        checks["B64_exact_boundary_comparisons"] += 2
    for q in c:
        assert_equal(new.evaluate_paths(exact, 3., q)["regret_db"] > 3., q <= c)
        assert_equal(new.evaluate_paths(exact, 3., q + 1e-9)["regret_db"] > 3., q + 1e-9 <= c)
        checks["B64_exact_boundary_comparisons"] += 4

    reference = new.generate_paths(test[:1], model, max_adaptive_queries=16)
    for paid in (1, 2, 4, 8, 16):
        perturbed = test[:1].copy()
        acquired = set(reference.query_order[0, :paid])
        hidden = [beam for beam in range(b) if beam not in acquired]
        perturbed[0, hidden] += np.linspace(100., 300., len(hidden))
        changed = new.generate_paths(perturbed, model, max_adaptive_queries=16)
        assert_equal(reference.query_order[:, :min(paid + 1, 16)],
                     changed.query_order[:, :min(paid + 1, 16)])
        assert_equal(reference.prefix_choice[:, :paid], changed.prefix_choice[:, :paid])
        assert_close(reference.prefix_excess_mean[:, :paid], changed.prefix_excess_mean[:, :paid])
        assert_close(reference.prefix_excess_sd[:, :paid], changed.prefix_excess_sd[:, :paid])
        checks["B64_hidden_noninterference_prefixes"] += paid
    observed = np.full((1, b), np.nan)
    observed[0, model.anchor] = test[0, model.anchor]
    model.conditional(1 << model.anchor, observed)
    poisoned = observed.copy()
    poisoned[0, next(i for i in range(b) if i != model.anchor)] = 123.
    try:
        model.conditional(1 << model.anchor, poisoned)
    except ValueError:
        checks["masked_input_guards"] += 1
    else:
        raise AssertionError("A model accepted an unqueried finite observation")

    shift = rng.normal(0., 40., size=(8, 1))
    p0 = new.generate_paths(test[:8], model, max_adaptive_queries=16)
    p1 = new.generate_paths(test[:8] + shift, model, max_adaptive_queries=16)
    assert_equal(p0.query_order, p1.query_order)
    assert_equal(p0.prefix_choice, p1.prefix_choice)
    assert_close(p0.prefix_excess_mean, p1.prefix_excess_mean)
    assert_close(p0.prefix_excess_sd, p1.prefix_excess_sd)
    assert_close(p0.prefix_regret, p1.prefix_regret)
    checks["B64_common_shift_paths"] += 8

    class RowCovariance:
        def __init__(self, base):
            self.base = base
            for key in ("n_beams", "relative", "rank", "anchor"):
                setattr(self, key, getattr(base, key))
        def conditional(self, mask, observed):
            mean, covariance = self.base.conditional(mask, observed)
            return mean, np.broadcast_to(covariance, (len(observed), b, b)).copy()

    rowcov = new.generate_paths(test[:8], RowCovariance(model), max_adaptive_queries=16)
    assert_equal(p0.query_order, rowcov.query_order)
    assert_close(p0.prefix_excess_mean, rowcov.prefix_excess_mean)
    assert_close(p0.prefix_excess_sd, rowcov.prefix_excess_sd)
    checks["B64_row_covariance_paths"] += 8
    sliced = new.slice_trace(paths, slice(3, 7))
    assert sliced.n_rows == 4 and sliced.n_prefixes == 17 and sliced.n_beams == 64
    assert_equal(sliced.prefix_cost, paths.prefix_cost)

    for path in sealed_paths:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[str(path)]
    output = {"passed": True, "seed": 20261129, "checks": checks,
              "test_scope": "Synthetic arrays only; no real data or saved model artifact was loaded.",
              "stage2_sources_unchanged": True,
              "stage3_module_sha256": hashlib.sha256((HERE / "generalized_replay.py").read_bytes()).hexdigest()}
    (HERE / "GENERALIZED_CHECKS.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
