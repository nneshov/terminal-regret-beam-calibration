"""Targeted correctness checks on synthetic data only, not a research grid."""
from pathlib import Path
import hashlib
import json
import numpy as np
from primitives import (
    SEED, fit_gaussian, generate_paths, evaluate_paths, replay_static,
    train_optimal_subsets, metric_values, grid_metrics, select_validation,
)


def main():
    rng = np.random.default_rng(SEED)
    checks = []
    for b in (6, 8):
        common = rng.normal(-90, 12, (180, 1))
        structure = rng.normal(size=(180, 3)) @ rng.normal(size=(3, b)) * 3
        power = common + structure + rng.normal(size=(180, b))
        train, evaluation = power[:130], power[130:]
        data = dict(powers=evaluation, date=np.array(["synthetic"] * 50),
                    cell=np.arange(50) % 3)
        for relative in (False, True):
            model = fit_gaussian(train, relative=relative, shrinkage=.1)
            assert model.n_beams == b
            revealed = np.full((50, b), np.nan)
            revealed[:, model.anchor] = evaluation[:, model.anchor]
            model.conditional(1 << model.anchor, revealed)
            try:
                model.conditional(1 << model.anchor, evaluation)
            except ValueError:
                pass
            else:
                raise AssertionError("A complete unmasked vector was accepted.")
            mean, cov = model.conditional((1 << b) - 1, evaluation)
            expected = evaluation - evaluation.mean(axis=1, keepdims=True) if relative else evaluation
            assert np.allclose(mean, expected, atol=1e-8)
            assert np.max(np.abs(cov)) < 1e-8
            for acquisition in ("ucb", "ei", "ei_delta", "fixedrank"):
                paths = generate_paths(data, model, acquisition=acquisition, acquisition_delta=3.)
                assert np.all(np.sort(paths.query_order, axis=1) == np.arange(b)[None, :])
                full = evaluate_paths(paths, delta=3., q_stop=np.inf)
                assert (full["cost"] == b).all() and np.allclose(full["regret_db"], 0.)
                partial = evaluate_paths(paths, delta=3., q_stop=1.)
                paid = np.sum(partial["query_order"] >= 0, axis=1)
                assert np.array_equal(paid, partial["cost"])
                brute = evaluation.max(axis=1) - evaluation[np.arange(50), partial["chosen"]]
                assert np.allclose(brute, partial["regret_db"])
                if relative:
                    shifted = generate_paths(evaluation + rng.normal(0, 20, (50, 1)),
                                             model, acquisition=acquisition, acquisition_delta=3.)
                    assert np.array_equal(paths.query_order, shifted.query_order)
                    assert np.array_equal(partial["chosen"],
                                          evaluate_paths(shifted, delta=3., q_stop=1.)["chosen"])
            # Independent check that hidden future powers cannot determine an earlier query.
            paths = generate_paths(evaluation, model, acquisition="ucb")
            for prefix in range(1, b):
                changed = evaluation.copy()
                acquired = np.zeros((50, b), bool)
                acquired[np.arange(50)[:, None], paths.query_order[:, :prefix]] = True
                changed[~acquired] += rng.normal(0, 30, (~acquired).sum())
                alternative = generate_paths(changed, model, acquisition="ucb")
                assert np.array_equal(paths.query_order[:, :prefix + 1],
                                      alternative.query_order[:, :prefix + 1])
            # A custom model returning per-row covariance must receive identical paths.
            class BatchedCovariance:
                def __init__(self, original):
                    self.original = original
                    for key in ("n_beams", "relative", "anchor", "rank"):
                        setattr(self, key, getattr(original, key))
                def conditional(self, mask, observed):
                    mu, matrix = self.original.conditional(mask, observed)
                    return mu, np.broadcast_to(matrix, (len(observed), b, b)).copy()
            alternate = generate_paths(evaluation, BatchedCovariance(model), acquisition="ucb")
            assert np.array_equal(paths.query_order, alternate.query_order)
            assert np.allclose(paths.prefix_excess_sd, alternate.prefix_excess_sd)
            candidate_rows = grid_metrics(paths, deltas=(3.,), q_grid=(0., 1., np.inf))
            selected = select_validation(candidate_rows, alpha=.05)
            assert selected["violation_rate"] <= .05
            checks.append(dict(n_beams=b, relative=relative,
                               masked_input_guard=True, full_posterior_recovery=True,
                               full_scan_and_prefix_costs=True, all_four_acquisitions=True,
                               hidden_future_prefix_noninterference=True,
                               batch_covariance_compatible=True,
                               relative_common_offset_invariance=True if relative else "not_applicable"))
        subsets, rows = train_optimal_subsets(train, delta=3.)
        assert len(rows) == 2 ** b - 1 and len(subsets) == b
        for k, subset in subsets.items():
            assert len(subset) == k
            result = replay_static(data, subset)
            assert (result["cost"] == k).all()
            assert len(result["metadata"]["date"]) == 50
            assert metric_values(result, delta=3.)["mean_queries"] == k
    root = Path(__file__).resolve().parent
    result = dict(status="passed", synthetic_only=True, stage2_data_read=False,
                  seed=SEED, checks=checks,
                  source_sha256=hashlib.sha256((root / "primitives.py").read_bytes()).hexdigest())
    (root / "SELF_CHECK.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
