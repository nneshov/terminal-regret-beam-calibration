#!/usr/bin/env python3
"""Synthetic fit/conditioning/cache equivalence against the stage2 GMM."""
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
import general_mixture as new
import generalized_replay as replay
import mixture_model as old


def main():
    rng = np.random.default_rng(20261130)
    source = STAGE2 / "mixture_model.py"
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    counts = {"equivalent_synthetic_fits": 0, "equivalent_masked_conditionals": 0,
              "equivalent_B64_paths": 0, "cache_eviction_masks": 0,
              "hidden_input_guards": 0, "common_shift_conditionals": 0}
    for b in (6, 8):
        train = -90 + rng.normal(size=(300, 1)) * 12 + rng.normal(size=(300, b)) * 4
        a = old.fit_mixture(train, components=4, reg_covar=.25, seed=20261127)
        z = new.fit_mixture(train, components=4, reg_covar=.25, seed=20261127, max_cache_entries=4)
        for key in ("weights", "means", "covariances", "rank"):
            np.testing.assert_array_equal(getattr(a, key), getattr(z, key))
        assert a.fit_info == z.fit_info
        counts["equivalent_synthetic_fits"] += 1
        test = -90 + rng.normal(size=(5, b)) * 4
        for mask in range(1, min(1 << b, 40)):
            selected = [i for i in range(b) if mask & (1 << i)]
            observed = np.full_like(test, np.nan)
            observed[:, selected] = test[:, selected]
            aa, az = a.component_posterior(mask, observed), z.component_posterior(mask, observed)
            for before, after in zip(aa, az):
                np.testing.assert_array_equal(before, after)
            before, after = a.conditional(mask, observed), z.conditional(mask, observed)
            for x, y in zip(before, after):
                np.testing.assert_array_equal(x, y)
            assert len(z.cache) <= 4
            counts["equivalent_masked_conditionals"] += len(test)
            counts["cache_eviction_masks"] += 1
        observed = np.full_like(test, np.nan)
        selected = [z.anchor, (z.anchor + 1) % b]
        observed[:, selected] = test[:, selected]
        mask = sum(1 << int(i) for i in selected)
        for x, y in zip(z.conditional(mask, observed), z.conditional(mask, observed + 37.)):
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-9)
        counts["common_shift_conditionals"] += len(test)
        poison = observed.copy()
        poison[:, next(i for i in range(b) if i not in selected)] = 100.
        try:
            z.conditional(mask, poison)
        except ValueError:
            counts["hidden_input_guards"] += 1
        else:
            raise AssertionError("Mixture received an unqueried finite observation")
    b = 64
    train = -90 + rng.normal(size=(400, 1)) * 12 + rng.normal(size=(400, b)) * 4
    model = new.fit_mixture(train, components=4, reg_covar=.25, seed=20261127, max_cache_entries=4)
    reference = old.RelativeMixture(model.weights, model.means, model.covariances,
                                    model.rank, model.fit_info)
    test = -90 + rng.normal(size=(8, b)) * 4
    a = replay.generate_paths(test, reference, max_adaptive_queries=16)
    z = replay.generate_paths(test, model, max_adaptive_queries=16)
    for key in ("query_order", "prefix_choice", "prefix_masks", "prefix_excess_mean",
                "prefix_excess_sd", "prefix_regret", "prefix_cost"):
        np.testing.assert_array_equal(getattr(a, key), getattr(z, key))
    assert len(model.cache) <= 4
    counts["equivalent_B64_paths"] += len(test)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash
    result = {"passed": True, "checks": counts,
              "scope": "Synthetic arrays only; no saved model or real data loaded.",
              "stage2_mixture_source_unchanged": True,
              "stage3_mixture_sha256": hashlib.sha256((HERE / "general_mixture.py").read_bytes()).hexdigest()}
    (HERE / "MIXTURE_CHECKS.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
