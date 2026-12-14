#!/usr/bin/env python3
"""A fixed-model synthetic IID calibration check; no field-data loaders.

Run with python -B. This script writes only inside its simulation directory.
It reads two saved A training artifacts and the unchanged replay/calibration
modules. Its protocol was specified before any simulation results existed.
"""
from __future__ import annotations

import csv
from dataclasses import fields
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
from scipy.linalg import helmert

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from benchmark.primitives import PathTrace, evaluate_paths, generate_paths
from calibration import critical_scores, rank_threshold, simultaneous_path_scores


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def slice_trace(trace, start, stop):
    """Slice a precomputed causal path, without generating a new query policy."""
    values = {}
    for field in fields(PathTrace):
        value = getattr(trace, field.name)
        if isinstance(value, np.ndarray):
            values[field.name] = value[start:stop]
        elif field.name == "metadata":
            values[field.name] = {key: array[start:stop] for key, array in value.items()}
        else:
            values[field.name] = value
    return PathTrace(**values)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if np.isposinf(value):
            return "+inf"
        if np.isneginf(value):
            return "-inf"
        if np.isnan(value):
            return None
        return float(value)
    return value


def estimate(values, bounded=None):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(len(values)))
    interval = [mean - 1.96 * se, mean + 1.96 * se]
    if bounded is not None:
        interval = [max(bounded[0], interval[0]), min(bounded[1], interval[1])]
    return {"mean": mean, "mc_standard_error": se,
            "mc_normal_95_interval": interval, "independent_replicates": len(values)}


def distribution(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return {"n": len(values), "negative_infinity_count": int(np.isneginf(values).sum()),
            "positive_infinity_count": int(np.isposinf(values).sum()),
            "zero_count": int((values == 0).sum()),
            "finite_quantiles": dict(zip(
                ["min", "p05", "p25", "median", "p75", "p95", "max"],
                np.quantile(finite, [0, .05, .25, .5, .75, .95, 1]).tolist())) if len(finite) else {}}


def draw_from_fixed_mixture(rng, count, generator, basis, means, cholesky, protocol):
    """Use a nonsingular contrast basis, then add independent common offsets."""
    components = rng.choice(generator.n_components, size=count, p=generator.weights)
    normal = rng.standard_normal((count, basis.shape[1]))
    coordinates = means[components] + np.einsum("nij,nj->ni", cholesky[components], normal)
    offsets = rng.normal(protocol["common_offset_normal_mean_dbm"],
                         protocol["common_offset_normal_sd_db"], size=count)
    return coordinates @ basis.T + offsets[:, None]


def main():
    output = HERE / "results"
    if output.exists():
        raise RuntimeError("An output directory already exists; do not overwrite a completed or partial study.")
    protocol_path = HERE / "PROTOCOL.json"
    protocol = json.loads(protocol_path.read_text())
    reps = protocol["replicates_per_calibration_size"]
    ntest = protocol["n_test_per_replicate"]
    delta, alpha = protocol["delta_db"], protocol["alpha"]
    methods = protocol["calibration_rules"]
    assert reps >= 200 and ntest == 200 and methods == [
        "critical", "path_residual", "worst_of_two_equal_halves_critical"]

    sources = [protocol_path, Path(__file__).resolve(),
               ROOT / "benchmark/primitives.py", ROOT / "calibration.py",
               ROOT / "mixture_model.py", ROOT / protocol["predictor"],
               ROOT / protocol["ground_truth"]]
    source_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in sources}
    output.mkdir()
    started = datetime.now(timezone.utc).isoformat()
    tic = time.monotonic()
    predictor = joblib.load(ROOT / protocol["predictor"])
    generator = joblib.load(ROOT / protocol["ground_truth"])
    b = predictor.n_beams
    assert b == protocol["n_beams"] == generator.n_beams == 6
    assert predictor.relative and generator.n_components == 8
    assert predictor.shrinkage == .1 and generator.fit_info["reg_covar"] == 1.
    basis = helmert(b, full=False).T
    means = generator.means @ basis
    covariance = np.einsum("ib,kij,jc->kbc", basis, generator.covariances, basis)
    cholesky = np.linalg.cholesky(covariance)
    child_streams = np.random.SeedSequence(protocol["seed"]).spawn(
        len(protocol["n_calibration"]) * reps)

    checks = {"records_checked_for_score_ordering": 0, "score_order_violations": 0,
              "test_policy_replays_checked_for_identity": 0, "identity_violations": 0,
              "paired_test_records": 0, "critical_vs_path_cost_order_violations": 0,
              "critical_vs_path_regret_order_violations": 0,
              "critical_vs_halves_cost_order_violations": 0,
              "critical_vs_halves_regret_order_violations": 0,
              "calibrations_checked_for_multiplier_ordering": 0,
              "critical_vs_path_multiplier_order_violations": 0,
              "critical_vs_halves_multiplier_order_violations": 0,
              "selected_unmeasured_beam_count": 0,
              "query_count_outside_one_to_B": 0}
    summary = {"study": protocol["study"], "started_utc": started,
               "protocol": protocol, "source_sha256": source_hashes,
               "model_anchor": int(predictor.anchor), "model_rank": predictor.rank.tolist(),
               "generator_component_weights": generator.weights.tolist(),
               "generator_contrast_covariance_min_eigenvalue": float(np.linalg.eigvalsh(covariance).min()),
               "calibration_scenarios": []}
    replicate_rows = []
    batch_replicates = 10

    for scenario_index, ncal in enumerate(protocol["n_calibration"]):
        assert ncal % 2 == 0
        total = ncal + ntest
        query_counts = np.empty((reps, len(methods), ntest), dtype=np.uint8)
        regrets = np.empty((reps, len(methods), ntest), dtype=float)
        thresholds = np.empty((reps, len(methods)), dtype=float)
        calibration_critical = np.empty((reps, ncal), dtype=float)
        calibration_path = np.empty((reps, ncal), dtype=float)
        test_critical = np.empty((reps, ntest), dtype=float)
        sample_hash = hashlib.sha256()
        for batch_start in range(0, reps, batch_replicates):
            batch_stop = min(batch_start + batch_replicates, reps)
            samples = []
            for replicate in range(batch_start, batch_stop):
                rng = np.random.default_rng(child_streams[scenario_index * reps + replicate])
                sample = draw_from_fixed_mixture(rng, total, generator, basis, means,
                                                cholesky, protocol)
                sample_hash.update(sample.astype("<f8", copy=False).tobytes())
                samples.append(sample)
            pooled = np.concatenate(samples, axis=0)
            paths = generate_paths(pooled, predictor, acquisition="ucb", beta=1.)
            for local, replicate in enumerate(range(batch_start, batch_stop)):
                start = local * total
                cal = slice_trace(paths, start, start + ncal)
                test = slice_trace(paths, start + ncal, start + total)
                c = critical_scores(cal, delta)
                s = simultaneous_path_scores(cal, pooled[start:start + ncal])
                q_critical = rank_threshold(c, alpha)
                q_path = rank_threshold(s, alpha)
                q_halves = max(rank_threshold(c[:ncal // 2], alpha),
                               rank_threshold(c[ncal // 2:], alpha))
                qs = [q_critical, q_path, q_halves]
                # Test labels are accessed only after all three multipliers are fixed.
                tc = critical_scores(test, delta)
                thresholds[replicate] = qs
                calibration_critical[replicate] = c
                calibration_path[replicate] = s
                test_critical[replicate] = tc
                checks["records_checked_for_score_ordering"] += ncal
                checks["score_order_violations"] += int(np.sum(c > s + 1e-10))
                checks["calibrations_checked_for_multiplier_ordering"] += 1
                checks["critical_vs_path_multiplier_order_violations"] += int(q_critical > q_path)
                checks["critical_vs_halves_multiplier_order_violations"] += int(q_critical > q_halves)
                for index, (method, q) in enumerate(zip(methods, qs)):
                    result = evaluate_paths(test, delta=delta, q_stop=q)
                    cost, regret = result["cost"], result["regret_db"]
                    failure = regret > delta + 1e-7
                    expected = q <= tc if np.isfinite(q) else np.zeros(ntest, bool)
                    checks["test_policy_replays_checked_for_identity"] += ntest
                    checks["identity_violations"] += int(np.sum(failure != expected))
                    checks["selected_unmeasured_beam_count"] += int(np.sum(
                        (result["queried_mask"] & (1 << result["chosen"])) == 0))
                    checks["query_count_outside_one_to_B"] += int(np.sum((cost < 1) | (cost > b)))
                    query_counts[replicate, index] = cost
                    regrets[replicate, index] = regret
                    replicate_rows.append({"n_calibration": ncal, "replicate": replicate,
                                           "method": method, "q_stop": q,
                                           "test_violation_rate": float(failure.mean()),
                                           "mean_queries": float(cost.mean()),
                                           "mean_regret_db": float(regret.mean()),
                                           "test_failure_count": int(failure.sum())})
                checks["paired_test_records"] += ntest
                for other, label in [(1, "path"), (2, "halves")]:
                    checks[f"critical_vs_{label}_cost_order_violations"] += int(np.sum(
                        query_counts[replicate, 0] > query_counts[replicate, other]))
                    checks[f"critical_vs_{label}_regret_order_violations"] += int(np.sum(
                        regrets[replicate, 0] + 1e-10 < regrets[replicate, other]))
            if batch_stop % 100 == 0 or batch_stop == reps:
                print(f"n_cal={ncal}: completed {batch_stop}/{reps} independent replicates", flush=True)

        np.savez_compressed(output / f"replicate_arrays_ncal{ncal}.npz",
                            method_names=np.asarray(methods), query_counts=query_counts,
                            regret_db=regrets, q_stop=thresholds,
                            calibration_critical_scores=calibration_critical,
                            calibration_path_residual_scores=calibration_path,
                            test_critical_scores=test_critical)
        rate = (regrets > delta + 1e-7).mean(axis=2)
        queries = query_counts.mean(axis=2)
        average_regret = regrets.mean(axis=2)
        scenario = {"n_calibration": ncal, "independent_replicates": reps,
                    "test_samples_per_replicate": ntest, "pooled_sample_sha256": sample_hash.hexdigest(),
                    "methods": {}, "paired_differences": {}}
        for index, method in enumerate(methods):
            scenario["methods"][method] = {
                "test_violation_rate": estimate(rate[:, index], bounded=(0., 1.)),
                "mean_queries": estimate(queries[:, index], bounded=(1., float(b))),
                "measurement_saving_fraction": estimate(1. - queries[:, index] / b, bounded=(0., 1.)),
                "mean_regret_db": estimate(average_regret[:, index], bounded=(0., float("inf"))),
                "q_stop_distribution": distribution(thresholds[:, index]),
                "replicate_risk_distribution": distribution(rate[:, index]),
                "replicates_with_test_rate_above_alpha": int((rate[:, index] > alpha).sum()),
                "note": "Per-replicate test rates may exceed alpha; the theorem is marginal over calibration and test randomness."}
        for other, name in [(1, "critical_minus_path_residual"),
                            (2, "critical_minus_worst_of_two_halves")]:
            scenario["paired_differences"][name] = {
                "violation_rate": estimate(rate[:, 0] - rate[:, other]),
                "mean_queries": estimate(queries[:, 0] - queries[:, other]),
                "mean_regret_db": estimate(average_regret[:, 0] - average_regret[:, other]),
                "records_with_strictly_lower_critical_cost": int((query_counts[:, 0] < query_counts[:, other]).sum()),
                "records_with_strictly_higher_critical_regret": int((regrets[:, 0] > regrets[:, other] + 1e-10).sum())}
        summary["calibration_scenarios"].append(scenario)

    changed = [str(path.relative_to(ROOT)) for path in sources
               if sha256(path) != source_hashes[str(path.relative_to(ROOT))]]
    checks["source_hashes_unchanged"] = not changed
    checks["changed_sources"] = changed
    violation_keys = [key for key in checks if key.endswith("violations") or key in (
        "selected_unmeasured_beam_count", "query_count_outside_one_to_B")]
    checks["all_checks_passed"] = not changed and all(checks[key] == 0 for key in violation_keys)
    summary["checks"] = checks
    summary["elapsed_seconds"] = time.monotonic() - tic
    summary["completed_utc"] = datetime.now(timezone.utc).isoformat()
    summary["interpretation"] = (
        "Synthetic IID diagnostic under a fixed mixture distribution and a misspecified fixed Gaussian predictor. "
        "Monte Carlo estimates are not a proof, additional field observations, or a remedy for chronological distribution shift.")
    with (output / "replicates.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(replicate_rows[0]))
        writer.writeheader()
        writer.writerows(replicate_rows)
    (output / "SUMMARY.json").write_text(json.dumps(json_safe(summary), indent=2, allow_nan=False) + "\n")
    if not checks["all_checks_passed"]:
        raise AssertionError(json.dumps(checks, indent=2))
    print(json.dumps({"completed": True, "elapsed_seconds": summary["elapsed_seconds"],
                      "checks": checks}, indent=2), flush=True)


if __name__ == "__main__":
    main()
