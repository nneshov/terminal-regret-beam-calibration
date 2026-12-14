"""Post-test numerical verification of two solvers for the same binary CRC rule.

This is not a new competitor, an independent confirmation, or a timing study.
Only operator A development inputs and already fitted models are read.
No frozen input, model, policy, or protocol is modified.

Usage:
  python verify_direct_crc_equivalence.py --stage2 /path/to/encore6g_sensors_stage2
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import joblib
import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stopped_outcome(trace, delta: float, multiplier: float):
    """Evaluate affine stopping bounds and the actual returned-prefix loss.

    This routine does not calculate critical scores or order statistics.
    """
    n_rows, n_prefixes = trace.prefix_regret.shape
    if math.isinf(multiplier):
        depth = np.full(n_rows, n_prefixes - 1, dtype=int)
    else:
        bounds = trace.prefix_excess_mean + multiplier * trace.prefix_excess_sd
        passes = bounds.max(axis=2) <= delta
        if not passes[:, -1].all():
            raise AssertionError("Full acquisition must pass.")
        depth = np.argmax(passes, axis=1)
    rows = np.arange(n_rows)
    regret = trace.prefix_regret[rows, depth]
    return depth, trace.prefix_choice[rows, depth], regret


def direct_crc_event_search(trace, delta: float, alpha: float):
    """Directly solve corrected binary CRC over all guarded affine events.

    Candidate events include every hidden-beam inequality breakpoint, without
    first identifying bad prefixes or constructing a row critical score.
    Binary search evaluates actual stopped losses. Its feasibility condition
    is (number_of_failures + 1) / (n_calibration + 1) <= alpha.
    """
    n_rows = len(trace.prefix_regret)
    if alpha < 1.0 / (n_rows + 1):
        return np.inf, 0, 0, None
    mean, scale = trace.prefix_excess_mean, trace.prefix_excess_sd
    hidden = np.isfinite(mean)
    raw_events = (delta - mean[hidden]) / scale[hidden]
    guarded = raw_events + np.maximum(1e-9, np.abs(raw_events) * 1e-12)
    candidates = np.r_[0.0, np.unique(guarded[np.isfinite(guarded) & (guarded > 0)]), np.inf]
    evaluations = 0

    def feasible(index):
        nonlocal evaluations
        evaluations += 1
        _, _, regret = stopped_outcome(trace, delta, float(candidates[index]))
        failures = int(np.count_nonzero(regret > delta + 1e-7))
        return failures + 1 <= alpha * (n_rows + 1)

    low, high = 0, len(candidates) - 1
    while low < high:
        mid = (low + high) // 2
        if feasible(mid):
            high = mid
        else:
            low = mid + 1
    if not feasible(low):
        raise AssertionError("No feasible candidate despite sufficient calibration size.")
    predecessor_infeasible = None if low == 0 else not feasible(low - 1)
    if predecessor_infeasible is False:
        raise AssertionError("Direct solver did not return the first feasible event.")
    return float(candidates[low]), len(candidates), evaluations, predecessor_infeasible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    stage2 = args.stage2.resolve()
    out = args.out.resolve()
    if out == stage2 or stage2 in out.parents:
        raise ValueError("Diagnostic outputs must remain outside the frozen stage2 tree.")
    sys.path.insert(0, str(stage2))
    from data.dataset_io import load_split
    from benchmark.primitives import generate_paths
    from calibration import critical_scores, normalize_scales, rank_threshold

    model_ids = ["gaussian_relative_s0.1", "mixture_relative_k4_r0.25"]
    protected = [
        "calibration.py", "benchmark/primitives.py", "mixture_model.py",
        "data/dataset_io.py", "data/file_catalog.json",
        "data/ready/A_validation.npz", "data/ready/A_test.npz",
        "RESEARCH_PROTOCOL.json", "frozen/POLICIES.json", "frozen/SOURCE_SEAL.json",
    ] + [f"models/A/{model_id}.joblib" for model_id in model_ids]
    before = {name: sha256(stage2 / name) for name in protected}
    datasets = {}
    for split in ["validation", "test"]:
        raw = load_split("A", split)
        datasets[split] = {
            "powers": raw["power"], "date": raw["date"],
            "cell": raw["cell_id"], "row_id": raw["row_id"],
        }
    rows = []
    for model_id in model_ids:
        model = joblib.load(stage2 / "models" / "A" / f"{model_id}.joblib")
        traces = {
            split: normalize_scales(generate_paths(data, model, "ucb", 1.0, 0.0))
            for split, data in datasets.items()
        }
        calibration = traces["validation"]
        for delta in [1.0, 3.0, 6.0]:
            critical = critical_scores(calibration, delta)
            for alpha in [0.01, 0.05, 0.10]:
                q_rank = rank_threshold(critical, alpha)
                q_direct, candidates, calls, previous_failed = direct_crc_event_search(
                    calibration, delta, alpha
                )
                q_equal = bool(np.isclose(q_rank, q_direct, rtol=0.0, atol=1e-12))
                if not q_equal:
                    raise AssertionError((model_id, delta, alpha, q_rank, q_direct))
                values = {}
                for split, trace in traces.items():
                    first = stopped_outcome(trace, delta, q_rank)
                    second = stopped_outcome(trace, delta, q_direct)
                    equal = all(np.array_equal(a, b) for a, b in zip(first, second))
                    if not equal:
                        raise AssertionError("Matched multipliers produced different outcomes.")
                    values[f"{split}_rows"] = len(first[0])
                    values[f"{split}_outcomes_identical"] = equal
                _, _, cal_regret = stopped_outcome(calibration, delta, q_direct)
                count = int(np.count_nonzero(cal_regret > delta + 1e-7))
                rows.append({
                    "model_id": model_id, "delta_db": delta, "alpha": alpha,
                    "q_rank": q_rank, "q_direct": q_direct,
                    "multiplier_matches_tolerance": q_equal,
                    "multiplier_bitwise_equal": bool(q_rank == q_direct),
                    "multiplier_absolute_difference": float(abs(q_rank - q_direct)),
                    "affine_event_candidates": candidates,
                    "direct_loss_evaluations": calls,
                    "previous_event_infeasible": previous_failed,
                    "calibration_failures": count,
                    "corrected_empirical_risk": (count + 1) / (len(cal_regret) + 1),
                    **values,
                })
    after = {name: sha256(stage2 / name) for name in protected}
    if before != after:
        raise AssertionError("A protected input changed.")
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "post-test numerical equivalence diagnostic",
        "interpretation": "Two numerical implementations of the same binary CRC criterion. Not competing statistical methods, superiority evidence, an independent test, or a runtime benchmark.",
        "sampling_scope": "Operator A only. Both its validation and test-labelled partitions are development data. No operator B/C or external confirmatory inputs were opened.",
        "fixed_models": model_ids,
        "fixed_acquisition": {"rule": "ucb", "beta": 1.0, "all_initial_probes_charged": True},
        "objectives": {"delta_db": [1.0, 3.0, 6.0], "alpha": [0.01, 0.05, 0.10]},
        "cases": len(rows),
        "multiplier_comparison_absolute_tolerance": 1e-12,
        "all_multipliers_match_tolerance": all(row["multiplier_matches_tolerance"] for row in rows),
        "max_multiplier_absolute_difference": max(row["multiplier_absolute_difference"] for row in rows),
        "bitwise_equal_multiplier_cases": sum(row["multiplier_bitwise_equal"] for row in rows),
        "all_calibration_outcomes_identical": all(row["validation_outcomes_identical"] for row in rows),
        "all_development_test_outcomes_identical": all(row["test_outcomes_identical"] for row in rows),
        "calibration_record_comparisons": sum(row["validation_rows"] for row in rows),
        "development_test_record_comparisons": sum(row["test_rows"] for row in rows),
        "input_hashes_unchanged": before == after,
        "input_sha256": before,
        "diagnostic_script_sha256": sha256(Path(__file__).resolve()),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "joblib": joblib.__version__},
        "results": rows,
    }
    (out / "direct_crc_equivalence.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (out / "direct_crc_equivalence.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({key: report[key] for key in [
        "status", "cases", "all_multipliers_match_tolerance",
        "max_multiplier_absolute_difference", "bitwise_equal_multiplier_cases",
        "all_calibration_outcomes_identical", "all_development_test_outcomes_identical",
        "calibration_record_comparisons", "development_test_record_comparisons",
        "input_hashes_unchanged",
    ]}, indent=2))


if __name__ == "__main__":
    main()
