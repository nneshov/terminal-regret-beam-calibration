"""Evaluate a sealed policy manifest; never tune a policy on test outcomes."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from run_development import batch
from benchmark.primitives import (generate_paths, evaluate_paths, replay_static,
                                  metric_values, STOP_Q_GRID)
from calibration import normalize_scales, assert_score_identity
from freeze_evaluation import fixed_depth_result, write_json, file_sha

ROOT = Path(__file__).resolve().parent


def verify_seal():
    path = ROOT / "frozen" / "SOURCE_SEAL.json"
    if not path.exists():
        raise RuntimeError("Source/model/policy seal must exist before evaluation")
    seal = json.loads(path.read_text())
    for relative, expected in seal["hashes"].items():
        actual = file_sha(ROOT / relative)
        if actual != expected:
            raise RuntimeError(f"Frozen input changed: {relative}")
    return seal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operators", nargs="+", default=["A", "B", "C"])
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--overwrite-reproduction", action="store_true")
    args = parser.parse_args()
    seal = verify_seal()
    all_policies = json.loads((ROOT / "frozen" / "POLICIES.json").read_text())
    args.output.mkdir(exist_ok=True, parents=True)
    all_metrics, all_days, all_strata, curve_rows, comparisons = [], [], [], [], []
    from evaluation_helpers import summarize_policy, compare_policies
    for operator in args.operators:
        output = args.output / operator
        output.mkdir(exist_ok=True)
        if (output / "metrics.csv").exists() and not args.overwrite_reproduction:
            raise RuntimeError(f"Already evaluated {operator}; use an explicit reproduction flag to rerun unchanged policies")
        data = batch(operator, "test", allow_locked=(operator != "A"))
        train = batch(operator, "train")
        metadata = {"date": data["date"], "cell_id": data["cell"], "measurement_id": data["measurement_id"],
                    "row_id": data["row_id"], "operator": np.full(len(data["powers"]), operator)}
        pd.DataFrame(metadata).to_csv(output / "metadata.csv", index=False)
        policies = [p for p in all_policies if p["operator"] == operator]
        models, paths, batch_traces, outcomes, per_policy = {}, {}, {}, {}, {}
        timing, identity_checks = [], []
        def get_path(policy):
            key = (policy["model_id"], policy["acquisition"], float(policy["beta"]), float(policy["acquisition_delta"]))
            if key not in paths:
                if key[0] not in models:
                    models[key[0]] = joblib.load(ROOT / "models" / operator / (key[0] + ".joblib"))
                started = time.perf_counter()
                paths[key] = normalize_scales(generate_paths(data, models[key[0]], key[1], key[2], key[3]))
                timing.append({"operator": operator, "model_id": key[0], "acquisition": key[1], "beta": key[2],
                               "acquisition_delta": key[3], "full_path_batch_seconds": time.perf_counter()-started,
                               "rows": len(data["powers"]), "note": "Full offline path generation; not stopped online latency"})
                identity_checks.append({"model_id": key[0], "acquisition": key[1], "beta": key[2],
                                        "acquisition_delta": key[3], **assert_score_identity(paths[key], 3.)})
            return paths[key]
        for policy in policies:
            delta = float(policy["delta"])
            if policy["kind"] == "static":
                result = replay_static(data, policy["subset"])
            elif policy["kind"] == "batch":
                from batch_baseline import batch_predictions, evaluate_batch
                mid = policy["model_id"]
                if mid not in models:
                    models[mid] = joblib.load(ROOT / "models" / operator / (mid + ".joblib"))
                key = (mid, int(policy["initial_count"]))
                if key not in batch_traces:
                    batch_traces[key] = batch_predictions(data, models[mid], key[1])
                result = evaluate_batch(batch_traces[key], delta, float(policy["q_stop"]))
            elif policy["kind"] == "fixed_budget":
                result = fixed_depth_result(get_path(policy), int(policy["fixed_k"]), delta)
            else:
                result = evaluate_paths(get_path(policy), delta, float(policy["q_stop"]))
            identifier = policy["policy_id"]
            per_policy[identifier] = result
            outcomes[identifier + "_cost"] = result["cost"]
            outcomes[identifier + "_regret"] = result["regret_db"]
            outcomes[identifier + "_chosen"] = result["chosen"]
            outcomes[identifier + "_mask"] = result["queried_mask"]
            metric = {**policy, **metric_values(result, delta=delta), "n_beams": int(result["n_beams"]),
                      "p99_regret_db": float(np.quantile(result["regret_db"], .99)),
                      "fresh_confirmatory_operator": operator != "A"}
            all_metrics.append(metric)
            # Primary strata only, so the report remains inspectable.
            if delta == 3 and float(policy["alpha"]) == .05:
                for date in np.unique(data["date"]):
                    m = data["date"] == date
                    subset_result = {"cost": result["cost"][m], "regret_db": result["regret_db"][m],
                                     "n_beams": result["n_beams"]}
                    all_days.append({**policy, "test_date": str(date), **metric_values(subset_result, delta=delta),
                                     "cell_count": int(len(np.unique(data["cell"][m])))})
                seen = np.isin(data["cell"], np.unique(train["cell"]))
                for label, m in (("seen_training_cell", seen), ("unseen_training_cell", ~seen)):
                    if m.any():
                        subset_result = {"cost": result["cost"][m], "regret_db": result["regret_db"][m],
                                         "n_beams": result["n_beams"]}
                        all_strata.append({**policy, "stratum": label, **metric_values(subset_result, delta=delta),
                                           "cell_count": int(len(np.unique(data["cell"][m])))})
                # Generic helper adds transparent cluster counts and inference caveats.
                summary = summarize_policy(result, metadata, training_cell_ids=np.unique(train["cell"]),
                                           delta=delta, alpha=.05)
                write_json(output / (identifier + "_summary.json"), summary)
        np.savez_compressed(output / "policy_outcomes.npz", **outcomes)
        pd.DataFrame([r for r in all_metrics if r["operator"] == operator]).to_csv(output / "metrics.csv", index=False)
        pd.DataFrame(timing).to_csv(output / "batch_path_timing.csv", index=False)
        write_json(output / "score_identity_checks.json", identity_checks)
        primary = [p for p in policies if float(p["delta"]) == 3 and float(p["alpha"]) == .05]
        # Descriptive full test curves have no authority to change a deployed q.
        curve_policies = [p for p in primary if p["kind"] == "threshold" and p["calibration"] == "critical"
                          and p["analysis"] in ("family_selected", "fixed_reference")]
        for policy in curve_policies:
            path = get_path(policy)
            for q in STOP_Q_GRID:
                curve_rows.append({"operator": operator, "source_policy_id": policy["policy_id"],
                    "family": policy["family"], "analysis": policy["analysis"], "model_id": policy["model_id"],
                    "acquisition": policy["acquisition"], "q_stop": q,
                    **metric_values(evaluate_paths(path, 3., q), delta=3.)})
        paired = []
        for calibration in ("critical", "worst_day_critical"):
            candidate = next(p for p in primary if p["analysis"] == "family_selected"
                             and p["family"] == "mixture_relative" and p["calibration"] == calibration)
            refs = [p for p in primary if
                    (p["analysis"] == "family_selected" and p["calibration"] == calibration and p["family"] != "mixture_relative")
                    or p["analysis"] in ("static", "fixed_budget")
                    or (p["analysis"] == "batch" and p["calibration"] == calibration)]
            paired += [(reference, candidate) for reference in refs]
        for family in ("gaussian_relative_s0.1", "mixture_relative_k4_r0.25"):
            candidate = next(p for p in primary if p["analysis"] == "fixed_reference" and p["family"] == family
                             and p["calibration"] == "critical")
            paired += [(p, candidate) for p in primary if p["analysis"] == "fixed_reference" and p["family"] == family
                       and p["calibration"] in ("path_residual", "allmask_residual")]
        for reference, candidate in paired:
            comparison = compare_policies(per_policy[reference["policy_id"]], per_policy[candidate["policy_id"]],
                                          metadata, training_cell_ids=np.unique(train["cell"]),
                                          delta=3., alpha=.05, n_bootstrap=2000, seed=20261127)
            comparisons.append({"operator": operator, "reference_policy_id": reference["policy_id"],
                                "candidate_policy_id": candidate["policy_id"],
                                "reference_family": reference["family"], "candidate_family": candidate["family"],
                                "reference_calibration": reference["calibration"],
                                "candidate_calibration": candidate["calibration"], "comparison": comparison})
        print(operator, "EVALUATED", len(policies), "policies", flush=True)
        frame = pd.DataFrame([r for r in all_metrics if r["operator"] == operator])
        print(frame.query("delta == 3 and alpha == .05 and analysis == 'family_selected'")
              [["family", "calibration", "mean_queries", "violation_rate", "violation_count"]].to_string(index=False), flush=True)
    pd.DataFrame(all_metrics).to_csv(args.output / "all_metrics.csv", index=False)
    pd.DataFrame(all_days).to_csv(args.output / "primary_per_day.csv", index=False)
    pd.DataFrame(all_strata).to_csv(args.output / "primary_cell_strata.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(args.output / "descriptive_test_curves.csv", index=False)
    write_json(args.output / "paired_comparisons.json", comparisons)
    write_json(args.output / "EVALUATION_PROVENANCE.json", {"source_seal_sha256": file_sha(ROOT / "frozen" / "SOURCE_SEAL.json"),
        "policy_sha256": file_sha(ROOT / "frozen" / "POLICIES.json"), "operators": args.operators,
        "parameters_changed_during_evaluation": False, "test_model_fitting": False,
        "A_is_development": True, "B_C_are_first_model_outcome_evaluation": True})


if __name__ == "__main__":
    main()
