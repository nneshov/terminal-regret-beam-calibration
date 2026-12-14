"""Verify that frozen validation metrics match the actual current model artifacts.

This catches, among other things, a deterministic-refit assumption that fails.
Only training/validation data are read. Nothing is selected or optimized here.
"""
from pathlib import Path
import json
import numpy as np
import joblib
from run_development import batch
from benchmark.primitives import generate_paths, evaluate_paths, replay_static, metric_values
from calibration import normalize_scales
from freeze_evaluation import fixed_depth_result, write_json, file_sha

ROOT = Path(__file__).resolve().parent


def main():
    policies = json.loads((ROOT / "frozen" / "POLICIES.json").read_text())
    checks = []
    for operator in "ABC":
        data = batch(operator, "validation")
        models, paths, batches = {}, {}, {}
        for policy in [p for p in policies if p["operator"] == operator]:
            if policy["analysis"] == "full":
                continue
            kind = policy["kind"]
            delta = float(policy["delta"])
            if kind == "static":
                result = replay_static(data, policy["subset"])
            else:
                mid = policy["model_id"]
                if mid not in models:
                    models[mid] = joblib.load(ROOT / "models" / operator / (mid + ".joblib"))
                if kind == "batch":
                    from batch_baseline import batch_predictions, evaluate_batch
                    key = (mid, int(policy["initial_count"]))
                    if key not in batches:
                        batches[key] = batch_predictions(data, models[mid], key[1])
                    result = evaluate_batch(batches[key], delta, float(policy["q_stop"]))
                else:
                    key = (mid, policy["acquisition"], float(policy["beta"]), float(policy["acquisition_delta"]))
                    if key not in paths:
                        paths[key] = normalize_scales(generate_paths(data, models[mid], key[1], key[2], key[3]))
                    if kind == "threshold":
                        result = evaluate_paths(paths[key], delta, float(policy["q_stop"]))
                    else:
                        result = fixed_depth_result(paths[key], int(policy["fixed_k"]), delta)
            met = metric_values(result, delta=delta)
            for key in ("mean_queries", "violation_rate"):
                expected = float(policy["validation_" + key])
                if abs(met[key] - expected) > 1e-12:
                    raise AssertionError(f"Frozen current-artifact mismatch {policy['policy_id']} {key}: {met[key]} != {expected}")
            checks.append({"policy_id": policy["policy_id"], "operator": operator,
                           "mean_queries": met["mean_queries"], "violation_rate": met["violation_rate"],
                           "passed": True})
        print(operator, "current artifact consistency passed", flush=True)
    write_json(ROOT / "frozen" / "VALIDATION_REPLAY_CHECK.json", {
        "passed": True, "checked_policies": len(checks), "policies_sha256": file_sha(ROOT / "frozen" / "POLICIES.json"),
        "data_access": "validation only, no test arrays", "checks": checks})


if __name__ == "__main__":
    main()
