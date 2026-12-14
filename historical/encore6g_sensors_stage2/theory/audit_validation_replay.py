"""Replay saved validation choices against current artifacts; never load test."""
from pathlib import Path
import hashlib
import json
import sys
import time
sys.dont_write_bytecode = True
STAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE))

import joblib
import numpy as np
import pandas as pd
from run_development import batch
from benchmark.primitives import generate_paths, evaluate_paths, metric_values
from calibration import normalize_scales


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started = time.monotonic()
    comparisons, references, operator_reports = 0, {}, []
    keys = ["n", "mean_queries", "violation_rate", "violation_count",
            "mean_regret_db", "p95_regret_db", "max_regret_db"]
    for operator in "ABC":
        data = batch(operator, "validation")
        models, paths = {}, {}
        checked_rows = 0
        for folder in ("development", "development_boosting", "development_mixture_exact"):
            source = STAGE / folder / operator / "validation_selected.csv"
            references[str(source.relative_to(STAGE))] = sha(source)
            frame = pd.read_csv(source)
            for row in frame.to_dict("records"):
                model_id = row["model_id"]
                if model_id not in models:
                    path = STAGE / "models" / operator / (model_id + ".joblib")
                    references[str(path.relative_to(STAGE))] = sha(path)
                    models[model_id] = joblib.load(path)
                path_key = (model_id, row["acquisition"], float(row["beta"]),
                            float(row["acquisition_delta"]))
                if path_key not in paths:
                    paths[path_key] = normalize_scales(generate_paths(
                        data, models[model_id], row["acquisition"], float(row["beta"]),
                        float(row["acquisition_delta"])))
                result = evaluate_paths(paths[path_key], float(row["delta"]), float(row["q_stop"]))
                actual = metric_values(result, delta=float(row["delta"]))
                for name in keys:
                    if not np.isclose(actual[name], row[name], atol=1e-10, rtol=1e-10):
                        raise AssertionError(json.dumps(dict(
                            operator=operator, source=folder, model_id=model_id,
                            acquisition=row["acquisition"], beta=row["beta"],
                            delta=row["delta"], alpha=row["alpha"],
                            calibration=row["calibration"], metric=name,
                            expected=row[name], actual=actual[name])))
                    comparisons += 1
                checked_rows += 1
        operator_reports.append(dict(operator=operator, validation_rows=len(data["powers"]),
                                     checked_selected_rows=checked_rows,
                                     current_models=len(models), distinct_paths=len(paths)))
        print(operator_reports[-1], flush=True)
    # Confirm that a concurrent developer did not change any checked artifact.
    for relative, expected in references.items():
        if sha(STAGE / relative) != expected:
            raise AssertionError("Artifact changed during audit: " + relative)
    report = dict(status="passed", model_refitting=False, test_data_loaded=False,
                  prior_thresholds_changed=False, checked_metric_comparisons=comparisons,
                  operators=operator_reports, input_hashes=references,
                  elapsed_seconds=time.monotonic() - started)
    destination = Path(__file__).resolve().parent / "VALIDATION_REPLAY_AUDIT.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print("All saved validation-selected metrics reproduced using current artifacts.", flush=True)


if __name__ == "__main__":
    main()
