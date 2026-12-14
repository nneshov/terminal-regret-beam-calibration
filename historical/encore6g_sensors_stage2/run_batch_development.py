"""Validation-only development of the one-shot candidate-set adapter.

All models are loaded from existing joblib files. This script does not fit or
rewrite any model, never loads a test split, and creates no unlock manifest.
Selection and threshold calibration use the same validation data, so these
outputs are empirical development choices, not independent calibration claims.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import argparse
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from data.dataset_io import load_split
from benchmark.primitives import metric_values
from run_development import model_specs
from batch_baseline import (batch_predictions, evaluate_batch,
                            calibrated_batch_threshold, assert_batch_score_identity,
                            run_self_checks)

ROOT = Path(__file__).resolve().parent
DELTAS = (1., 3., 6.)
ALPHAS = (.01, .05, .1)
INITIAL_COUNTS = (1, 2)
MODES = ("critical", "worst_day_critical")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def run_operator(operator, output):
    target = Path(output) / operator
    target.mkdir(parents=True, exist_ok=True)
    # Literal validation split is intentional; there is no test-split argument.
    raw = load_split(operator, "validation")
    data = {"powers": raw["power"], "date": raw["date"], "cell": raw["cell_id"],
            "measurement_id": raw["measurement_id"], "row_id": raw["row_id"]}
    specs = model_specs(("gaussian", "mixture", "boosting"))
    if len(specs) != 15:
        raise AssertionError("Expected six Gaussian, eight mixture and one boosting model")
    rows, model_sources, checks = [], [], []
    counter = 0
    for spec in specs:
        model_path = ROOT / "models" / operator / f"{spec['id']}.joblib"
        metadata_path = model_path.with_suffix(".json")
        model_hash = _sha(model_path)
        fit_metadata = json.loads(metadata_path.read_text())
        if fit_metadata.get("model_sha256") != model_hash:
            raise ValueError(f"Model hash differs from saved training metadata: {model_path}")
        model = joblib.load(model_path)
        model_sources.append({"model_id": spec["id"], "family": spec["family"],
                              "sha256": model_hash, "path": str(model_path.relative_to(ROOT))})
        for initial_count in INITIAL_COUNTS:
            started = time.perf_counter()
            trace = batch_predictions(data, model, initial_count)
            prediction_seconds = time.perf_counter() - started
            base = {"operator": operator, "kind": "batch", "family": spec["family"],
                    "model_id": spec["id"], "initial_count": initial_count,
                    "acquisition": "one_shot_candidate_set", "beta": 0.,
                    "acquisition_delta": 0., "configuration_order": counter,
                    "prediction_seconds": prediction_seconds,
                    "model_sha256": model_hash}
            counter += 1
            for delta in DELTAS:
                check = assert_batch_score_identity(trace, delta)
                checks.append({"model_id": spec["id"], "initial_count": initial_count,
                               "delta": delta, **check})
                for alpha in ALPHAS:
                    for mode in MODES:
                        q, _ = calibrated_batch_threshold(trace, delta=delta, alpha=alpha, mode=mode)
                        result = evaluate_batch(trace, delta, q)
                        metrics = metric_values(result, delta=delta)
                        if metrics["violation_rate"] > alpha + 1e-12:
                            raise AssertionError("Calibrated validation risk exceeds its target")
                        rows.append({**base, "calibration": mode, "delta": delta,
                                     "alpha": alpha, "q_stop": q, "q_index": -1, **metrics})
        if _sha(model_path) != model_hash:
            raise AssertionError("A fitted model was modified during batch development")
        primary = [r for r in rows if r["model_id"] == spec["id"]
                   and r["delta"] == 3. and r["alpha"] == .05 and r["calibration"] == "critical"]
        print(operator, spec["id"], [(r["initial_count"], round(r["mean_queries"], 4),
               round(r["violation_rate"], 6)) for r in primary], flush=True)
        pd.DataFrame(rows).to_csv(target / "validation_results.csv", index=False)

    frame = pd.DataFrame(rows)
    selections = []
    for key, group in frame.groupby(["family", "calibration", "delta", "alpha"], sort=True):
        feasible = group[group.violation_rate <= float(key[-1]) + 1e-12]
        if feasible.empty:
            raise AssertionError(f"No feasible calibrated validation policy for {key}")
        best = feasible.sort_values(["mean_queries", "violation_rate", "mean_regret_db",
                                     "configuration_order"], kind="stable").iloc[0]
        selections.append(best.to_dict())
    pd.DataFrame(selections).to_csv(target / "validation_selected.csv", index=False)
    _save_json(target / "validation_selected.json", selections)
    _save_json(target / "VALIDATION_VERIFICATION.json", {
        "operator": operator, "split": "validation", "n_rows": len(raw["power"]),
        "n_beams": raw["power"].shape[1], "dates": np.unique(raw["date"]).tolist(),
        "models_loaded": len(specs), "models_fitted": 0, "test_data_accessed": False,
        "configurations": counter, "result_rows": len(rows), "selected_rows": len(selections),
        "identity_comparisons": sum(item["comparisons"] for item in checks),
        "identity_checks": checks, "model_sources": model_sources,
        "selection_rule": "Within model family/calibration/delta/alpha: feasible risk, then minimum mean queries, violation rate, mean regret, configuration order",
        "interpretation": "Empirical choices: validation data both calibrates q and selects configuration",
    })
    print("COMPLETED_BATCH", operator, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operators", nargs="+", choices=("A", "B", "C"), default=["A", "B", "C"])
    parser.add_argument("--output", type=Path, default=ROOT / "development_batch")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checks = run_self_checks()
    _save_json(args.output / "SYNTHETIC_VERIFICATION.json", checks)
    started = time.perf_counter()
    for operator in args.operators:
        run_operator(operator, args.output)
    _save_json(args.output / "RUN_MANIFEST.json", {
        "operators": args.operators, "data_splits_loaded": ["validation"],
        "models_fitted": 0, "test_data_accessed": False, "initial_counts": INITIAL_COUNTS,
        "deltas": DELTAS, "alphas": ALPHAS, "calibration_modes": MODES,
        "model_grid": "6 Gaussian + 8 relative GMM + 1 masked boosting, existing fitted models",
        "source_sha256": {name: _sha(ROOT / name) for name in
                          ("batch_baseline.py", "run_batch_development.py", "calibration.py",
                           "benchmark/primitives.py", "run_development.py")},
        "elapsed_seconds": time.perf_counter() - started,
        "not_reproduction": "One-shot candidate-set adapter inspired by SCAN-BEST; scalar paid power inputs and dB regret replace the original sub-6 GHz channel input and rate loss",
    })


if __name__ == "__main__":
    main()
