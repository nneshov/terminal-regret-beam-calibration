"""Training/validation only. B/C test arrays are never loaded by this script."""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np
import pandas as pd
import joblib
from data.dataset_io import load_split
from benchmark.primitives import (fit_gaussian, generate_paths, evaluate_paths, metric_values,
                                  train_optimal_subsets, replay_static, STOP_Q_GRID)
from mixture_model import fit_mixture
from calibration import (critical_scores, simultaneous_path_scores, rank_threshold,
                         calibrated_threshold, assert_score_identity, normalize_scales)

ROOT = Path(__file__).resolve().parent


def batch(operator, split, allow_locked=False):
    raw = load_split(operator, split, allow_locked=allow_locked)
    return {"powers": raw["power"], "date": raw["date"], "cell": raw["cell_id"],
            "measurement_id": raw["measurement_id"], "row_id": raw["row_id"]}


def model_specs(families):
    specs = []
    if "gaussian" in families:
        for relative in (False, True):
            for shrinkage in (.01, .1, .3):
                family = "gaussian_relative" if relative else "gaussian_absolute"
                specs.append({"id": f"{family}_s{shrinkage:g}", "family": family,
                              "kind": "gaussian", "relative": relative, "shrinkage": shrinkage})
    if "mixture" in families or "mixture_exact" in families:
        for components in (1, 2, 4, 8):
            for reg in (.25, 1.):
                specs.append({"id": f"mixture_relative_k{components}_r{reg:g}", "family": "mixture_relative",
                              "kind": "mixture", "components": components, "reg_covar": reg,
                              "exact_acquisition_only": "mixture_exact" in families})
    if "boosting" in families:
        specs.append({"id": "masked_boosting", "family": "masked_boosting", "kind": "boosting"})
    return specs


def fit_one(spec, train):
    if spec["kind"] == "gaussian":
        return fit_gaussian(train, relative=spec["relative"], shrinkage=spec["shrinkage"])
    if spec["kind"] == "mixture":
        return fit_mixture(train["powers"], components=spec["components"], reg_covar=spec["reg_covar"])
    if spec["kind"] == "boosting":
        from learned_baseline import fit_masked_booster
        return fit_masked_booster(train, n_threads=2)
    raise ValueError(spec)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def run_operator(operator, families, output):
    target = output / operator
    target.mkdir(parents=True, exist_ok=True)
    models_dir = ROOT / "models" / operator
    models_dir.mkdir(parents=True, exist_ok=True)
    train, val = batch(operator, "train"), batch(operator, "validation")
    rows, grid, model_log = [], [], []
    specs = model_specs(families)
    counter = 0
    for model_index, spec in enumerate(specs):
        started = time.perf_counter()
        model_path = models_dir / (spec["id"] + ".joblib")
        model = fit_one(spec, train)
        joblib.dump(model, model_path)
        fit_seconds = time.perf_counter() - started
        save_json(models_dir / (spec["id"] + ".json"), {**spec, "operator": operator,
                  "training_rows": len(train["powers"]), "fit_seconds": fit_seconds,
                  "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                  "fit_info": getattr(model, "fit_info", {})})
        model_log.append({**spec, "fit_seconds": fit_seconds})
        acquisition_specs = [("ucb", 1., None), ("ei", 1., None)]
        if spec.get("exact_acquisition_only", False):
            acquisition_specs = [("mixture_ei", 1., None)]
            acquisition_specs += [("mixture_ei_delta", 1., delta) for delta in (1., 3., 6.)]
        elif spec["kind"] == "boosting":
            acquisition_specs = [("ucb", 0., None), ("ucb", 1., None)]
        else:
            acquisition_specs += [("ei_delta", 1., delta) for delta in (1., 3., 6.)]
        # Necessary ablation: changing only the query order, with a fixed model.
        if spec["id"] == "gaussian_relative_s0.1":
            acquisition_specs.append(("fixedrank", 1., None))
        for acquisition, beta, acquisition_delta in acquisition_specs:
            start = time.perf_counter()
            paths = generate_paths(val, model, acquisition, beta,
                                   acquisition_delta=0. if acquisition_delta is None else acquisition_delta)
            normalize_scales(paths)
            seconds = time.perf_counter() - start
            deltas = (1., 3., 6.) if acquisition_delta is None else (acquisition_delta,)
            family = spec["family"] if acquisition != "fixedrank" else "gaussian_fixedrank"
            base = {"operator": operator, "model_id": spec["id"], "family": family,
                    "acquisition": acquisition, "beta": beta,
                    "acquisition_delta": 0. if acquisition_delta is None else acquisition_delta,
                    "path_seconds": seconds, "configuration_order": counter}
            counter += 1
            path_score = simultaneous_path_scores(paths, val["powers"])
            for delta in deltas:
                c = critical_scores(paths, delta)
                if np.any(c > path_score + 1e-7):
                    raise AssertionError("Task-specific score must not exceed simultaneous residual")
                if delta == 3:
                    assert_score_identity(paths, delta)
                q_grid_rows = []
                for iq, q in enumerate(STOP_Q_GRID):
                    met = metric_values(evaluate_paths(paths, delta, q), delta=delta)
                    row = {**base, "delta": delta, "q_stop": q, "q_index": iq, **met}
                    grid.append(row); q_grid_rows.append(row)
                for alpha in (.01, .05, .1):
                    valid = [r for r in q_grid_rows if r["violation_rate"] <= alpha]
                    chosen = min(valid, key=lambda r: (r["mean_queries"], r["violation_rate"], r["mean_regret_db"], r["q_index"]))
                    rows.append({**chosen, "alpha": alpha, "calibration": "validation_grid"})
                    for mode in ("critical", "path_residual", "worst_day_critical"):
                        if mode == "critical":
                            q = rank_threshold(c, alpha)
                        elif mode == "path_residual":
                            q = rank_threshold(path_score, alpha)
                        else:
                            q = max(rank_threshold(c[val["date"] == day], alpha) for day in np.unique(val["date"]))
                        met = metric_values(evaluate_paths(paths, delta, q), delta=delta)
                        rows.append({**base, "delta": delta, "alpha": alpha, "calibration": mode,
                                     "q_stop": q, "q_index": -1, **met})
            if operator == "A" and spec["id"] in ("gaussian_relative_s0.1", "mixture_relative_k4_r0.25") and acquisition == "ucb":
                np.savez_compressed(target / (spec["id"] + "_critical_scores.npz"),
                                    score=critical_scores(paths, 3), path_score=path_score,
                                    date=val["date"], cell=val["cell"])
        pd.DataFrame(rows).to_csv(target / "validation_results.csv", index=False)
        pd.DataFrame(grid).to_csv(target / "validation_grid.csv", index=False)
        save_json(target / "models.json", model_log)
        brief = [r for r in rows if r["model_id"] == spec["id"] and r["delta"] == 3 and r["alpha"] == .05 and r["calibration"] == "critical"]
        print(operator, spec["id"], f"fit={fit_seconds:.2f}s", [(r["acquisition"], round(r["mean_queries"], 3), round(r["violation_rate"], 4)) for r in brief], flush=True)
    # Static models use training-only subset identification and validation-only size.
    static_rows = []
    for delta in (1., 3., 6.):
        subsets, candidates = train_optimal_subsets(train, delta)
        save_json(target / f"training_subsets_delta{delta:g}.json", candidates)
        rank = np.argsort(-train["powers"].mean(axis=0), kind="stable")
        for family in ("optimal_training_static", "training_rank_static"):
            candidates = []
            for size in range(1, train["powers"].shape[1] + 1):
                subset = subsets[size] if family == "optimal_training_static" else tuple(rank[:size].tolist())
                result = replay_static(val, subset)
                candidates.append({"operator": operator, "family": family, "delta": delta,
                                   "subset": json.dumps(subset), **metric_values(result, delta=delta)})
            for alpha in (.01, .05, .1):
                feasible = [r for r in candidates if r["violation_rate"] <= alpha]
                chosen = min(feasible, key=lambda r: (r["mean_queries"], r["violation_rate"], r["mean_regret_db"]))
                static_rows.append({**chosen, "alpha": alpha})
    pd.DataFrame(static_rows).to_csv(target / "static_validation_selected.csv", index=False)
    # Family selection is empirical, since this same validation set sets q.
    frame = pd.DataFrame(rows)
    selections = []
    for key, group in frame.groupby(["family", "calibration", "delta", "alpha"], sort=True):
        feasible = group[group.violation_rate <= float(key[-1]) + 1e-12]
        if len(feasible):
            best = feasible.sort_values(["mean_queries", "violation_rate", "mean_regret_db", "configuration_order"]).iloc[0]
        else:
            best = group.sort_values(["violation_rate", "mean_queries", "configuration_order"]).iloc[0]
        selections.append(best.to_dict())
    pd.DataFrame(selections).to_csv(target / "validation_selected.csv", index=False)
    save_json(target / "validation_selected.json", selections)
    print("COMPLETED", operator, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operators", nargs="+", default=["A", "B", "C"])
    parser.add_argument("--families", nargs="+", default=["gaussian", "mixture"])
    parser.add_argument("--output", type=Path, default=ROOT / "development")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for operator in args.operators:
        run_operator(operator, args.families, args.output)


if __name__ == "__main__":
    main()
