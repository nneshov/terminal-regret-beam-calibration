"""Freeze every test policy using training/validation only.

Running this script does not unlock or read B/C test arrays. Its output is the
complete list of policies to evaluate, including negative comparisons.
"""
from __future__ import annotations
import hashlib
import json
import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from run_development import batch
from benchmark.primitives import (generate_paths, evaluate_paths, metric_values,
                                  _conditional_excess)
from calibration import (normalize_scales, critical_scores, simultaneous_path_scores,
                         rank_threshold)

ROOT = Path(__file__).resolve().parent


def serializable(obj):
    if isinstance(obj, dict):
        return {str(k): serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [serializable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return serializable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        if np.isnan(obj):
            return None
        if np.isposinf(obj):
            return "Infinity"
        if np.isneginf(obj):
            return "-Infinity"
        return float(obj)
    return obj


def write_json(path, obj):
    path.write_text(json.dumps(serializable(obj), indent=2, allow_nan=False) + "\n")


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def every_mask_scores(model, power):
    """Simultaneous residual reference across all proper anchor-containing masks."""
    n, b = power.shape
    score = np.full(n, -np.inf)
    for mask in range(1, (1 << b) - 1):
        if not mask & (1 << model.anchor):
            continue
        selected = [j for j in range(b) if mask & (1 << j)]
        observed = np.full_like(power, np.nan)
        observed[:, selected] = power[:, selected]
        best, hidden, mu, sd = _conditional_excess(model, mask, observed)
        sd = np.maximum(sd, 1e-6)
        actual = power[:, hidden] - power[np.arange(n), best, None]
        score = np.maximum(score, ((actual - mu) / sd).max(axis=1))
    return score


def fixed_depth_result(paths, k, delta):
    n, b = paths.n_rows, paths.n_beams
    order = paths.query_order.copy()
    order[:, k:] = -1
    return {"chosen": paths.prefix_choice[:, k-1].copy(),
            "cost": np.full(n, k, int), "query_order": order,
            "queried_mask": paths.prefix_masks[:, k-1].copy(),
            "regret_db": paths.prefix_regret[:, k-1].copy(),
            "n_beams": b, "delta": delta, "metadata": paths.metadata}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--revise-unsealed-for-batch", action="store_true")
    args = parser.parse_args()
    output = ROOT / "frozen"
    output.mkdir(exist_ok=True)
    destination = output / "POLICIES.json"
    if destination.exists():
        if not args.revise_unsealed_for_batch or (output / "SOURCE_SEAL.json").exists() or (ROOT / "data/locked/UNLOCK_MANIFEST.json").exists():
            raise SystemExit("Already frozen. Do not silently replace a test policy manifest.")
        revision = output / "revision_01_before_batch"
        revision.mkdir()
        for name in ("POLICIES.json", "SELECTION_INPUT_HASHES.json", "TEST_PLAN.json", "PRE_UNLOCK_SOURCE_HASHES.json", "VALIDATION_REPLAY_CHECK.json"):
            if (output / name).exists():
                (output / name).rename(revision / name)
        write_json(revision / "REVISION_REASON.json", {
            "reason": "Add a paid one-shot candidate-set comparator after literature audit and before first test evaluation",
            "B_C_test_model_outcomes_seen": False, "date": "2026-11-27"})
    policies = []
    sources = {}
    for operator in "ABC":
        val = batch(operator, "validation")
        frames = []
        for folder in ("development", "development_boosting", "development_mixture_exact"):
            path = ROOT / folder / operator / "validation_selected.csv"
            frames.append(pd.read_csv(path))
            sources[str(path.relative_to(ROOT))] = file_sha(path)
        combined = pd.concat(frames, ignore_index=True)
        chosen = []
        for _, group in combined.groupby(["family", "calibration", "delta", "alpha"], sort=True):
            feasible = group[group.violation_rate <= group.alpha + 1e-12]
            if not len(feasible):
                feasible = group
            chosen.append(feasible.sort_values(["mean_queries", "violation_rate", "mean_regret_db"],
                                               kind="stable").iloc[0])
        selected = pd.DataFrame(chosen)
        for r in selected.to_dict("records"):
            policies.append({"operator": operator, "kind": "threshold",
                "analysis": "family_selected", "family": r["family"],
                "model_id": r["model_id"], "acquisition": r["acquisition"],
                "beta": r["beta"], "acquisition_delta": r["acquisition_delta"],
                "calibration": r["calibration"], "delta": r["delta"], "alpha": r["alpha"],
                "q_stop": r["q_stop"], "validation_mean_queries": r["mean_queries"],
                "validation_violation_rate": r["violation_rate"]})
        batch_path = ROOT / "development_batch" / operator / "validation_selected.json"
        sources[str(batch_path.relative_to(ROOT))] = file_sha(batch_path)
        for r in json.loads(batch_path.read_text()):
            policies.append({"operator": operator, "kind": "batch", "analysis": "batch",
                "family": r["family"], "model_id": r["model_id"], "initial_count": int(r["initial_count"]),
                "calibration": r["calibration"], "delta": float(r["delta"]), "alpha": float(r["alpha"]),
                "q_stop": r["q_stop"], "validation_mean_queries": r["mean_queries"],
                "validation_violation_rate": r["violation_rate"]})
        static_path = ROOT / "development" / operator / "static_validation_selected.csv"
        sources[str(static_path.relative_to(ROOT))] = file_sha(static_path)
        for r in pd.read_csv(static_path).to_dict("records"):
            policies.append({"operator": operator, "kind": "static", "analysis": "static",
                "family": r["family"], "calibration": "validation_size", "delta": r["delta"],
                "alpha": r["alpha"], "subset": json.loads(r["subset"]),
                "validation_mean_queries": r["mean_queries"],
                "validation_violation_rate": r["violation_rate"]})
        for delta in (1., 3., 6.):
            for alpha in (.01, .05, .1):
                policies.append({"operator": operator, "kind": "static", "analysis": "full",
                    "family": "full_scan", "calibration": "none", "delta": delta, "alpha": alpha,
                    "subset": list(range(val["powers"].shape[1]))})
        model_cache, path_cache = {}, {}
        def get_path(model_id, acquisition, beta, acquisition_delta):
            key = (model_id, acquisition, beta, acquisition_delta)
            if key not in path_cache:
                if model_id not in model_cache:
                    model_cache[model_id] = joblib.load(ROOT / "models" / operator / (model_id + ".joblib"))
                path_cache[key] = normalize_scales(generate_paths(val, model_cache[model_id], acquisition,
                                                                  beta, acquisition_delta))
            return path_cache[key]
        # No calibration-selected model in these paired calibration ablations.
        for model_id in ("gaussian_relative_s0.1", "mixture_relative_k4_r0.25"):
            paths = get_path(model_id, "ucb", 1., 0.)
            residual = simultaneous_path_scores(paths, val["powers"])
            allmask = every_mask_scores(model_cache[model_id], val["powers"]) if model_id.startswith("gaussian") else None
            if allmask is not None and np.any(residual > allmask + 1e-7):
                raise AssertionError("Path residual exceeds all-mask residual")
            for delta in (1., 3., 6.):
                critical = critical_scores(paths, delta)
                for alpha in (.01, .05, .1):
                    qs = {"critical": rank_threshold(critical, alpha),
                          "path_residual": rank_threshold(residual, alpha),
                          "worst_day_critical": max(rank_threshold(critical[val["date"] == d], alpha)
                                                   for d in np.unique(val["date"]))}
                    if allmask is not None:
                        qs["allmask_residual"] = rank_threshold(allmask, alpha)
                    for calibration, q in qs.items():
                        metrics = metric_values(evaluate_paths(paths, delta, q), delta=delta)
                        policies.append({"operator": operator, "kind": "threshold", "analysis": "fixed_reference",
                            "family": model_id, "model_id": model_id, "acquisition": "ucb", "beta": 1.,
                            "acquisition_delta": 0., "calibration": calibration, "delta": delta,
                            "alpha": alpha, "q_stop": q, "validation_mean_queries": metrics["mean_queries"],
                            "validation_violation_rate": metrics["violation_rate"]})
        # Strong fixed-budget adaptive-query baseline, tuned with the same model grid.
        all_rows = pd.concat([pd.read_csv(ROOT / folder / operator / "validation_results.csv")
                              for folder in ("development", "development_boosting", "development_mixture_exact")], ignore_index=True)
        candidates = []
        config_cols = ["family", "model_id", "acquisition", "beta", "acquisition_delta", "delta", "configuration_order"]
        for spec in all_rows[config_cols].drop_duplicates().to_dict("records"):
            if spec["family"] == "gaussian_fixedrank":
                continue
            paths = get_path(spec["model_id"], spec["acquisition"], spec["beta"], spec["acquisition_delta"])
            for k in range(1, paths.n_beams + 1):
                met = metric_values(fixed_depth_result(paths, k, spec["delta"]), delta=spec["delta"])
                candidates.append({**spec, "fixed_k": k, **met})
        c = pd.DataFrame(candidates)
        for (family, delta), group in c.groupby(["family", "delta"], sort=True):
            for alpha in (.01, .05, .1):
                valid = group[group.violation_rate <= alpha]
                best = valid.sort_values(["mean_queries", "violation_rate", "mean_regret_db", "configuration_order"]).iloc[0].to_dict()
                policies.append({"operator": operator, "kind": "fixed_budget", "analysis": "fixed_budget",
                    "family": family, "model_id": best["model_id"], "acquisition": best["acquisition"],
                    "beta": best["beta"], "acquisition_delta": best["acquisition_delta"],
                    "calibration": "validation_budget", "delta": delta, "alpha": alpha,
                    "fixed_k": int(best["fixed_k"]), "validation_mean_queries": best["mean_queries"],
                    "validation_violation_rate": best["violation_rate"]})
        print(operator, "policies frozen", sum(x["operator"] == operator for x in policies), flush=True)
    for i, p in enumerate(policies):
        p["policy_id"] = f"p{i:04d}"
    write_json(destination, policies)
    write_json(output / "SELECTION_INPUT_HASHES.json", sources)
    write_json(output / "TEST_PLAN.json", {
        "date": "2026-11-27", "status": "written before unlocking B/C test",
        "primary_objective": {"delta_db": 3, "alpha": .05},
        "fresh_confirmation": ["B", "C"], "A_status": "development, including earlier test",
        "primary_candidate": "family_selected mixture_relative critical",
        "predeclared_robustness_candidate": "family_selected mixture_relative worst_day_critical",
        "matched_competitors": "Gaussian absolute/relative and masked boosting with the same calibration, plus trained static and fixed-budget adaptive policies",
        "same_path_ablation": "fixed Gaussian relative shrinkage0.1 UCB beta1 and fixed GMM4 reg0.25 UCB beta1; no validation model selection",
        "risk_assessment": "Report each operator and date separately. A test violation rate above alpha is a transfer failure at that objective, even if cost falls. Do not declare cost/risk dominance from cheaper but riskier policies.",
        "success_interpretation": "A supported practical contribution requires held-out cost reduction together with an acceptable measured delta-violation rate and explicit comparisons to direct empirical CRC tuning. No statistical firstness or general future-day guarantee follows from these data.",
        "sensitivity": "All frozen delta={1,3,6}, alpha={.01,.05,.1} policies are reported; none may replace a failed primary objective without being labelled secondary.",
        "curves": "For fixed-reference and validation-selected primary paths, q-grid outcomes may be plotted descriptively; the test curve may not select the deployed threshold.",
        "clustering": "Paired physical-cell cluster bootstrap, conditional on the observed days; per-day and unseen-training-cell strata; no row-IID significance claim.",
        "implementation_correction": "All deployed q are constrained to q>=0. The earlier protocol's allowance of negative exact thresholds was not used. This does not change any generated validation result.",
        "additional_baseline": "Fixed-budget adaptive acquisition uses the same frozen model/acquisition grid, with budget and configuration selected on validation only.",
        "pre_unlock_acquisition_amendment": "The GMM grid also includes exact component-weighted EI and EI-delta as stronger Bayesian acquisition adapters. Earlier ei/ei_delta are explicitly moment-matched heuristics. This was added before any B/C test modeling, after code/literature audit, and selected on validation by the same rule.",
        "pre_unlock_batch_amendment": "The final unsealed revision adds a calibrated one-shot candidate set after one or two paid initial ranked beams, using the same Gaussian/GMM/boosting models. This is a scalar-RSRP/dB-loss adapter inspired by candidate-set CRC, not an exact SCAN-BEST reproduction. Its models, initial count and thresholds are validation-selected before test.",
        "locked_data_hashes_source": "data/file_catalog.json",
        "no_post_test_tuning": True
    })
    code_paths = ["freeze_evaluation.py", "run_development.py", "run_evaluation.py", "calibration.py",
                  "mixture_model.py", "learned_baseline.py", "benchmark/primitives.py", "evaluation_helpers.py",
                  "data/dataset_io.py", "RESEARCH_PROTOCOL.json", "frozen/TEST_PLAN.json", "data/file_catalog.json"]
    absent = [p for p in code_paths if not (ROOT / p).exists()]
    if absent:
        print("Policies fixed. Final source hash seal pending:", absent, flush=True)
    write_json(output / "PRE_UNLOCK_SOURCE_HASHES.json", {p: file_sha(ROOT / p) for p in code_paths if (ROOT / p).exists()})


if __name__ == "__main__":
    main()
