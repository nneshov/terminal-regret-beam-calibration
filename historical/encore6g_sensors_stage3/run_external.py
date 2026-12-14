"""Prospectively fixed external study. Preparation never opens scenario8 test."""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
import joblib
from data_access import load_split
from generalized_replay import (fit_gaussian, generate_paths, evaluate_paths, critical_scores,
                                simultaneous_path_scores, rank_threshold, metric_values)
from general_mixture import fit_mixture
from external_comparators import (batch_predictions, evaluate_batch, batch_critical_scores,
                                 rank_trace, train_greedy_coverage_rank, fixed_budget_result,
                                 group_max_scores, rank_budget)

ROOT = Path(__file__).resolve().parent
DELTAS = (1., 3., 6.)
ALPHAS = (.01, .05, .1)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        if np.isnan(obj): return None
        if np.isposinf(obj): return "Infinity"
        if np.isneginf(obj): return "-Infinity"
        return float(obj)
    if isinstance(obj, np.bool_): return bool(obj)
    return obj


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), indent=2, allow_nan=False) + "\n")


def batch(scenario, split, allow_locked=False):
    data = load_split(scenario, split, allow_locked=allow_locked)
    data["session"] = data["sequence_id"]
    return data


def metrics(result, data, delta):
    base = metric_values(result, delta=delta)
    fail = result["regret_db"] > delta + 1e-7
    groups = np.unique(data["sequence_id"])
    group_failed = [bool(fail[data["sequence_id"] == g].any()) for g in groups]
    group_cost = [float(result["cost"][data["sequence_id"] == g].mean()) for g in groups]
    return {**base, "n_rows": len(fail), "n_sequences": len(groups),
            "row_violation_rate": float(fail.mean()), "row_violation_count": int(fail.sum()),
            "sequence_failure_rate": float(np.mean(group_failed)), "sequence_failure_count": int(np.sum(group_failed)),
            "sequence_balanced_mean_queries": float(np.mean(group_cost)),
            "full_scan_fraction": float(np.mean(result["cost"] == data["n_beams"])),
            "p99_regret_db": float(np.quantile(result["regret_db"], .99))}


def sufficient_costs(trace, delta):
    good = trace.prefix_regret <= delta + 1e-7
    if not good[:, -1].all():
        raise AssertionError("Full scan must be sufficient")
    return trace.prefix_cost[np.argmax(good, axis=1)]


def aggregate(scores, data, unit):
    return group_max_scores(scores, data["sequence_id"]) if unit == "sequence" else scores


def prepare(scenarios):
    target = ROOT / "frozen"
    if (target / "POLICIES.json").exists():
        raise RuntimeError("External policies already fixed; do not silently overwrite")
    policies, model_meta, cal_rows = [], [], []
    score_arrays = {}
    for scenario in scenarios:
        train, cal = batch(scenario, "train"), batch(scenario, "calibration")
        models_dir = ROOT / "models" / str(scenario)
        models_dir.mkdir(parents=True, exist_ok=True)
        models = {}
        for mid in ("gaussian_relative", "gmm4_relative"):
            start = time.perf_counter()
            model = (fit_gaussian(train, relative=True, shrinkage=.1) if mid.startswith("gaussian")
                     else fit_mixture(train["powers"], components=4, reg_covar=.25, seed=20261127))
            model_file = models_dir / (mid + ".joblib")
            joblib.dump(model, model_file)
            models[mid] = model
            model_meta.append({"scenario": scenario, "model_id": mid, "train_rows": len(train["powers"]),
                               "train_sequences": len(np.unique(train["sequence_id"])),
                               "model_sha256": sha(model_file), "fit_seconds": time.perf_counter()-start,
                               "fit_info": getattr(model, "fit_info", {})})
            start = time.perf_counter()
            path = generate_paths(cal, model, "ucb", 1., max_adaptive_queries=16)
            print("CALIBRATION PATH", scenario, mid, round(time.perf_counter()-start, 3), "seconds", flush=True)
            residual = simultaneous_path_scores(path, cal)
            bt = batch_predictions(cal, model, initial_count=2)
            for delta in DELTAS:
                critical = critical_scores(path, delta)
                if np.any(critical > residual + 1e-7):
                    raise AssertionError("Critical/path ordering")
                batch_scores = batch_critical_scores(bt, delta)
                required = sufficient_costs(path, delta)
                for unit in ("sequence", "row"):
                    c, s, bc, need = [aggregate(x, cal, unit) for x in (critical, residual, batch_scores, required)]
                    score_arrays[f"s{scenario}_{mid}_d{delta:g}_{unit}_critical"] = c
                    score_arrays[f"s{scenario}_{mid}_d{delta:g}_{unit}_path"] = s
                    for alpha in ALPHAS:
                        base = {"scenario": scenario, "model_id": mid, "delta": delta, "alpha": alpha,
                                "calibration_unit": unit, "calibration_units": len(c)}
                        for mode, scores in (("critical", c), ("path_residual", s)):
                            q = rank_threshold(scores, alpha)
                            p = {**base, "kind": "sequential", "calibration": mode, "q_stop": q}
                            result = evaluate_paths(path, delta, q)
                            p["calibration_metrics"] = metrics(result, cal, delta)
                            policies.append(p)
                        q = rank_threshold(bc, alpha)
                        p = {**base, "kind": "batch", "calibration": "critical", "initial_count": 2, "q_stop": q}
                        p["calibration_metrics"] = metrics(evaluate_batch(bt, delta, q), cal, delta)
                        policies.append(p)
                        budget = rank_budget(need, alpha, cal["n_beams"])
                        p = {**base, "kind": "fixed_budget", "calibration": "sufficient_cost_rank", "budget": budget}
                        p["calibration_metrics"] = metrics(fixed_budget_result(path, budget, delta), cal, delta)
                        policies.append(p)
            del path, bt
        training_rank = np.argsort(-train["powers"].mean(axis=0), kind="stable")
        for delta in DELTAS:
            for name, rank in (("training_mean_rank", training_rank),
                               ("training_greedy_rank", train_greedy_coverage_rank(train, delta))):
                rt = rank_trace(cal, rank)
                required = sufficient_costs(rt, delta)
                for unit in ("sequence", "row"):
                    need = aggregate(required, cal, unit)
                    for alpha in ALPHAS:
                        budget = rank_budget(need, alpha, cal["n_beams"])
                        p = {"scenario": scenario, "model_id": name, "kind": "static", "delta": delta, "alpha": alpha,
                             "calibration_unit": unit, "calibration_units": len(need), "calibration": "sufficient_cost_rank",
                             "rank": rank.tolist(), "budget": budget}
                        p["calibration_metrics"] = metrics(fixed_budget_result(rt, budget, delta), cal, delta)
                        policies.append(p)
            for alpha in ALPHAS:
                p = {"scenario": scenario, "model_id": "full_scan", "kind": "full", "delta": delta, "alpha": alpha,
                     "calibration_unit": "none", "calibration": "none", "budget": cal["n_beams"],
                     "rank": list(range(cal["n_beams"]))}
                p["calibration_metrics"] = metrics(fixed_budget_result(rank_trace(cal, p["rank"]), p["budget"], delta), cal, delta)
                policies.append(p)
        print("PREPARED", scenario, "no confirmatory test powers accessed", flush=True)
    for i, p in enumerate(policies):
        p["policy_id"] = f"e{i:04d}"
        metric = p["calibration_metrics"]
        key = "sequence_failure_rate" if p["calibration_unit"] == "sequence" else "row_violation_rate"
        if metric[key] > p["alpha"] + 1e-12:
            raise AssertionError("Calibration policy exceeds its own frozen unit target")
        cal_rows.append({**{k:v for k,v in p.items() if k not in ("calibration_metrics", "rank")}, **metric})
    dump(target / "POLICIES.json", policies)
    dump(target / "MODEL_METADATA.json", model_meta)
    np.savez_compressed(target / "calibration_scores.npz", **score_arrays)
    pd.DataFrame(cal_rows).to_csv(target / "calibration_metrics.csv", index=False)
    print("FROZEN EXTERNAL POLICIES", len(policies), sha(target / "POLICIES.json"), flush=True)


def verify_seal():
    seal_path = ROOT / "frozen/SOURCE_SEAL.json"
    state = json.loads(seal_path.read_text())
    unlock = json.loads((ROOT / "data/TEST_UNLOCK.json").read_text())
    if unlock.get("model_policy_seal_sha256") != sha(seal_path):
        raise RuntimeError("Test unlock does not identify the actual sealed source/model/policy set")
    for relative, expected in state["hashes"].items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError("Frozen input changed: " + relative)
    return state


def evaluate(scenarios):
    verify_seal()
    policies = json.loads((ROOT / "frozen/POLICIES.json").read_text())
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    if (output / "all_metrics.csv").exists():
        raise RuntimeError("External test already evaluated; preserve original results")
    rows, sequence_rows, checks = [], [], []
    for scenario in scenarios:
        data = batch(scenario, "test", allow_locked=(scenario == 8))
        model_cache, path_cache, batch_cache, rank_cache = {}, {}, {}, {}
        outcomes = {}
        def get_model(mid):
            if mid not in model_cache:
                model_cache[mid] = joblib.load(ROOT / "models" / str(scenario) / (mid + ".joblib"))
            return model_cache[mid]
        def get_path(mid):
            if mid not in path_cache:
                t = time.perf_counter()
                path_cache[mid] = generate_paths(data, get_model(mid), "ucb", 1., max_adaptive_queries=16)
                print("TEST PATH", scenario, mid, round(time.perf_counter()-t, 3), "seconds", flush=True)
            return path_cache[mid]
        for p in [p for p in policies if p["scenario"] == scenario]:
            mid, kind, delta = p["model_id"], p["kind"], p["delta"]
            if kind == "sequential":
                result = evaluate_paths(get_path(mid), delta, float(p["q_stop"]))
                predicted_fail = float(p["q_stop"]) <= critical_scores(get_path(mid), delta)
                actual_fail = result["regret_db"] > delta + 1e-7
                if not np.array_equal(predicted_fail, actual_fail):
                    raise AssertionError("External critical-score identity mismatch")
            elif kind == "batch":
                if mid not in batch_cache:
                    batch_cache[mid] = batch_predictions(data, get_model(mid), initial_count=2)
                result = evaluate_batch(batch_cache[mid], delta, float(p["q_stop"]))
            elif kind == "fixed_budget":
                result = fixed_budget_result(get_path(mid), p["budget"], delta)
            else:
                key = tuple(p["rank"])
                if key not in rank_cache:
                    rank_cache[key] = rank_trace(data, key)
                result = fixed_budget_result(rank_cache[key], p["budget"], delta)
            met = metrics(result, data, delta)
            rows.append({**{k:v for k,v in p.items() if k not in ("rank", "calibration_metrics")}, **met,
                         "development_only": scenario == 1})
            pid = p["policy_id"]
            outcomes[pid+"_cost"] = result["cost"]
            outcomes[pid+"_regret"] = result["regret_db"]
            outcomes[pid+"_chosen"] = result["chosen"]
            if delta == 3. and p["alpha"] == .05:
                for group in np.unique(data["sequence_id"]):
                    mask = data["sequence_id"] == group
                    regret, cost = result["regret_db"][mask], result["cost"][mask]
                    sequence_rows.append({"scenario": scenario, "policy_id": pid, "sequence_id": int(group),
                        "kind": kind, "model_id": mid, "calibration": p["calibration"], "calibration_unit": p["calibration_unit"],
                        "n_rows": int(mask.sum()), "mean_queries": float(cost.mean()),
                        "full_scan_fraction": float(np.mean(cost == data["n_beams"])),
                        "violation_count": int(np.sum(regret > delta + 1e-7)),
                        "row_violation_rate": float(np.mean(regret > delta + 1e-7)),
                        "sequence_failed": bool(np.any(regret > delta + 1e-7)),
                        "max_regret_db": float(regret.max())})
        np.savez_compressed(output / f"scenario{scenario}_outcomes.npz", **outcomes,
                            sequence_id=data["sequence_id"], row_id=data["row_id"])
        # The same score ordering must imply pointwise cost ordering at all fixed targets.
        for mid in ("gaussian_relative", "gmm4_relative"):
            own = [p for p in policies if p["scenario"] == scenario and p["model_id"] == mid and p["kind"] == "sequential"]
            for delta in DELTAS:
                for alpha in ALPHAS:
                    for unit in ("sequence", "row"):
                        pair = {p["calibration"]: p for p in own if p["delta"] == delta and p["alpha"] == alpha and p["calibration_unit"] == unit}
                        pc, pr = pair["critical"]["policy_id"], pair["path_residual"]["policy_id"]
                        if np.any(outcomes[pc+"_cost"] > outcomes[pr+"_cost"]):
                            raise AssertionError("Pointwise external cost ordering failed")
                        if np.any(outcomes[pc+"_regret"] + 1e-7 < outcomes[pr+"_regret"]):
                            raise AssertionError("Pointwise external regret ordering failed")
                        checks.append({"scenario": scenario, "model_id": mid, "delta": delta, "alpha": alpha,
                                       "unit": unit, "rows_checked": len(data["powers"]), "passed": True})
        frame = pd.DataFrame([r for r in rows if r["scenario"] == scenario])
        frame.to_csv(output / f"scenario{scenario}_metrics.csv", index=False)
        print("EXTERNAL EVALUATED", scenario, flush=True)
        print(frame.query("delta==3 and alpha==.05")[["kind", "model_id", "calibration_unit", "calibration", "mean_queries", "row_violation_rate", "sequence_failure_count", "sequence_failure_rate", "full_scan_fraction"]].to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(output / "all_metrics.csv", index=False)
    pd.DataFrame(sequence_rows).to_csv(output / "primary_per_sequence.csv", index=False)
    dump(output / "VERIFICATION.json", {"all_pointwise_checks_passed": True, "checks": checks,
                                         "policy_sha256": sha(ROOT / "frozen/POLICIES.json"),
                                         "source_seal_sha256": sha(ROOT / "frozen/SOURCE_SEAL.json"),
                                         "test_parameter_selection": False, "test_model_fitting": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prepare", "evaluate"])
    parser.add_argument("--scenarios", type=int, nargs="+", default=[1,8])
    args = parser.parse_args()
    (prepare if args.phase == "prepare" else evaluate)(args.scenarios)
