#!/usr/bin/env python3
"""Post-test cap-sensitivity analysis on the original scenario-8 records.

This is one fixed secondary analysis, not an independent confirmation.
Run --prepare first to verify opaque inputs and freeze the analysis manifest.
Run --run next to use the frozen settings. The original research is read-only.
Only this script's output directory is written. Raw author data can be fetched
from the exact URL and checksum already recorded in the original archive.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import sys
import time
import urllib.request

sys.dont_write_bytecode = True
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"

HERE = Path(__file__).resolve().parent
SETTINGS = {
    "analysis_status": "post-test secondary cap-sensitivity analysis",
    "independent_confirmation": False,
    "new_method_claim": False,
    "scenario": 8,
    "delta_db": 3.0,
    "alpha": 0.05,
    "models": ["gaussian_relative", "gmm4_relative"],
    "model_roles": {"gaussian_relative": "original prespecified ablation",
                    "gmm4_relative": "original primary model"},
    "acquisition": "ucb",
    "beta": 1.0,
    "initial_observation": "original saved model anchor, counted as one query",
    "max_adaptive_queries": 64,
    "permitted_query_costs": list(range(1, 65)),
    "calibration_unit": "whole sequence",
    "calibration_sequences": list(range(42, 63)),
    "test_sequences": list(range(63, 84)),
    "calibration_rows": 988,
    "test_rows": 907,
    "calibrators": ["critical", "path_residual", "sufficient_cost_rank"],
    "rank_rule": "ceil((n+1)*(1-alpha)); original strict numerical guard for scores",
    "failure_rule": "regret_db > 3.0 + 1e-7",
    "power_conversion": "original guarded loader, 10log10(linear received power)",
    "comparison": "existing cap16/full64 policy with identical model, target and unit",
    "fit_or_selection": False,
    "frontier_grid": False,
    "post_result_adaptation": False,
    "compute_limit_seconds": 600,
    "blas_threads": 2,
    "planned_checks": [
        "original sealed input hashes unchanged",
        "64 unique paid queries and original anchor for every record",
        "capped-prefix calibration scores reproduce original saved scores",
        "capped-prefix test cost, beam and regret reproduce original outcomes",
        "critical score <= path residual score for every calibration record",
        "critical threshold <= path residual threshold",
        "critical stopped cost <= path residual stopped cost for every test record",
        "critical stopped regret >= path residual stopped regret for every test record",
        "critical score failure identity on calibration and test",
        "sequence metrics preserve all original row and sequence identifiers",
    ],
}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def clean(value):
    import numpy as np
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def dump(path, value):
    Path(path).write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n")


def original_hashes(root):
    seal = json.loads((root / "frozen/SOURCE_SEAL.json").read_text())
    unlock = json.loads((root / "data/TEST_UNLOCK.json").read_text())
    if unlock["model_policy_seal_sha256"] != sha(root / "frozen/SOURCE_SEAL.json"):
        raise RuntimeError("Original unlock does not identify the original seal")
    for relative, expected in seal["hashes"].items():
        if sha(root / relative) != expected:
            raise RuntimeError("Original sealed input changed: " + relative)
    paths = set(seal["hashes"])
    paths.update([
        "frozen/SOURCE_SEAL.json", "data/TEST_UNLOCK.json",
        "data/source_metadata/scenario8_sequence_id.npy",
        "results/scenario8_metrics.csv", "results/scenario8_outcomes.npz",
        "results/primary_per_sequence.csv",
    ])
    return {name: sha(root / name) for name in sorted(paths)}


def prepare(root):
    manifest_path = HERE / "analysis_manifest.json"
    if manifest_path.exists():
        raise RuntimeError("The analysis manifest is already frozen. Do not overwrite it.")
    hashes = original_hashes(root)
    adapter = HERE / "input_adapter"
    required = [
        "PROTOCOL.json", "data/TEST_UNLOCK.json", "data/SOURCE_FILES.json",
        "data/FILE_VERIFICATION.json", "data/manifests/scenario8_split.json",
        "data/source_metadata/scenario8_sequence_id.npy",
    ]
    for relative in required:
        target = adapter / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, target)
        assert sha(target) == sha(root / relative)
    entry = json.loads((root / "data/FILE_VERIFICATION.json").read_text())["files"]["scenario8_power_linear"]
    raw = adapter / entry["local_path"]
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        local = root / entry["local_path"]
        if local.exists():
            shutil.copyfile(local, raw)
        else:
            with urllib.request.urlopen(entry["url"], timeout=45) as response:
                payload = response.read()
            if len(payload) != entry["size"] or hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                raise RuntimeError("Pinned author source did not match the original checksum")
            raw.write_bytes(payload)
    if raw.stat().st_size != entry["size"] or sha(raw) != entry["sha256"]:
        raise RuntimeError("Power source differs from the frozen original")
    adapter_hashes = {str(p.relative_to(adapter)): sha(p)
                      for p in sorted(adapter.rglob("*")) if p.is_file()}
    packages = {}
    for name in ("numpy", "scipy", "scikit-learn", "pandas", "joblib"):
        packages[name] = importlib.metadata.version(name)
    manifest = {
        "frozen_at_utc": stamp(),
        "outcomes_calculated_before_this_freeze": False,
        "prior_cap16_test_results_already_known": True,
        "description": "Fixed secondary reanalysis to measure sensitivity to the 16-to-64 query jump.",
        "settings": SETTINGS,
        "script_sha256": sha(__file__),
        "original_stage3_root": str(root),
        "original_input_sha256": hashes,
        "input_adapter_sha256": adapter_hashes,
        "author_raw_source": {"url": entry["url"], "sha256": entry["sha256"], "bytes": entry["size"]},
        "software": {"python": sys.version, "platform": platform.platform(), "packages": packages},
        "data_redistribution": "Do not bundle the staged raw power file. Re-fetch its pinned source when reproducing.",
    }
    dump(manifest_path, manifest)
    print(json.dumps({"status": "manifest_frozen", "manifest_sha256": sha(manifest_path),
                      "original_inputs": len(hashes), "power_bytes": raw.stat().st_size}), flush=True)


def run(root):
    import numpy as np
    import pandas as pd
    import joblib
    sys.path.insert(0, str(root))
    from data_access import load_split
    from generalized_replay import (PathTrace, generate_paths, evaluate_paths,
        critical_scores, simultaneous_path_scores, rank_threshold)
    from external_comparators import fixed_budget_result, group_max_scores, rank_budget
    from run_external import metrics, sufficient_costs

    manifest_path = HERE / "analysis_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["settings"] != SETTINGS or manifest["script_sha256"] != sha(__file__):
        raise RuntimeError("Script or settings changed after the analysis freeze")
    if manifest["original_input_sha256"] != original_hashes(root):
        raise RuntimeError("Original inputs changed after analysis freeze")
    adapter = HERE / "input_adapter"
    for relative, expected in manifest["input_adapter_sha256"].items():
        if sha(adapter / relative) != expected:
            raise RuntimeError("Staged input changed: " + relative)
    if (HERE / "results.json").exists() or (HERE / "RUN_STATUS.json").exists():
        raise RuntimeError("This fixed analysis was already attempted. Preserve its recorded status.")
    started = stamp()
    started_clock = time.perf_counter()
    checks, timing, score_arrays, arrays = [], [], {}, {}
    cal_rows, test_rows, per_sequence, policies = [], [], [], []
    delta, alpha = SETTINGS["delta_db"], SETTINGS["alpha"]
    cap_frame = pd.read_csv(root / "results/scenario8_metrics.csv")
    cap_frame = cap_frame[(cap_frame["delta"] == delta) & (cap_frame["alpha"] == alpha)
        & (cap_frame["calibration_unit"] == "sequence")
        & cap_frame["model_id"].isin(SETTINGS["models"])
        & cap_frame["kind"].isin(["sequential", "fixed_budget"])].copy()
    assert len(cap_frame) == 6
    old_scores = np.load(root / "frozen/calibration_scores.npz", allow_pickle=False)
    old_outcomes = np.load(root / "results/scenario8_outcomes.npz", allow_pickle=False)
    cap_comparison = []

    def checked(name, condition, **details):
        if not bool(condition):
            raise AssertionError(name + " failed")
        checks.append({"name": name, "passed": True, **details})

    def cap_trace(path):
        # The first 16 adaptive prefixes and fullscan label equal those of the
        # original cap16 design. Tail query order differs but has no stop there.
        select = np.r_[np.arange(16), 63]
        return PathTrace(path.query_order, path.prefix_choice[:, select],
            path.prefix_masks[:, select], path.prefix_excess_mean[:, select],
            path.prefix_excess_sd[:, select], path.prefix_regret[:, select],
            np.r_[np.arange(1, 17), 64], path.metadata, "ucb", 1.0, 16)

    def full_path(data, mid, split):
        model = joblib.load(root / "models/8" / (mid + ".joblib"))
        model.cache.clear()
        begin = time.perf_counter()
        path = generate_paths(data, model, acquisition="ucb", beta=1.0, max_adaptive_queries=64)
        elapsed = time.perf_counter() - begin
        timing.append({"model_id": mid, "split": split, "seconds": elapsed})
        checked("full_paid_path", np.array_equal(path.prefix_cost, np.arange(1, 65))
            and np.all(np.sort(path.query_order, axis=1) == np.arange(64)[None, :])
            and np.all(path.query_order[:, 0] == model.anchor), model_id=mid, split=split, n_rows=len(data["powers"]))
        checked("prefix_mask_costs", all(int(mask).bit_count() == k + 1
            for k in range(64) for mask in path.prefix_masks[:, k]), model_id=mid, split=split)
        arrays[mid + "_" + split + "_full_query_order"] = path.query_order
        print(json.dumps({"progress": "full_path_complete", "model": mid, "split": split,
                          "seconds": elapsed, "elapsed_seconds": time.perf_counter() - started_clock}), flush=True)
        return path

    def result_for(path, policy):
        if policy["kind"] == "fixed_budget":
            return fixed_budget_result(path, int(policy["budget"]), delta)
        return evaluate_paths(path, delta, float(policy["q_stop"]))

    def sequence_rows(result, data, policy, split, design):
        for sequence in np.unique(data["sequence_id"]):
            selected = data["sequence_id"] == sequence
            regret, cost = result["regret_db"][selected], result["cost"][selected]
            fail = regret > delta + 1e-7
            per_sequence.append({"design": design, "split": split,
                "analysis_status": SETTINGS["analysis_status"] if design == "uncapped64" else "original cap16 result",
                "model_id": policy["model_id"], "kind": policy["kind"], "calibration": policy["calibration"],
                "sequence_id": int(sequence), "n_rows": int(selected.sum()),
                "mean_queries": float(cost.mean()), "full_scan_fraction": float(np.mean(cost == 64)),
                "row_violation_count": int(fail.sum()), "sequence_failed": bool(fail.any()),
                "mean_regret_db": float(regret.mean()), "p95_regret_db": float(np.quantile(regret, .95)),
                "max_regret_db": float(regret.max())})

    try:
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Fixed 600-second analysis limit")))
        signal.alarm(SETTINGS["compute_limit_seconds"])
        cal = load_split(8, "calibration", project_root=adapter)
        cal["session"] = cal["sequence_id"]
        checked("calibration_partition", len(cal["powers"]) == 988
            and np.array_equal(np.unique(cal["sequence_id"]), np.arange(42, 63)))
        arrays["calibration_row_id"] = cal["row_id"]
        arrays["calibration_sequence_id"] = cal["sequence_id"]
        for mid in SETTINGS["models"]:
            path = full_path(cal, mid, "calibration")
            capped = cap_trace(path)
            c = critical_scores(path, delta)
            s = simultaneous_path_scores(path, cal)
            checked("calibration_score_order", np.all(c <= s + 1e-7), model_id=mid, n_rows=len(c))
            seqc, seqs, seqneed = [group_max_scores(x, cal["sequence_id"])
                for x in (c, s, sufficient_costs(path, delta))]
            for mode, scores, old_mode in (("critical", critical_scores(capped, delta), "critical"),
                    ("path_residual", simultaneous_path_scores(capped, cal), "path")):
                aggregate = group_max_scores(scores, cal["sequence_id"])
                frozen_scores = old_scores[f"s8_{mid}_d3_sequence_{old_mode}"]
                checked("capped_calibration_scores_reproduced", np.allclose(aggregate, frozen_scores,
                    atol=1e-10, rtol=1e-12), model_id=mid, calibration=mode, n_sequences=len(aggregate))
            score_arrays[mid + "_critical_row"] = c
            score_arrays[mid + "_path_residual_row"] = s
            score_arrays[mid + "_critical_sequence"] = seqc
            score_arrays[mid + "_path_residual_sequence"] = seqs
            score_arrays[mid + "_sufficient_cost_sequence"] = seqneed
            qs = {"critical": rank_threshold(seqc, alpha), "path_residual": rank_threshold(seqs, alpha)}
            checked("threshold_order", qs["critical"] <= qs["path_residual"], model_id=mid)
            local = [{"model_id": mid, "kind": "sequential", "calibration": mode, "q_stop": q}
                     for mode, q in qs.items()]
            local.append({"model_id": mid, "kind": "fixed_budget", "calibration": "sufficient_cost_rank",
                          "budget": rank_budget(seqneed, alpha, 64)})
            for p in local:
                p.update({"design": "uncapped64", "analysis_status": SETTINGS["analysis_status"],
                          "scenario": 8, "delta": delta, "alpha": alpha, "calibration_unit": "sequence",
                          "calibration_units": 21, "corrected_rank": math.ceil(22 * (1 - alpha)),
                          "max_adaptive_queries": 64})
                outcome = result_for(path, p)
                if p["kind"] == "sequential":
                    checked("critical_failure_identity", np.array_equal(p["q_stop"] <= c,
                        outcome["regret_db"] > delta + 1e-7), model_id=mid, split="calibration", calibration=p["calibration"])
                cal_rows.append({**p, **metrics(outcome, cal, delta)})
                sequence_rows(outcome, cal, p, "calibration", "uncapped64")
            policies.extend(local)
            del path, capped
        # All recalibrated policies are determined before this run loads test values.
        dump(HERE / "recalibrated_policies.json", {"analysis_status": SETTINGS["analysis_status"],
             "fixed_before_test_values_loaded_in_this_run": True, "previous_test_results_known": True,
             "policies": policies})
        np.savez_compressed(HERE / "calibration_scores.npz", **score_arrays)
        pd.DataFrame(cal_rows).to_csv(HERE / "calibration_metrics.csv", index=False)
        test = load_split(8, "test", allow_locked=True, project_root=adapter)
        test["session"] = test["sequence_id"]
        checked("test_partition", len(test["powers"]) == 907
            and np.array_equal(np.unique(test["sequence_id"]), np.arange(63, 84)))
        checked("original_test_row_order", np.array_equal(test["row_id"], old_outcomes["row_id"])
            and np.array_equal(test["sequence_id"], old_outcomes["sequence_id"]))
        arrays["test_row_id"] = test["row_id"]
        arrays["test_sequence_id"] = test["sequence_id"]
        for mid in SETTINGS["models"]:
            path = full_path(test, mid, "test")
            capped = cap_trace(path)
            c = critical_scores(path, delta)
            local_results = {}
            for p in [p for p in policies if p["model_id"] == mid]:
                outcome = result_for(path, p)
                local_results[p["calibration"]] = outcome
                if p["kind"] == "sequential":
                    checked("critical_failure_identity", np.array_equal(p["q_stop"] <= c,
                        outcome["regret_db"] > delta + 1e-7), model_id=mid, split="test", calibration=p["calibration"])
                test_rows.append({**p, **metrics(outcome, test, delta)})
                sequence_rows(outcome, test, p, "test", "uncapped64")
                stem = mid + "_" + p["calibration"]
                for key in ("cost", "chosen", "regret_db", "prefix_index"):
                    arrays[stem + "_" + key] = outcome[key]
            rc, rs = local_results["critical"], local_results["path_residual"]
            checked("test_pointwise_cost_order", np.all(rc["cost"] <= rs["cost"]), model_id=mid, n_rows=907)
            checked("test_pointwise_regret_order", np.all(rc["regret_db"] + 1e-7 >= rs["regret_db"]), model_id=mid, n_rows=907)
            for _, row in cap_frame[cap_frame["model_id"] == mid].iterrows():
                p = row.to_dict()
                outcome = result_for(capped, p)
                pid = p["policy_id"]
                checked("capped_test_outcome_reproduced",
                    np.array_equal(outcome["cost"], old_outcomes[pid + "_cost"])
                    and np.array_equal(outcome["chosen"], old_outcomes[pid + "_chosen"])
                    and np.allclose(outcome["regret_db"], old_outcomes[pid + "_regret"], atol=1e-12, rtol=0),
                    model_id=mid, calibration=p["calibration"], n_rows=907)
                sequence_rows(outcome, test, p, "test", "cap16")
                cap_comparison.append({**p, "design": "cap16", "analysis_status": "original cap16 result", "max_adaptive_queries": 16})
            del path, capped
        checked("original_hashes_unchanged", manifest["original_input_sha256"] == original_hashes(root))
        signal.alarm(0)
        all_rows = cap_comparison + test_rows
        frame = pd.DataFrame(all_rows)
        frame.to_csv(HERE / "cap_comparison.csv", index=False)
        pd.DataFrame(test_rows).to_csv(HERE / "uncapped64_metrics.csv", index=False)
        pd.DataFrame(per_sequence).to_csv(HERE / "per_sequence_metrics.csv", index=False)
        np.savez_compressed(HERE / "outcomes_and_orders.npz", **arrays)
        comparisons = []
        for current in test_rows:
            old = next(r for r in cap_comparison if r["model_id"] == current["model_id"]
                       and r["calibration"] == current["calibration"])
            comparisons.append({"model_id": current["model_id"], "calibration": current["calibration"],
                "mean_queries_cap16": old["mean_queries"], "mean_queries_uncapped64": current["mean_queries"],
                "query_difference_uncapped_minus_cap": current["mean_queries"] - old["mean_queries"],
                "row_failures_cap16": int(old["row_violation_count"]), "row_failures_uncapped64": current["row_violation_count"],
                "sequence_failures_cap16": int(old["sequence_failure_count"]), "sequence_failures_uncapped64": current["sequence_failure_count"]})
        pd.DataFrame(comparisons).to_csv(HERE / "cap_differences.csv", index=False)
        elapsed = time.perf_counter() - started_clock
        result = {"analysis_status": SETTINGS["analysis_status"], "independent_confirmation": False,
            "new_method_claim": False, "manifest_sha256": sha(manifest_path), "started_utc": started,
            "completed_utc": stamp(), "elapsed_seconds": elapsed, "path_generation_seconds": timing,
            "runtime_is_not_a_comparative_benchmark": True, "settings": SETTINGS,
            "test_metrics": test_rows, "cap_differences": comparisons,
            "checks": checks, "all_checks_passed": True,
            "interpretation_limits": [
                "The same previously examined test sequences are reused.",
                "Nominal sequence risk requires exchangeability and is not verified by these 21 test sequences.",
                "Critical/path cost ordering compares their own calibrated thresholds, not matched realized risk.",
                "The full path and its recalibration change the acquisition/stopping policy relative to cap16.",
                "The full64 comparison was selected after observing cap16 results.",
            ]}
        dump(HERE / "results.json", result)
        dump(HERE / "RUN_STATUS.json", {"status": "completed", "started_utc": started,
            "completed_utc": stamp(), "elapsed_seconds": elapsed, "all_checks_passed": True})
        print(frame[["design", "model_id", "calibration", "mean_queries", "row_violation_count",
            "sequence_failure_count", "mean_regret_db", "p95_regret_db", "max_regret_db"]].to_string(index=False), flush=True)
        print(json.dumps({"status": "completed", "elapsed_seconds": elapsed, "checks": len(checks)}), flush=True)
    except BaseException as error:
        signal.alarm(0)
        dump(HERE / "RUN_STATUS.json", {"status": "incomplete", "started_utc": started,
            "stopped_utc": stamp(), "elapsed_seconds": time.perf_counter() - started_clock,
            "error_type": type(error).__name__, "error": str(error),
            "partial_outputs_are_not_complete_results": True, "completed_path_timings": timing,
            "completed_checks": checks})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage3", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run", action="store_true")
    args = parser.parse_args()
    root = args.stage3.resolve()
    (prepare if args.prepare else run)(root)
