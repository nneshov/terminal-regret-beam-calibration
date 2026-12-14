"""Sequential callback runtime and equivalence checks on development data only.

Only train/validation splits are loaded. Timing executes the actual stopped
single-vector policy, never an offline full-path lookup. This is CPU software
timing with a local scalar-return callback, not radio or E2 latency.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_info, threadpool_limits

from benchmark.primitives import generate_paths, evaluate_paths
from calibration import normalize_scales
from data.dataset_io import load_split
from online_policy import select_online


ROOT = Path(__file__).resolve().parent
FIXED_DELTA = 3.0
FIXED_Q = 1.5
TIMING_ROWS = 200
WARMUP_ROWS = 20
CHECK_ROWS_PER_SPLIT = 8
THREADS = 2


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def evenly_spaced(n, count):
    return np.linspace(0, n - 1, min(n, count), dtype=int)


def observed_callback(power, calls):
    """The evaluator retains the vector; the policy receives only this closure."""
    def query(index):
        if index in calls:
            raise AssertionError("Duplicate callback query")
        calls.append(int(index))
        return float(power[index])
    return query


def verify_online(operators):
    checks = []
    # Fixed cases exercise absolute/relative models, learned masks, both exact
    # mixture EI variants, fixed ranking and the predicted-mean UCB beta=0 case.
    cases = [
        ("gaussian_relative_s0.1", "ucb", 1., 0.),
        ("gaussian_relative_s0.1", "ei", 1., 0.),
        ("gaussian_relative_s0.1", "ei_delta", 1., 3.),
        ("gaussian_relative_s0.1", "fixedrank", 1., 0.),
        ("gaussian_absolute_s0.1", "ucb", 1., 0.),
        ("gaussian_absolute_s0.1", "ei", 1., 0.),
        ("gaussian_absolute_s0.1", "ei_delta", 1., 3.),
        ("mixture_relative_k4_r0.25", "ucb", 1., 0.),
        ("mixture_relative_k4_r0.25", "ei", 1., 0.),
        ("mixture_relative_k4_r0.25", "ei_delta", 1., 3.),
        ("mixture_relative_k4_r0.25", "mixture_ei", 1., 0.),
        ("mixture_relative_k4_r0.25", "mixture_ei_delta", 1., 3.),
        ("masked_boosting", "ucb", 0., 0.),
        ("masked_boosting", "ucb", 1., 0.),
    ]
    for operator in operators:
        for split in ("train", "validation"):
            data = load_split(operator, split)
            indices = evenly_spaced(len(data["power"]), CHECK_ROWS_PER_SPLIT)
            powers = data["power"][indices]
            for model_id, acquisition, beta, acquisition_delta in cases:
                model = joblib.load(ROOT / "models" / operator / (model_id + ".joblib"))
                paths = normalize_scales(generate_paths(powers, model, acquisition, beta, acquisition_delta))
                for q in (0.0, FIXED_Q, np.inf):
                    offline = evaluate_paths(paths, FIXED_DELTA, q)
                    for row, power in enumerate(powers):
                        calls = []
                        online = select_online(model, observed_callback(power, calls),
                                               acquisition=acquisition, beta=beta,
                                               acquisition_delta=acquisition_delta,
                                               delta=FIXED_DELTA, q_stop=q)
                        expected_order = offline["query_order"][row]
                        expected_order = expected_order[expected_order >= 0].tolist()
                        if (online["chosen"] != int(offline["chosen"][row])
                                or online["cost"] != int(offline["cost"][row])
                                or online["queried_mask"] != int(offline["queried_mask"][row])
                                or online["query_order"] != expected_order
                                or calls != expected_order):
                            raise AssertionError((operator, split, model_id, acquisition, beta,
                                                  q, int(indices[row]), online, expected_order))
                        hidden = [j for j in range(model.n_beams) if j not in calls]
                        if not np.isnan(online["observed"][hidden]).all():
                            raise AssertionError("An unqueried observation is exposed")
                    checks.append(dict(operator=operator, split=split, model_id=model_id,
                                       acquisition=acquisition, beta=beta, acquisition_delta=acquisition_delta,
                                       q_stop="Infinity" if np.isinf(q) else q,
                                       vectors=len(powers), decisions_exact=True,
                                       callback_accounting_exact=True, unpaid_entries_nan=True))
    return dict(passed=True, splits_used=["train", "validation"],
                rows_per_split=CHECK_ROWS_PER_SPLIT, delta_db=FIXED_DELTA,
                total_decision_comparisons=sum(x["vectors"] for x in checks), checks=checks)


def timing_cases(operators):
    cases = []
    for operator in operators:
        for model_id in ("gaussian_relative_s0.1", "mixture_relative_k4_r0.25"):
            cases.append(dict(operator=operator, case="prespecified_reference", model_id=model_id,
                              acquisition="ucb", beta=1.0, acquisition_delta=0.0))
    frozen = ROOT / "frozen" / "POLICIES.json"
    selected_status = "No frozen policy manifest at runtime start; only prespecified references timed"
    if frozen.is_file():
        policies = json.loads(frozen.read_text())
        selected = [p for p in policies if p["operator"] in operators
                    and p["kind"] == "threshold" and p["analysis"] == "family_selected"
                    and p["family"] == "mixture_relative" and p["calibration"] == "critical"
                    and float(p["delta"]) == 3.0 and float(p["alpha"]) == 0.05]
        if len(selected) != len(operators):
            raise ValueError("Frozen primary mixture policies do not uniquely cover the requested operators.")
        for p in selected:
            cases.append(dict(operator=p["operator"], case="frozen_primary_mixture_model_acquisition",
                              policy_id=p["policy_id"], model_id=p["model_id"],
                              acquisition=p["acquisition"], beta=p["beta"],
                              acquisition_delta=p["acquisition_delta"],
                              frozen_policy_q_stop=p["q_stop"]))
        selected_status = "Frozen primary mixture model/acquisition also timed; q fixed at 1.5 for every timing case"
    return cases, selected_status, sha(frozen) if frozen.is_file() else None


def time_cases(cases):
    summaries, decisions = [], []
    data_cache = {}
    for case in cases:
        operator = case["operator"]
        if operator not in data_cache:
            data_cache[operator] = load_split(operator, "validation")
        data = data_cache[operator]
        indices = evenly_spaced(len(data["power"]), TIMING_ROWS)
        model_path = ROOT / "models" / operator / (case["model_id"] + ".joblib")
        # A new object per timed case prevents equivalence checks or other cases
        # from giving it a fully populated observation-mask cache.
        model = joblib.load(model_path)
        for name in ("cache", "_covariance_cache"):
            if isinstance(getattr(model, name, None), dict):
                getattr(model, name).clear()
        parameters = dict(acquisition=case["acquisition"], beta=case["beta"],
                          acquisition_delta=case["acquisition_delta"],
                          delta=FIXED_DELTA, q_stop=FIXED_Q)
        warmup = indices[:min(WARMUP_ROWS, len(indices))]
        for index in warmup:
            select_online(model, observed_callback(data["power"][index], []), **parameters)
        current = []
        for index in indices:
            calls = []
            callback = observed_callback(data["power"][index], calls)
            started = time.perf_counter_ns()
            result = select_online(model, callback, **parameters)
            elapsed_ms = (time.perf_counter_ns() - started) / 1e6
            if len(calls) != result["cost"]:
                raise AssertionError("Callback count disagrees with paid cost")
            row = dict(operator=operator, case=case["case"], model_id=case["model_id"],
                       acquisition=case["acquisition"], beta=case["beta"],
                       acquisition_delta=case["acquisition_delta"],
                       validation_index=int(index), row_id=str(data["row_id"][index]),
                       date=str(data["date"][index]), time_s=float(data["time_s"][index]),
                       elapsed_ms=float(elapsed_ms), queries=result["cost"],
                       conditional_calls=result["conditional_calls"],
                       extra_component_posterior_calls=result["extra_component_posterior_calls"],
                       model_calls=result["model_calls"])
            current.append(row)
            decisions.append(row)
        milliseconds = np.array([r["elapsed_ms"] for r in current])
        summary = dict(**case, delta_db=FIXED_DELTA, q_stop=FIXED_Q,
                       n_vectors=len(current), n_beams=model.n_beams, warmup_decisions=len(warmup),
                       median_ms=float(np.median(milliseconds)),
                       p95_ms=float(np.quantile(milliseconds, .95)),
                       mean_ms=float(milliseconds.mean()), min_ms=float(milliseconds.min()),
                       max_ms=float(milliseconds.max()),
                       mean_queries=float(np.mean([r["queries"] for r in current])),
                       mean_model_calls=float(np.mean([r["model_calls"] for r in current])),
                       mean_conditional_calls=float(np.mean([r["conditional_calls"] for r in current])),
                       mean_extra_component_posterior_calls=float(np.mean([r["extra_component_posterior_calls"] for r in current])),
                       model_sha256=sha(model_path), model_bytes=model_path.stat().st_size,
                       validation_indices=indices.tolist(),
                       validation_dates=sorted(set(str(x) for x in data["date"][indices])))
        summaries.append(summary)
        print(operator, case["model_id"], case["acquisition"],
              f"median={summary['median_ms']:.4f}ms p95={summary['p95_ms']:.4f}ms",
              f"queries={summary['mean_queries']:.3f} calls={summary['mean_model_calls']:.3f}", flush=True)
    return summaries, decisions


def cpu_information():
    result = dict(platform=platform.platform(), machine=platform.machine(), processor=platform.processor(),
                  logical_cpu_count=os.cpu_count())
    if hasattr(os, "sched_getaffinity"):
        result["process_affinity_cpu_count"] = len(os.sched_getaffinity(0))
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.lower().startswith("model name"):
                result["cpu_model"] = line.split(":", 1)[1].strip()
                break
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runtime_development")
    parser.add_argument("--operators", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    args = parser.parse_args()
    if (args.out / "runtime_report.json").exists():
        raise SystemExit("Runtime evidence exists; use a new --out instead of overwriting it.")
    args.out.mkdir(parents=True, exist_ok=True)
    operators = list(dict.fromkeys(args.operators))
    cases, selected_status, frozen_sha = timing_cases(operators)
    with threadpool_limits(limits=THREADS):
        pools = [{k: p.get(k) for k in ("user_api", "internal_api", "num_threads", "prefix", "version")}
                 for p in threadpool_info()]
        equivalence = verify_online(operators)
        save_json(args.out / "online_equivalence.json", equivalence)
        print("Online/offline equivalence passed:", equivalence["total_decision_comparisons"], "decisions", flush=True)
        summaries, decisions = time_cases(cases)
    source_paths = ["online_policy.py", "runtime_development.py", "benchmark/primitives.py",
                    "calibration.py", "mixture_model.py", "learned_baseline.py", "data/dataset_io.py"]
    catalog = json.loads((ROOT / "data" / "file_catalog.json").read_text())
    report = dict(
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        scope="Stopped single-vector software execution with a local scalar callback, on train/validation data only",
        no_test_data_access=True, operators=operators, cpu=cpu_information(),
        python=sys.version, numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
        requested_threads=THREADS, measured_threadpools=pools,
        timer="time.perf_counter_ns", clock_resolution_s=time.get_clock_info("perf_counter").resolution,
        timing_vectors_per_case=TIMING_ROWS, warmup_decisions_per_case=WARMUP_ROWS,
        sampling="200 evenly spaced indices through chronological validation vectors; no power-based selection",
        cache_policy="Fresh model load and empty mask cache per timing case; 20 warm-up decisions; later mask-cache misses remain timed",
        included="Python decision setup, finite-value guards, scalar callback call, conditional/acquisition computations, stopping and result construction",
        excluded="Model loading/training, source data loading, callback creation, actual RF measurement/waiting, E2 transport, network scheduling and actuator execution",
        interpretation="One process/run on this CPU; not a hard real-time bound, RF airtime saving, xApp latency or live Open RAN deployment measurement",
        model_call_definition="Top-level conditional evaluations plus additional explicit component-posterior calls for exact mixture EI; internal per-tree calls not counted",
        exact_mixture_implementation="Exact mixture EI recomputes a component posterior after conditional stopping moments when continuing; both computations are timed and counted",
        delta_db=FIXED_DELTA, q_stop=FIXED_Q,
        selected_mixture_status=selected_status, frozen_policy_manifest_sha256=frozen_sha,
        source_sha256={p: sha(ROOT / p) for p in source_paths},
        loaded_data_hashes={f"{o}_{s}": catalog[f"{o}_{s}"]["npz_sha256"] for o in operators for s in ("train", "validation")},
        equivalence_summary={k: v for k, v in equivalence.items() if k != "checks"}, results=summaries,
    )
    save_json(args.out / "runtime_report.json", report)
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("validation_indices", "validation_dates")}
                  for r in summaries]).to_csv(args.out / "runtime_summary.csv", index=False)
    pd.DataFrame(decisions).sort_values(["operator", "case", "model_id", "date", "time_s", "validation_index"],
                                      kind="stable").to_csv(args.out / "runtime_decisions.csv", index=False)
    lines = ["# Sequential software runtime", "", report["scope"] + ".", "",
             f"CPU: {report['cpu'].get('cpu_model', report['cpu']['machine'])}; two requested CPU threads. "
             f"Each case uses {TIMING_ROWS} chronological validation vectors after {WARMUP_ROWS} warm-up decisions.", "",
             "| Operator | Case/model | Acquisition | Median ms | p95 ms | Mean paid queries | Mean model calls |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for r in summaries:
        lines.append(f"| {r['operator']} | {r['case']}: {r['model_id']} | {r['acquisition']} | "
                     f"{r['median_ms']:.4f} | {r['p95_ms']:.4f} | {r['mean_queries']:.3f} | {r['mean_model_calls']:.3f} |")
    lines += ["", f"All timing cases use delta={FIXED_DELTA:g} dB and q={FIXED_Q:g}. {selected_status}.", "",
              f"Callback-only decisions exactly matched the shared offline replay for {equivalence['total_decision_comparisons']} "
              "train/validation decisions, including absolute/relative Gaussian models, GMM, masked boosting and both exact mixture EI variants. "
              "The checks compare chosen beams, costs, complete queried prefixes and masks, callback accounting and hidden NaNs.", "",
              "The timer covers the stopped single-vector decision loop and a local scalar-return callback. It excludes model/data loading, "
              "RF acquisition delay, E2 transport and live actuation. These are observed CPU software timings from one process, not a hard latency bound or a deployed RAN result.", "",
              "The shared formulas calculate posterior gains from only paid observations. Acquisition uses raw SD; stopping uses the same "
              "1e-6 floor as the normalized offline replay. Exact mixture EI performs an extra component-posterior evaluation only when continuing. "
              "Fresh model objects are loaded for each case, their mask caches are cleared, and 20 decisions warm them before timing.", "",
              "`runtime_report.json` records CPU/library/thread information, source/model/data hashes and exact sampled indices. "
              "`runtime_decisions.csv` retains individual chronological times and model-call counts; `online_equivalence.json` records each comparison case. "
              "No A test or B/C test is loaded by this script.", "",
              "Reproduce from the stage 2 directory with `python runtime_development.py --out runtime_reproduction`. "
              "The script rejects overwriting completed runtime evidence."]
    (args.out / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
