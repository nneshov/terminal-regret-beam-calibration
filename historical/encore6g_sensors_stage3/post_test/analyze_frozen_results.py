#!/usr/bin/env python3
"""Explicitly post-test descriptions of already frozen policy outcomes.

No models are fitted, no thresholds are selected and no policies are rerun.
The paired comparisons were specified after inspecting the primary results.
Bootstrap intervals describe resampling of the 21 observed sequences only.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
SEED = 20261127
REPLICATES = 2000
TOL = 1e-7


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    metrics = pd.read_csv(RESULTS / "all_metrics.csv")
    sources = [ROOT / "frozen/POLICIES.json", ROOT / "frozen/SOURCE_SEAL.json",
               RESULTS / "all_metrics.csv", RESULTS / "primary_per_sequence.csv",
               RESULTS / "scenario1_outcomes.npz", RESULTS / "scenario8_outcomes.npz"]
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    records_checked = 0
    arrays_by_scenario = {}
    for scenario in (1, 8):
        with np.load(RESULTS / f"scenario{scenario}_outcomes.npz", allow_pickle=False) as stored:
            arrays = {key: stored[key].copy() for key in stored.files}
        arrays_by_scenario[scenario] = arrays
        sequence = arrays["sequence_id"]
        groups = np.unique(sequence)
        for record in metrics.loc[metrics.scenario == scenario].to_dict("records"):
            pid, delta = record["policy_id"], record["delta"]
            cost, regret = arrays[pid + "_cost"], arrays[pid + "_regret"]
            failure = regret > delta + TOL
            expected = {
                "n_rows": len(cost), "n_sequences": len(groups),
                "mean_queries": float(cost.mean()),
                "row_violation_count": int(failure.sum()),
                "row_violation_rate": float(failure.mean()),
                "sequence_failure_count": sum(bool(failure[sequence == g].any()) for g in groups),
                "sequence_failure_rate": np.mean([failure[sequence == g].any() for g in groups]),
                "sequence_balanced_mean_queries": np.mean([cost[sequence == g].mean() for g in groups]),
                "mean_regret_db": float(regret.mean()),
                "p95_regret_db": float(np.quantile(regret, .95)),
                "p99_regret_db": float(np.quantile(regret, .99)),
                "max_regret_db": float(regret.max()),
                "full_scan_fraction": float((cost == 64).mean()),
            }
            for key, value in expected.items():
                if not np.isclose(value, record[key], rtol=1e-11, atol=1e-11):
                    raise AssertionError((scenario, pid, key, value, record[key]))
            assert np.all(cost >= 1) and np.all(cost <= 64)
            records_checked += 1

    # These are descriptive comparisons chosen after the fixed test was run.
    comparisons = [
        ("GMM critical minus same-path residual", "e0289", "e0290"),
        ("Gaussian critical minus same-path residual", "e0217", "e0218"),
        ("GMM critical minus GMM fixed budget 7", "e0289", "e0292"),
        ("Gaussian critical minus Gaussian fixed budget 12", "e0217", "e0220"),
        ("Gaussian critical minus GMM fixed budget 7", "e0217", "e0292"),
        ("GMM critical minus GMM one-shot batch", "e0289", "e0291"),
        ("Gaussian critical minus training greedy budget 11", "e0217", "e0355"),
        ("GMM critical minus Gaussian critical", "e0289", "e0217"),
    ]
    arrays = arrays_by_scenario[8]
    sequence = arrays["sequence_id"]
    groups, inverse = np.unique(sequence, return_inverse=True)
    n = len(groups)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(SEED)
    sampled = rng.integers(0, n, size=(REPLICATES, n))
    bootstrap_weights = np.stack([np.bincount(row, minlength=n) for row in sampled])
    boot_row_counts = bootstrap_weights @ counts
    comparisons_out, flat = [], []
    for name, left, right in comparisons:
        cl, cr = arrays[left + "_cost"], arrays[right + "_cost"]
        rl, rr = arrays[left + "_regret"], arrays[right + "_regret"]
        fl, fr = rl > 3. + TOL, rr > 3. + TOL
        group_cost_diff = np.bincount(inverse, weights=cl - cr)
        group_regret_diff = np.bincount(inverse, weights=rl - rr)
        group_fail_diff = np.asarray([int(fl[sequence == g].any()) - int(fr[sequence == g].any())
                                      for g in groups])
        group_row_fail_diff = np.bincount(inverse, weights=fl.astype(float) - fr.astype(float))
        values = {
            "row_weighted_mean_query_difference": (
                float((cl - cr).mean()), bootstrap_weights @ group_cost_diff / boot_row_counts),
            "sequence_balanced_mean_query_difference": (
                float(np.mean(group_cost_diff / counts)), bootstrap_weights @ (group_cost_diff / counts) / n),
            "mean_regret_db_difference": (
                float((rl - rr).mean()), bootstrap_weights @ group_regret_diff / boot_row_counts),
            "row_failure_rate_difference": (
                float(fl.mean() - fr.mean()), bootstrap_weights @ group_row_fail_diff / boot_row_counts),
            "sequence_failure_rate_difference": (
                float(group_fail_diff.mean()), bootstrap_weights @ group_fail_diff / n),
        }
        item = {"name": name, "left_policy": left, "right_policy": right,
                "pointwise_cost_counts": {"left_lower": int((cl < cr).sum()),
                                          "equal": int((cl == cr).sum()), "left_higher": int((cl > cr).sum())},
                "pointwise_regret_counts": {"left_lower": int((rl < rr - TOL).sum()),
                                            "equal": int((np.abs(rl - rr) <= TOL).sum()),
                                            "left_higher": int((rl > rr + TOL).sum())},
                "sequence_failure_discordance": {
                    "left_only": int((group_fail_diff == 1).sum()),
                    "right_only": int((group_fail_diff == -1).sum())}, "differences": {}}
        for metric, (observed, bootstrap) in values.items():
            lo, hi = np.quantile(bootstrap, [.025, .975])
            entry = {"observed": observed, "descriptive_bootstrap_percentiles_95": [float(lo), float(hi)]}
            item["differences"][metric] = entry
            flat.append({"comparison": name, "left_policy": left, "right_policy": right,
                         "metric": metric, "observed": observed, "bootstrap_p025": lo, "bootstrap_p975": hi})
        comparisons_out.append(item)

    failed_rows = []
    primary_regret = arrays["e0289_regret"]
    for index in np.flatnonzero(primary_regret > 3. + TOL):
        item = {"row_id": str(arrays["row_id"][index]), "sequence_id": int(sequence[index])}
        for pid in ("e0289", "e0292", "e0290", "e0217", "e0355"):
            item[pid + "_cost"] = int(arrays[pid + "_cost"][index])
            item[pid + "_regret_db"] = float(arrays[pid + "_regret"][index])
        failed_rows.append(item)
    pd.DataFrame(failed_rows).to_csv(HERE / "primary_failure_rows.csv", index=False)
    pd.DataFrame(flat).to_csv(HERE / "paired_comparisons.csv", index=False)
    metrics.query("scenario==8 and kind=='sequential' and calibration_unit=='sequence'").to_csv(
        HERE / "declared_sequence_grid.csv", index=False)
    assert all(sha(path) == source_hashes[str(path.relative_to(ROOT))] for path in sources)
    result = {"analysis_stage": "Post-test descriptive analysis of already frozen outcomes",
              "model_or_threshold_changes": False, "policy_reexecution": False,
              "all_frozen_outcomes_recomputed_from_saved_arrays": records_checked,
              "source_hashes_unchanged": True, "source_sha256": source_hashes,
              "bootstrap": {"seed": SEED, "replicates": REPLICATES, "resampling_unit": "complete observed scenario8 sequence",
                            "n_sequences": n, "n_rows": len(sequence), "paired_resampling": True,
                            "interval_type": "2.5 and 97.5 percentiles of resampled observed sequences",
                            "limitations": "Conditional descriptive sensitivity to this 21-sequence set. No exchangeability test, population coverage claim or multiplicity-adjusted inference. Zero-event intervals can collapse and do not bound unseen failure risk."},
              "comparisons": comparisons_out, "primary_failed_rows": failed_rows}
    (HERE / "POST_TEST_ANALYSIS.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"policies_verified": records_checked, "paired_comparisons": len(comparisons_out),
                      "primary_failed_rows": failed_rows}, indent=2))


if __name__ == "__main__":
    main()
