import argparse
import hashlib
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import beta


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Audit:
    def __init__(self):
        self.checked = 0
        self.bad = []
        self.sources = {}

    def source(self, path):
        self.sources[str(path)] = sha(path)
        return path

    def equal(self, name, actual, expected, tolerance=5e-10):
        self.checked += np.size(actual)
        if not np.allclose(actual, expected, rtol=0, atol=tolerance, equal_nan=True):
            self.bad.append({"check": name, "actual": np.asarray(actual).tolist(), "expected": np.asarray(expected).tolist()})


def stats(cost, regret, delta, beams):
    bad = regret > delta + 1e-7
    result = dict(mean_queries=cost.mean(), mean_regret_db=regret.mean(),
                  violation_count=bad.sum(), violation_rate=bad.mean(),
                  min_queries=cost.min(), max_queries=cost.max(),
                  max_regret_db=regret.max(), full_scan_fraction=(cost == beams).mean())
    for label, x in (("query", cost), ("regret_db", regret)):
        for q in (25, 50, 75, 90, 95, 99):
            result[f"{label}_p{q}"] = np.quantile(x, q / 100, method="linear")
    result.update(p95_regret_db=result["regret_db_p95"], p99_regret_db=result["regret_db_p99"])
    return result


def cp(k, n):
    return [0.0 if k == 0 else beta.ppf(.025, k, n - k + 1),
            1.0 if k == n else beta.ppf(.975, k + 1, n - k)]


def check_row(audit, label, actual, saved):
    for name, value in actual.items():
        if name in saved.index and not pd.isna(saved[name]):
            audit.equal(label + "/" + name, value, saved[name])


def cohorts(audit, root, supplement):
    s1 = pd.read_csv(audit.source(supplement / "S1_all_policy_metrics.csv")).set_index("policy_id")
    s2 = pd.read_csv(audit.source(supplement / "S2_deepsense_per_sequence.csv")).set_index(["policy_id", "sequence_id"])
    s3 = pd.read_csv(audit.source(supplement / "S3_vienna_per_date.csv")).set_index(["policy_id", "date"])
    assert len(s1) == 1512 and s1.index.is_unique and s2.index.is_unique and s3.index.is_unique
    counts = []
    for dataset, cohort in [("vienna", x) for x in "ABC"] + [("deepsense", x) for x in (1, 8)]:
        original = pd.read_csv(audit.source(root / dataset / "results/all_metrics.csv"))
        original = original.loc[original["operator" if dataset == "vienna" else "scenario"].eq(cohort)]
        if dataset == "vienna":
            file = root / dataset / "data" / ("ready" if cohort == "A" else "locked") / f"{cohort}_test.npz"
            with np.load(audit.source(file), allow_pickle=False) as data:
                group = data["cell_id"].copy()
                dates = data["date"].copy()
                powers = data["power"].copy()
            beams = powers.shape[1]
            result_file = root / dataset / "results" / cohort / "policy_outcomes.npz"
        else:
            beams = 64
            result_file = root / dataset / "results" / f"scenario{cohort}_outcomes.npz"
        with np.load(audit.source(result_file), allow_pickle=False) as stored:
            if dataset == "deepsense":
                group = stored["sequence_id"].copy()
            groups = np.unique(group)
            selectors = [np.flatnonzero(group == g) for g in groups]
            sizes = np.array([len(ix) for ix in selectors])
            weights = np.random.default_rng(20261127).multinomial(len(groups), np.repeat(1 / len(groups), len(groups)), size=2000)
            totals = weights * sizes
            denominators = totals.sum(axis=1)
            for record in original.to_dict("records"):
                pid = record["policy_id"]
                saved = s1.loc[pid]
                c, r = stored[pid + "_cost"], stored[pid + "_regret"]
                fail = r > record["delta"] + 1e-7
                actual = stats(c, r, record["delta"], beams)
                check_row(audit, pid, actual, saved)
                check_row(audit, pid + "/original", actual, pd.Series(record))
                means = np.array([[c[ix].mean(), r[ix].mean(), fail[ix].mean()] for ix in selectors])
                audit.equal(pid + "/equal_group", means.mean(axis=0), saved[["equal_group_mean_queries", "equal_group_mean_regret_db", "equal_group_row_violation_rate"]].astype(float))
                draws = totals @ means / denominators[:, None]
                for j, field in enumerate(("mean_queries", "mean_regret_db", "row_violation_rate")):
                    audit.equal(pid + "/bootstrap/" + field, np.quantile(draws[:, j], [.025, .975]),
                                saved[[field + "_cluster_bootstrap95_lo", field + "_cluster_bootstrap95_hi"]].astype(float))
                if dataset == "deepsense":
                    sequence_bad = np.array([fail[ix].any() for ix in selectors])
                    audit.equal(pid + "/sequence_count", sequence_bad.sum(), saved.sequence_failure_count)
                    audit.equal(pid + "/cp", cp(sequence_bad.sum(), len(groups)), saved[["sequence_failure_iid_cp95_lo", "sequence_failure_iid_cp95_hi"]].astype(float))
                    audit.equal(pid + "/sequence_bootstrap", np.quantile(weights @ sequence_bad / len(groups), [.025, .975]), saved[["sequence_failure_cluster_bootstrap95_lo", "sequence_failure_cluster_bootstrap95_hi"]].astype(float))
                    expected_rank = record["calibration_unit"] == "sequence" and math.ceil((record["calibration_units"] + 1) * (1 - record["alpha"])) > record["calibration_units"]
                    audit.equal(pid + "/rank_flag", expected_rank, saved.rank_forces_full_scan)
                    if expected_rank:
                        audit.equal(pid + "/rank_forced_cost", c, np.full(len(c), 64))
                        audit.equal(pid + "/rank_forced_regret", r, np.zeros(len(r)))
                    for g, ix in zip(groups, selectors):
                        detail = stats(c[ix], r[ix], record["delta"], beams)
                        detail.update(n_rows=len(ix), violating_rows=fail[ix].sum(), any_violation=fail[ix].any())
                        check_row(audit, pid + f"/sequence{g}", detail, s2.loc[pid, g])
                else:
                    mask = stored[pid + "_mask"].astype(np.uint64)
                    bits = (mask[:, None] >> np.arange(beams, dtype=np.uint64)) & 1
                    choice = stored[pid + "_chosen"]
                    audit.equal(pid + "/paid_mask", bits.sum(axis=1), c)
                    audit.equal(pid + "/measured_choice", bits[np.arange(len(c)), choice], np.ones(len(c)))
                    audit.equal(pid + "/returned_max", np.max(np.where(bits, powers, -np.inf), axis=1), powers[np.arange(len(c)), choice])
                    audit.equal(pid + "/raw_regret", powers.max(axis=1) - powers[np.arange(len(c)), choice], r)
                    for day in np.unique(dates):
                        ix = dates == day
                        detail = stats(c[ix], r[ix], record["delta"], beams)
                        detail["n_rows"] = int(ix.sum())
                        check_row(audit, pid + "/date/" + day, detail, s3.loc[pid, day])
            counts.append({"dataset": dataset, "cohort": str(cohort), "policies": len(original), "rows": len(group), "groups": len(groups)})
        print("Verified cohort", dataset, cohort, "policies", len(original), flush=True)
    return counts


def uncapped(audit, package):
    folder = package / "Reproducibility/uncapped64"
    saved = pd.read_csv(audit.source(package / "Supplementary_Tables/S4_full_path_metrics.csv")).set_index("policy_key")
    perseq = pd.read_csv(audit.source(package / "Supplementary_Tables/S4_full_path_per_sequence.csv")).set_index(["policy_key", "sequence_id"])
    with np.load(audit.source(folder / "outcomes_and_orders.npz"), allow_pickle=False) as z:
        groups = np.unique(z["test_sequence_id"])
        selectors = [np.flatnonzero(z["test_sequence_id"] == g) for g in groups]
        sizes = np.array([len(ix) for ix in selectors])
        weights = np.random.default_rng(20261127).multinomial(len(groups), np.repeat(1 / len(groups), len(groups)), size=2000)
        totals = weights * sizes
        for key, record in saved.iterrows():
            c, r = z[key + "_cost"], z[key + "_regret_db"]
            f = r > 3 + 1e-7
            check_row(audit, key, stats(c, r, 3, 64), record)
            means = np.array([[c[ix].mean(), r[ix].mean(), f[ix].mean()] for ix in selectors])
            boot = totals @ means / totals.sum(axis=1)[:, None]
            for j, field in enumerate(("mean_queries", "mean_regret_db", "row_violation_rate")):
                audit.equal(key + "/bootstrap/" + field, np.quantile(boot[:, j], [.025, .975]), record[[field + "_cluster_bootstrap95_lo", field + "_cluster_bootstrap95_hi"]].astype(float))
            failures = sum(f[ix].any() for ix in selectors)
            audit.equal(key + "/cp", cp(failures, len(groups)), record[["sequence_failure_iid_cp95_lo", "sequence_failure_iid_cp95_hi"]].astype(float))
            for g, ix in zip(groups, selectors):
                detail = stats(c[ix], r[ix], 3, 64)
                detail.update(n_rows=len(ix), violating_rows=f[ix].sum(), any_violation=f[ix].any())
                check_row(audit, key + f"/sequence{g}", detail, perseq.loc[key, g])
    return len(saved)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = Audit()
    root = args.package / "Reproducibility/beam-calibration"
    manifest = json.loads(audit.source(root / "MANIFEST.json").read_text())
    manifest_errors = [key for key, digest in manifest.items() if not (root / key).is_file() or sha(root / key) != digest]
    counts = cohorts(audit, root, args.package / "Supplementary_Tables")
    uncapped_count = uncapped(audit, args.package)
    report = {"scope": "Independent numerical reductions and grouped uncertainty checks of supplied outcomes; no original analysis code imported, no models fitted or policies selected.",
              "cohorts": counts, "uncapped_policies": uncapped_count,
              "manifest_errors": manifest_errors, "numeric_values_checked": int(audit.checked),
              "mismatch_count": len(audit.bad), "mismatches": audit.bad,
              "input_sha256": audit.sources, "script_sha256": sha(Path(__file__)),
              "sources_unchanged": all(sha(Path(path)) == digest for path, digest in audit.sources.items())}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("numeric_values_checked", "mismatch_count", "manifest_errors", "sources_unchanged")}), flush=True)


if __name__ == "__main__":
    main()
