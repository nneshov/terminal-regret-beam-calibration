import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from independent_data_audit import Audit, sha


def predictor(model):
    mixture = hasattr(model, "weights")
    weights = model.weights if mixture else np.ones(1)
    means = model.means if mixture else model.mean[None, :]
    covariances = model.covariances if mixture else model.covariance[None, :, :]
    anchor = int(model.anchor)
    beams = means.shape[1]

    @lru_cache(maxsize=256)
    def parameters(selected):
        others = [b for b in selected if b != anchor]
        h = np.zeros((len(others), beams))
        if others:
            h[np.arange(len(others)), others] = 1
            h[:, anchor] = -1
        components = []
        for mean, cov in zip(means, covariances):
            if others:
                gram = h @ cov @ h.T
                chol = np.linalg.cholesky(gram)
                gain = np.linalg.solve(gram, h @ cov).T
                posterior = cov - gain @ h @ cov
                logdet = 2 * np.log(np.diag(chol)).sum()
            else:
                chol, gain, posterior, logdet = np.empty((0, 0)), np.empty((beams, 0)), cov, 0.0
            components.append((mean, chol, gain, posterior, logdet, mean @ h.T))
        return others, components

    def conditional(power, paid):
        selected = tuple(sorted(int(v) for v in paid))
        others, components = parameters(selected)
        hidden = np.array([b for b in range(beams) if b not in selected])
        best = selected[int(np.argmax(power[list(selected)]))]
        obs = power[others] - power[anchor]
        mu, var, logweight = [], [], []
        for weight, (prior, chol, gain, covariance, logdet, obs_mean) in zip(weights, components):
            residual = obs - obs_mean
            solved = solve_triangular(chol, residual, lower=True) if len(others) else np.empty(0)
            posterior = prior + gain @ residual
            mu.append(posterior[hidden] - posterior[best])
            var.append(np.diag(covariance)[hidden] + covariance[best, best] - covariance[hidden, best] - covariance[best, hidden])
            logweight.append(np.log(weight) - .5 * (solved @ solved + logdet + len(others) * np.log(2 * np.pi)))
        probability = np.exp(logweight - logsumexp(logweight))
        mu, var = np.asarray(mu), np.asarray(var)
        location = probability @ mu
        variance = probability @ (var + (mu - location) ** 2)
        scale = np.maximum(np.sqrt(np.maximum(variance, 0)), 1e-6)
        return best, hidden, location, scale

    return conditional


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = Audit()
    root = args.package / "Reproducibility/beam-calibration"
    specification = json.loads(audit.source(root / "deepsense/data/FILE_VERIFICATION.json").read_text())
    assert sha(audit.source(args.raw)) == specification["files"]["scenario8_power_linear"]["sha256"]
    powers = 10 * np.log10(np.load(args.raw, allow_pickle=False))
    split = json.loads(audit.source(root / "deepsense/data/manifests/scenario8_split.json").read_text())
    policies = json.loads(audit.source(root / "deepsense/frozen/POLICIES.json").read_text())
    scores = pd.read_csv(audit.source(args.package / "Supplementary_Tables/S7_deepsense_sequence_scores.csv")).set_index(["model", "split", "sequence_id"])
    summary = pd.read_csv(audit.source(args.package / "Supplementary_Tables/S5_gmm_failure_summary.csv"))
    trace = pd.read_csv(audit.source(args.package / "Supplementary_Tables/S5_gmm_failure_prefix_trace.csv"))
    orders_path = audit.source(args.package / "Reproducibility/uncapped64/outcomes_and_orders.npz")
    sys.path.insert(0, str(root / "deepsense"))
    manifest = json.loads((root / "MANIFEST.json").read_text())
    row_scores, prefix_checks = {}, 0
    computed_trace = {}
    with np.load(orders_path, allow_pickle=False) as archive:
        for name in ("gaussian_relative", "gmm4_relative"):
            model_path = root / "deepsense/models/8" / (name + ".joblib")
            assert sha(audit.source(model_path)) == manifest[str(model_path.relative_to(root))]
            model = joblib.load(model_path)
            conditional = predictor(model)
            policy = next(p for p in policies if p["scenario"] == 8 and p["model_id"] == name and p["kind"] == "sequential" and p["calibration"] == "critical" and p["calibration_unit"] == "sequence" and p["delta"] == 3 and p["alpha"] == .05)
            q = float(policy["q_stop"])
            for part in ("calibration", "test"):
                indices = np.array(split["row_indices"][part])
                seq = archive[part + "_sequence_id"]
                order = archive[name + "_" + part + "_full_query_order"]
                rowids = archive[part + "_row_id"].astype(str)
                assert len(indices) == len(seq) == len(order)
                values = np.full(len(indices), -np.inf)
                for j, raw_index in enumerate(indices):
                    x = powers[raw_index]
                    audit.equal(name + "/anchor", order[j, 0], model.anchor)
                    for cost in range(1, 17):
                        paid = order[j, :cost]
                        regret = x.max() - x[paid].max()
                        if regret <= 3 + 1e-7:
                            break
                        best, hidden, mu, sd = conditional(x, paid)
                        threshold = np.min((3 - mu) / sd)
                        values[j] = max(values[j], threshold)
                        if cost < 16:
                            audit.equal(name + "/path_next", hidden[np.argmax(mu + sd)], order[j, cost])
                        if name == "gmm4_relative" and part == "test" and rowids[j] in set(summary.row_id):
                            computed_trace[rowids[j], cost] = (best, hidden, mu, sd, threshold, regret)
                        prefix_checks += 1
                row_scores[name, part] = values
                for g in np.unique(seq):
                    ix = seq == g
                    saved = scores.loc[name, part, g]
                    audit.equal(name + f"/{part}/{g}/score", values[ix].max(), saved.score, tolerance=1e-8)
                    audit.equal(name + f"/{part}/{g}/n", ix.sum(), saved.n_rows)
                if part == "calibration":
                    maximum = max(values[seq == g].max() for g in np.unique(seq))
                    audit.equal(name + "/threshold", maximum + max(1e-9, abs(maximum) * 1e-12), q, tolerance=1e-8)
                print("Independent conditional-score verification", name, part, len(indices), flush=True)
            if name == "gmm4_relative":
                for _, row in summary.iterrows():
                    j = int(np.flatnonzero(rowids == row.row_id)[0])
                    x = powers[indices[j]]
                    full_regret = x.max() - np.maximum.accumulate(x[order[j]])
                    first_ok = int(np.flatnonzero(full_regret <= 3 + 1e-7)[0]) + 1
                    audit.equal(row.row_id + "/first_ok", first_ok, row.first_sufficient_cost)
                    audit.equal(row.row_id + "/critical", values[j], row.critical_score, tolerance=1e-8)
                    audit.equal(row.row_id + "/calibration_max", row_scores[name, "calibration"].max(), row.calibration_max_score, tolerance=1e-8)
                    audit.equal(row.row_id + "/sequence_length", (seq == row.sequence_id).sum(), row.sequence_length)
                    for _, step in trace.loc[trace.row_id.eq(row.row_id)].iterrows():
                        cost = int(step.cost)
                        if (row.row_id, cost) not in computed_trace:
                            best, hidden, mu, sd = conditional(x, order[j, :cost])
                            computed_trace[row.row_id, cost] = (best, hidden, mu, sd, np.min((3 - mu) / sd), full_regret[cost - 1])
                        best, hidden, mu, sd, threshold, regret = computed_trace[row.row_id, cost]
                        upper = mu + q * sd
                        glob = int(np.argmax(x))
                        pos = np.flatnonzero(hidden == glob)
                        expected = dict(new_beam=order[j, cost - 1], selected_beam=best, regret_db=regret,
                                        threshold=threshold, q=q, max_upper=upper.max(),
                                        best_hidden_actual_gain=x[glob] - x[best] if len(pos) else 0,
                                        best_hidden_upper=upper[pos[0]] if len(pos) else np.nan,
                                        original_stop=cost == row.stopped_cost, sufficient=cost >= first_ok)
                        for key, value in expected.items():
                            audit.equal(row.row_id + f"/prefix{cost}/{key}", value, step[key], tolerance=1e-8)
                        if cost == row.stopped_cost:
                            audit.equal(row.row_id + "/stopped_summary", [mu[pos[0]], sd[pos[0]], upper[pos[0]], upper.max(), x[glob] - x[best], best, glob],
                                        row[["best_hidden_mean", "best_hidden_sd", "best_hidden_upper", "stopped_max_upper", "best_hidden_actual", "returned_beam", "global_best_beam"]].astype(float), tolerance=1e-8)
                            assert threshold >= q and regret > 3
    report = {"scope": "Independent conditional Gaussian/mixture algebra on supplied frozen parameters and stored acquisition orders. No fitting, policy change, or new measurements.",
              "sequence_score_rows_verified": len(scores), "failure_trace_rows_verified": len(trace),
              "failure_summary_rows_verified": len(summary), "unacceptable_prefixes_checked": prefix_checks,
              "numeric_values_checked": int(audit.checked), "mismatch_count": len(audit.bad), "mismatches": audit.bad,
              "input_sha256": audit.sources, "script_sha256": sha(Path(__file__)),
              "sources_unchanged": all(sha(Path(path)) == digest for path, digest in audit.sources.items())}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("sequence_score_rows_verified", "failure_trace_rows_verified", "unacceptable_prefixes_checked", "mismatch_count")}), flush=True)


if __name__ == "__main__":
    main()
