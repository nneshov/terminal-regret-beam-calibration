import argparse
import json
from pathlib import Path

import pandas as pd

from independent_data_audit import sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    texfile = args.package / "beam_calibration.tex"
    text = texfile.read_text()
    s = args.package / "Supplementary_Tables"
    metrics = pd.read_csv(s / "S1_all_policy_metrics.csv")
    sequences = pd.read_csv(s / "S2_deepsense_per_sequence.csv").set_index(["policy_id", "sequence_id"])
    failures = pd.read_csv(s / "S5_gmm_failure_summary.csv")
    checked, missing = {}, []

    def table(label):
        pos = text.index("\\label{" + label + "}")
        return text[text.rfind("\\begin{table}", 0, pos):text.index("\\end{table}", pos)]

    def row(label, key, values):
        expected = " & ".join(values)
        checked[label] = checked.get(label, 0) + 1
        if expected not in table(label):
            missing.append({"table": label, "key": key, "expected": expected})

    def select(**conditions):
        own = metrics.loc[metrics.delta.eq(3) & metrics.alpha.eq(.05)]
        for key, value in conditions.items():
            own = own.loc[own[key].eq(value)]
        assert len(own) == 1, conditions
        return own.iloc[0]

    def cost_quantiles(z):
        return "/".join(f"{z[f'query_p{q}']:.1f}" for q in (25, 50, 75, 95))

    def regret_quantiles(z):
        return "/".join(f"{z[f'regret_db_p{q}']:.2f}" for q in (50, 95, 99))

    def interval(z, field, scale=1):
        return f"[{scale*z[field+'_cluster_bootstrap95_lo']:.2f}, {scale*z[field+'_cluster_bootstrap95_hi']:.2f}]"

    vienna = [("family_selected", "mixture_relative", "critical"),
              ("family_selected", "mixture_relative", "worst_day_critical"),
              ("fixed_reference", "mixture_relative_k4_r0.25", "worst_day_critical"),
              ("family_selected", "gaussian_relative", "critical"),
              ("family_selected", "masked_boosting", "worst_day_critical"),
              ("batch", "mixture_relative", "worst_day_critical"),
              ("fixed_budget", "mixture_relative", "validation_budget"),
              ("static", "optimal_training_static", "validation_size"),
              ("full", "full_scan", "none")]
    for op in ("B", "C"):
        for analysis, family, calibration in vienna:
            z = select(operator=op, analysis=analysis, family=family, calibration=calibration)
            row("tab:vienna-distribution", z.policy_id, [f"{z.mean_queries:.3f}", cost_quantiles(z), interval(z, "mean_queries"),
                f"{100*z.violation_rate:.2f}", interval(z, "row_violation_rate", 100), f"{z.mean_regret_db:.3f}", regret_quantiles(z), f"{z.max_regret_db:.2f}"])
    external = [("sequential", "gmm4_relative", "critical", "sequence"),
                ("sequential", "gmm4_relative", "path_residual", "sequence"),
                ("fixed_budget", "gmm4_relative", "sufficient_cost_rank", "sequence"),
                ("batch", "gmm4_relative", "critical", "sequence"),
                ("sequential", "gaussian_relative", "critical", "sequence"),
                ("sequential", "gaussian_relative", "path_residual", "sequence"),
                ("fixed_budget", "gaussian_relative", "sufficient_cost_rank", "sequence"),
                ("batch", "gaussian_relative", "critical", "sequence"),
                ("static", "training_greedy_rank", "sufficient_cost_rank", "sequence"),
                ("static", "training_mean_rank", "sufficient_cost_rank", "sequence"),
                ("full", "full_scan", "none", "none")]
    for kind, model, calibration, unit in external:
        z = select(scenario=8, kind=kind, model_id=model, calibration=calibration, calibration_unit=unit)
        failure_interval = "Structural zero" if kind == "full" else f"[{100*z.sequence_failure_iid_cp95_lo:.2f}, {100*z.sequence_failure_iid_cp95_hi:.2f}]"
        row("tab:external-distribution", z.policy_id, [f"{z.mean_queries:.3f}", cost_quantiles(z), interval(z, "mean_queries"),
            f"{z.mean_regret_db:.3f}", regret_quantiles(z), f"{z.max_regret_db:.2f}", f"{int(z.sequence_failure_count)}/21", failure_interval])
    for _, z in failures.iterrows():
        row("tab:gmm-failure-trace", z.row_id, [str(int(z.sequence_id)), str(int(z.sequence_length)), str(int(z.stopped_cost)),
            str(int(z.first_sufficient_cost)), f"{z.regret_db:.3f}", f"{z.best_hidden_mean:.3f}", f"{z.best_hidden_sd:.3f}", f"{z.best_hidden_upper:.3f}", f"{z.critical_score:.3f}"])
    for seq in range(63, 84):
        gmm = sequences.loc["e0289", seq]
        normal = sequences.loc["e0217", seq]
        row("tab:sequence-failures", str(seq), [str(seq), str(int(gmm.n_rows)), str(int(sequences.loc["e0301", seq].violating_rows)),
            str(int(gmm.violating_rows)), f"{gmm.mean_queries:.2f}", str(int(sequences.loc["e0229", seq].violating_rows)),
            str(int(normal.violating_rows)), f"{normal.mean_queries:.2f}"])
    result = {"scope": "Exact displayed decimal checks against supplementary tables independently verified from outcomes.",
              "table_rows_checked": checked, "mismatch_count": len(missing), "mismatches": missing,
              "tex_sha256": sha(texfile), "script_sha256": sha(Path(__file__))}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
