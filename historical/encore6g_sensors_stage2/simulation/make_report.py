#!/usr/bin/env python3
"""Render the completed synthetic study; reads simulation outputs only."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
s = json.loads((HERE / "results/SUMMARY.json").read_text())
short = {"critical": "Critical", "path_residual": "Path residual",
         "worst_of_two_equal_halves_critical": "Maximum of two half-sample thresholds"}
methods = list(short)
rows, qrows, latexrows = [], [], []
for scenario in s["calibration_scenarios"]:
    n = scenario["n_calibration"]
    for method, result in scenario["methods"].items():
        risk, cost = result["test_violation_rate"], result["mean_queries"]
        lo, hi = risk["mc_normal_95_interval"]
        rows.append(f"| {n} | {short[method]} | {100*risk['mean']:.3f}% | {100*risk['mc_standard_error']:.3f} pp | [{100*lo:.3f}%, {100*hi:.3f}%] | {cost['mean']:.5f} | {cost['mc_standard_error']:.5f} |")
        q = result["q_stop_distribution"]["finite_quantiles"]
        qrows.append(f"| {n} | {short[method]} | {q['p05']:.4f} | {q['median']:.4f} | {q['p95']:.4f} | {q['min']:.4f} | {q['max']:.4f} |")
        latex_label = "Two-half maximum" if method == "worst_of_two_equal_halves_critical" else short[method]
        latexrows.append(f"{n} & {latex_label} & {100*risk['mean']:.3f} $\\pm$ {100*risk['mc_standard_error']:.3f} & {cost['mean']:.3f} $\\pm$ {cost['mc_standard_error']:.3f} \\\\")

report = r"""# Synthetic IID calibration study

The exact stopping-score construction behaved as predicted in a separate synthetic experiment with independently sampled calibration and test records. Critical calibration used fewer paid queries than simultaneous path calibration on every test vector. Its actual risk was higher, as the same-path ordering theorem permits. This experiment supplies an implementation check under the theorem's stated sampling assumptions. It does not add real measurements or change the interpretation of chronological field failures.

## Fixed experiment

The protocol in `PROTOCOL.json` was written before generating samples. The study used 500 independent replicates for each calibration size, 50 and 200. Every replicate contained a fresh calibration sample and 200 independent test vectors. The tolerance was 3 dB and the nominal marginal failure target was 5%. There were 125,000 synthetic calibration vectors and 200,000 synthetic test vectors in total.

The synthetic population was the saved A relative Gaussian mixture with eight components and regularization 1.0. Each record was drawn in a fixed five-dimensional orthonormal contrast basis, then projected into six beam powers. An independent common offset drawn from Normal(-90, 12²) dBm was added to all six powers. This is a sampling distribution constructed from an existing training artifact, not new field data. The independent common offset changes absolute power without changing beam regret.

The predictor was the already fitted A relative single-Gaussian model with covariance shrinkage 0.1. It was deliberately different from the eight-component generating distribution. The fixed acquisition rule used Gaussian UCB with beta=1 and paid for anchor beam 0 and every subsequent revealed beam. The stopping multiplier did not affect acquisition paths. No model was fitted and no field training, validation or test arrays were read. Independent SeedSequence child streams from seed 20261128 supplied every replicate in both scenarios. Ten replicates were pooled per path-generation call, then their traces were sliced for calibration and test replay.

The three rules were critical-score calibration, simultaneous path-residual calibration, and the maximum of two critical thresholds calibrated separately on the first and second halves of the same sample. Every half used alpha=0.05. All rules shared the exact same powers, predictor and query path within a replicate. The two-half construction is an IID conservatism comparator. Its halves are not simulated days or distribution shifts.

The unchanged implementation applied a positive scale floor of 1e-6, its strict quantile guard and the existing numerical failure definition regret > 3 + 1e-7 dB. All input artifacts and imported scientific source files were hashed before and after the experiment and remained unchanged. The completed run took {elapsed:.3f} seconds in the current environment; this is not a deployment latency benchmark.

## Marginal risk and paid observations

Each entry averages 500 replicate-level test estimates. Monte Carlo standard errors are the sample standard deviation of those estimates divided by sqrt(500). This preserves the shared-calibration dependence of test decisions within a replicate. The 95% intervals below are normal-approximation Monte Carlo intervals, not guarantees for an individual calibration sample.

| Calibration size | Rule | Mean test failure rate | MC SE of failure rate | 95% MC interval | Mean queries out of 6 | MC SE of mean queries |
| --- | --- | ---: | ---: | --- | ---: | ---: |
{rows}

The critical estimate at n=200 was 4.923%, with a Monte Carlo interval of [4.737%, 5.109%]. The interval includes 5%; the experiment is consistent with the marginal guarantee and does not establish it statistically. The guarantee follows from the theorem under exchangeability.

At n=50, the corrected order-statistic rank is 49, giving the sharper rank bound 2/51 = 3.922% when ties are handled as specified. The observed 4.024% estimate was slightly above that bound, by about 0.71 Monte Carlo standard errors. Its Monte Carlo interval contains the bound. At n=200, rank 191 gives 10/201 = 4.975%. This finite-rank difference explains why increasing the calibration size can increase realised risk while reducing query cost: the admissible discrete certificate is less conservative.

For n=50, each half has 25 records and selects its maximum critical score. Taking the larger of the two thresholds therefore uses the maximum across all 50 records, with a marginal rank bound of 1/51 = 1.961%. Its observed risk was 1.868%. This calculation does not transfer to temporal blocks with different distributions.

Critical calibration saved 1.50168 queries per vector relative to path-residual calibration at n=50; the paired MC SE was 0.01792. At n=200 the difference was 1.57767 queries with paired MC SE 0.00774. These are comparisons at a common nominal tolerance and risk target, not matched realised risks. Simultaneous path calibration was much more conservative for the terminal failure event, with respective observed risks of 0.054% and 0.074%.

A marginal guarantee does not imply that every calibration sample yields test risk below 5%. The finite test rate exceeded 5% in 144 of 500 critical-calibration replicates at n=50 and 194 of 500 at n=200. These counts include both calibration randomness and the variation of a 200-record test sample; they are not counts of theorem violations.

## Threshold distributions

All selected multipliers were finite and positive. These are quantiles across the 500 independently calibrated multipliers, not posterior uncertainty intervals.

| Calibration size | Rule | 5th percentile | Median | 95th percentile | Minimum | Maximum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{qrows}

## Identities and accounting

The code checked the terminal failure identity against direct stopped-path replay on all 600,000 test-policy combinations, with no exclusions for near ties and no mismatches. It checked critical-score <= simultaneous-path-score on 125,000 calibration records with no violations. On all 200,000 paired test vectors, critical calibration used no more observations than path-residual calibration and returned regret no smaller than path-residual calibration. Both orderings also held against the two-half maximum for these declared sample sizes. All 1,000 calibration sets obeyed the corresponding multiplier ordering.

No selected beam was unmeasured and every policy paid for between one and six observations. These checks concern implementation of this recorded-power query model. They do not establish RF airtime, energy or throughput savings.

## Interpretation and reproducibility

The result separates two claims. The finite-sample statement requires exchangeable calibration and new records, a fixed predictor and acquisition rule, and the stated stopping convention. The experiment instantiated those assumptions while using a single-Gaussian predictor for a non-Gaussian mixture population. It found the expected cost/risk ordering and marginal behaviour. It does not show that chronological drive-test snapshots are exchangeable, repair heldout failures, or justify selecting a model on calibration labels without accounting for that selection.

The executable is `run_iid_study.py`. It refuses to overwrite an existing results directory. Its only model inputs are the two saved A artifacts recorded in the protocol. `results/SUMMARY.json` contains the full protocol, artifact and code hashes, sample-stream hashes, marginal estimates, paired comparisons, threshold quantiles and check counts. `results/replicates.csv` contains all 3,000 method-by-replicate estimates. The two compressed `replicate_arrays_ncal*.npz` files retain every calibration score, test critical score, selected multiplier, paid query count and terminal regret. `make_report.py` regenerates this report and its figure from those saved results only.
"""
report = report.replace("{elapsed:.3f}", f"{s['elapsed_seconds']:.3f}")
report = report.replace("{rows}", "\n".join(rows)).replace("{qrows}", "\n".join(qrows))
(HERE / "REPORT.md").write_text(report)

table = r"""% Synthetic IID diagnostic; plus/minus values are replicate-based Monte Carlo SE.
\begin{table}[t]
\centering
\caption{Synthetic IID calibration using a fixed misspecified Gaussian predictor. Entries are means $\pm$ Monte Carlo standard errors across 500 independent calibration/test replicates per sample size; each replicate has 200 test records. Failure means terminal regret greater than 3 dB (up to the implementation tolerance). The nominal marginal target is 5\%.}
\label{tab:synthetic-iid}
\begin{tabular}{rlrr}
\hline
$n_{\mathrm{cal}}$ & Calibration rule & Failure rate (\%) & Paid queries \\
\hline
""" + "\n".join(latexrows) + r"""
\hline
\end{tabular}
\end{table}
"""
(HERE / "synthetic_table.tex").write_text(table)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7))
colors = ["#1367A7", "#CA6F1E", "#568442"]
labels = ["Critical", "Path residual", "Two-half maximum"]
offsets = [-.16, 0., .16]
for method, color, label, offset in zip(methods, colors, labels, offsets):
    x = np.arange(2) + offset
    risks = [sc["methods"][method]["test_violation_rate"] for sc in s["calibration_scenarios"]]
    costs = [sc["methods"][method]["mean_queries"] for sc in s["calibration_scenarios"]]
    axes[0].errorbar(x, [100*r["mean"] for r in risks],
                     yerr=[1.96*100*r["mc_standard_error"] for r in risks],
                     fmt="o", capsize=3, color=color, label=label)
    axes[1].errorbar(x, [r["mean"] for r in costs],
                     yerr=[1.96*r["mc_standard_error"] for r in costs],
                     fmt="o", capsize=3, color=color)
axes[0].axhline(5., color="#777777", ls="--", lw=1)
axes[0].set_ylabel("Marginal test failure rate (%)")
axes[0].set_ylim(-.15, 5.7)
axes[1].set_ylabel("Mean paid queries out of 6")
axes[1].set_ylim(3.3, 5.6)
for ax in axes:
    ax.set_xticks([0, 1], ["50", "200"])
    ax.set_xlabel("Calibration sample size")
    ax.set_xlim(-.4, 1.4)
    ax.grid(axis="y", alpha=.18)
fig.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.01))
fig.subplots_adjust(bottom=.25, wspace=.31)
fig.savefig(HERE / "synthetic_iid.pdf", bbox_inches="tight")
fig.savefig(HERE / "synthetic_iid.png", dpi=180, bbox_inches="tight")
print("Wrote REPORT.md, synthetic_table.tex, synthetic_iid.pdf and synthetic_iid.png")
