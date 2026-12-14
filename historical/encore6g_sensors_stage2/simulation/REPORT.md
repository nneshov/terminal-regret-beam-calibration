# Synthetic IID calibration study

The exact stopping-score construction behaved as predicted in a separate synthetic experiment with independently sampled calibration and test records. Critical calibration used fewer paid queries than simultaneous path calibration on every test vector. Its actual risk was higher, as the same-path ordering theorem permits. This experiment supplies an implementation check under the theorem's stated sampling assumptions. It does not add real measurements or change the interpretation of chronological field failures.

## Fixed experiment

The protocol in `PROTOCOL.json` was written before generating samples. The study used 500 independent replicates for each calibration size, 50 and 200. Every replicate contained a fresh calibration sample and 200 independent test vectors. The tolerance was 3 dB and the nominal marginal failure target was 5%. There were 125,000 synthetic calibration vectors and 200,000 synthetic test vectors in total.

The synthetic population was the saved A relative Gaussian mixture with eight components and regularization 1.0. Each record was drawn in a fixed five-dimensional orthonormal contrast basis, then projected into six beam powers. An independent common offset drawn from Normal(-90, 12²) dBm was added to all six powers. This is a sampling distribution constructed from an existing training artifact, not new field data. The independent common offset changes absolute power without changing beam regret.

The predictor was the already fitted A relative single-Gaussian model with covariance shrinkage 0.1. It was deliberately different from the eight-component generating distribution. The fixed acquisition rule used Gaussian UCB with beta=1 and paid for anchor beam 0 and every subsequent revealed beam. The stopping multiplier did not affect acquisition paths. No model was fitted and no field training, validation or test arrays were read. Independent SeedSequence child streams from seed 20261128 supplied every replicate in both scenarios. Ten replicates were pooled per path-generation call, then their traces were sliced for calibration and test replay.

The three rules were critical-score calibration, simultaneous path-residual calibration, and the maximum of two critical thresholds calibrated separately on the first and second halves of the same sample. Every half used alpha=0.05. All rules shared the exact same powers, predictor and query path within a replicate. The two-half construction is an IID conservatism comparator. Its halves are not simulated days or distribution shifts.

The unchanged implementation applied a positive scale floor of 1e-6, its strict quantile guard and the existing numerical failure definition regret > 3 + 1e-7 dB. All input artifacts and imported scientific source files were hashed before and after the experiment and remained unchanged. The completed run took 2.702 seconds in the current environment; this is not a deployment latency benchmark.

## Marginal risk and paid observations

Each entry averages 500 replicate-level test estimates. Monte Carlo standard errors are the sample standard deviation of those estimates divided by sqrt(500). This preserves the shared-calibration dependence of test decisions within a replicate. The 95% intervals below are normal-approximation Monte Carlo intervals, not guarantees for an individual calibration sample.

| Calibration size | Rule | Mean test failure rate | MC SE of failure rate | 95% MC interval | Mean queries out of 6 | MC SE of mean queries |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| 50 | Critical | 4.024% | 0.144 pp | [3.742%, 4.306%] | 3.80456 | 0.01809 |
| 50 | Path residual | 0.054% | 0.008 pp | [0.039%, 0.069%] | 5.30624 | 0.00985 |
| 50 | Maximum of two half-sample thresholds | 1.868% | 0.098 pp | [1.677%, 2.059%] | 4.24901 | 0.02099 |
| 200 | Critical | 4.923% | 0.095 pp | [4.737%, 5.109%] | 3.61374 | 0.00851 |
| 200 | Path residual | 0.074% | 0.009 pp | [0.057%, 0.091%] | 5.19141 | 0.00533 |
| 200 | Maximum of two half-sample thresholds | 3.760% | 0.085 pp | [3.593%, 3.927%] | 3.76540 | 0.01014 |

The critical estimate at n=200 was 4.923%, with a Monte Carlo interval of [4.737%, 5.109%]. The interval includes 5%; the experiment is consistent with the marginal guarantee and does not establish it statistically. The guarantee follows from the theorem under exchangeability.

At n=50, the corrected order-statistic rank is 49, giving the sharper rank bound 2/51 = 3.922% when ties are handled as specified. The observed 4.024% estimate was slightly above that bound, by about 0.71 Monte Carlo standard errors. Its Monte Carlo interval contains the bound. At n=200, rank 191 gives 10/201 = 4.975%. This finite-rank difference explains why increasing the calibration size can increase realised risk while reducing query cost: the admissible discrete certificate is less conservative.

For n=50, each half has 25 records and selects its maximum critical score. Taking the larger of the two thresholds therefore uses the maximum across all 50 records, with a marginal rank bound of 1/51 = 1.961%. Its observed risk was 1.868%. This calculation does not transfer to temporal blocks with different distributions.

Critical calibration saved 1.50168 queries per vector relative to path-residual calibration at n=50; the paired MC SE was 0.01792. At n=200 the difference was 1.57767 queries with paired MC SE 0.00774. These are comparisons at a common nominal tolerance and risk target, not matched realised risks. Simultaneous path calibration was much more conservative for the terminal failure event, with respective observed risks of 0.054% and 0.074%.

A marginal guarantee does not imply that every calibration sample yields test risk below 5%. The finite test rate exceeded 5% in 144 of 500 critical-calibration replicates at n=50 and 194 of 500 at n=200. These counts include both calibration randomness and the variation of a 200-record test sample; they are not counts of theorem violations.

## Threshold distributions

All selected multipliers were finite and positive. These are quantiles across the 500 independently calibrated multipliers, not posterior uncertainty intervals.

| Calibration size | Rule | 5th percentile | Median | 95th percentile | Minimum | Maximum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 50 | Critical | 1.0683 | 1.4496 | 1.9829 | 0.9457 | 2.3299 |
| 50 | Path residual | 2.4377 | 3.0022 | 3.7417 | 1.9860 | 4.5283 |
| 50 | Maximum of two half-sample thresholds | 1.2569 | 1.7699 | 2.5649 | 1.0194 | 3.4959 |
| 200 | Critical | 1.1684 | 1.3326 | 1.5288 | 1.0685 | 1.6777 |
| 200 | Path residual | 2.5402 | 2.7995 | 3.1066 | 2.2250 | 3.3831 |
| 200 | Maximum of two half-sample thresholds | 1.2423 | 1.4296 | 1.7200 | 1.1342 | 1.9124 |

## Identities and accounting

The code checked the terminal failure identity against direct stopped-path replay on all 600,000 test-policy combinations, with no exclusions for near ties and no mismatches. It checked critical-score <= simultaneous-path-score on 125,000 calibration records with no violations. On all 200,000 paired test vectors, critical calibration used no more observations than path-residual calibration and returned regret no smaller than path-residual calibration. Both orderings also held against the two-half maximum for these declared sample sizes. All 1,000 calibration sets obeyed the corresponding multiplier ordering.

No selected beam was unmeasured and every policy paid for between one and six observations. These checks concern implementation of this recorded-power query model. They do not establish RF airtime, energy or throughput savings.

## Interpretation and reproducibility

The result separates two claims. The finite-sample statement requires exchangeable calibration and new records, a fixed predictor and acquisition rule, and the stated stopping convention. The experiment instantiated those assumptions while using a single-Gaussian predictor for a non-Gaussian mixture population. It found the expected cost/risk ordering and marginal behaviour. It does not show that chronological drive-test snapshots are exchangeable, repair heldout failures, or justify selecting a model on calibration labels without accounting for that selection.

The executable is `run_iid_study.py`. It refuses to overwrite an existing results directory. Its only model inputs are the two saved A artifacts recorded in the protocol. `results/SUMMARY.json` contains the full protocol, artifact and code hashes, sample-stream hashes, marginal estimates, paired comparisons, threshold quantiles and check counts. `results/replicates.csv` contains all 3,000 method-by-replicate estimates. The two compressed `replicate_arrays_ncal*.npz` files retain every calibration score, test critical score, selected multiplier, paid query count and terminal regret. `make_report.py` regenerates this report and its figure from those saved results only.
