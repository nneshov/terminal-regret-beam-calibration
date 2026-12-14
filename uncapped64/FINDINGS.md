# Full 64-prefix sensitivity findings

This fixed post-test secondary analysis completed in 75.24 seconds. All 38
verification checks passed. The original 39 protected files retain their
recorded hashes. Both models use the original 988 calibration rows in 21
whole sequences and 907 test rows in another 21 whole sequences. The nominal
sequence risk is 0.05 and the regret tolerance is 3 dB.

| Model | Calibration | Mean queries, cap16 | Mean queries, full64 | Failed test rows, full64 | Failed test sequences, full64 | Mean regret, full64 (dB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gaussian | Critical | 6.269019 | 6.269019 | 0 | 0/21 | 0.220144 |
| Gaussian | Path residual | 40.330761 | 16.561191 | 0 | 0/21 | 0.000910 |
| Gaussian | Fixed budget | 12.000000 | 12.000000 | 0 | 0/21 | 0.010602 |
| GMM | Critical | 4.880926 | 4.880926 | 3 | 3/21 | 0.134526 |
| GMM | Path residual | 9.934950 | 9.532525 | 0 | 0/21 | 0.000218 |
| GMM | Fixed budget | 7.000000 | 7.000000 | 1 | 1/21 | 0.044342 |

The failure counts in the cap16 and full64 policies are the same in all six
comparisons. Both critical policies and both calibrated fixed budgets have
unchanged selected beams, costs and regrets. The path policies can stop
between observations 17 and 63 under full64. Their test query ranges are
5 to 36 for the Gaussian and 5 to 20 for the GMM. No full64 policy requires a
complete 64-beam scan on these test records.

The full calibration paths were regenerated and both scores were recalibrated.
The resulting thresholds agree with the original thresholds to numerical
precision: 3.515997 and 5.640718 for the Gaussian critical and path scores,
and 2.608363 and 5.060083 for the GMM. The corrected budgets remain 12 and 7.
These values were recalculated, not carried forward as assumed thresholds.

The 16-to-64 jump accounts for much of the Gaussian path policy's original
cost. Its mean falls from 40.331 to 16.561 observations. The Gaussian critical
policy still uses 6.269 observations, which is 47.76% below its calibrated
budget of 12 and 62.15% below the recalibrated full-path residual policy.
All three have zero observed sequence failures. Their mean regrets differ,
as shown in the table. These are not comparisons at equal realized regret.

The GMM's primary sequence-risk shortfall remains. Its critical policy fails
in 3 of 21 test sequences. Removing the cap does not remedy this result.
Its fixed budget fails in one sequence and the path policy in none.

With equal weighting of complete test sequences, mean query counts under
full64 are 6.523227, 16.974868 and 12 for Gaussian critical, path and fixed
budget. The corresponding GMM values are 5.026255, 9.807763 and 7. These
sequence-level summaries are available in `per_sequence_metrics.csv`.

The checks reproduce all original capped-prefix calibration scores and all
six original test policies' cost, chosen beam and regret arrays. They also
verify the complete paid acquisition path, critical-score failure identity,
critical/path threshold order and pointwise cost/regret order.

This analysis supports a limited claim: the observed Gaussian cost advantage
over its own fixed budget and path-residual comparator survives full adaptive
continuation on these records. It also quantifies the inflation of the
original path comparison caused by the cap. The analysis uses previously
examined test data and provides no independent confirmation, new calibration
principle, or proof of a population failure probability below 5%.

The frozen analysis manifest has SHA256
`7f3225e36e3cb658545f80a8c233a6175f94e965947674977460e13d2efdc197`.
The complete machine-readable record is in `results.json`.
