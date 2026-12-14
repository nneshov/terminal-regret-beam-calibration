# Full 64-prefix sensitivity analysis

This is one post-test secondary analysis of the effect of the original jump
from 16 adaptive beam observations to a complete 64-beam scan. It reuses the
same scenario-8 calibration and test records. It is not independent
confirmation, a new primary result, or evidence of a new calibration method.

The settings and input hashes were frozen in `analysis_manifest.json` before
calculating the new outcomes. Both saved models are used. The regret tolerance
is 3 dB and the nominal risk target is 0.05. Calibration uses the same 21 whole
sequences and evaluation uses the same 21 test sequences. Each initial anchor
costs one observation. The unchanged UCB acquisition rule uses beta = 1.

Every beam can now be acquired individually, so stopping is permitted after
each of the 64 paid observations. Both the critical score and the simultaneous
path-residual score are recalibrated on the complete calibration paths. The
fixed budget is calibrated from the same paths by the original sufficient-cost
rank rule. There is no model fitting, parameter search, risk frontier, or
adaptation after seeing the new results.

## Reproduction

Use the original `encore6g_sensors_stage3` directory supplied with the research
archive. Its sealed files must be unchanged. The script imports its original
model and replay code. Python, NumPy, SciPy, scikit-learn, pandas and joblib are
required. Versions from this run are recorded in the analysis manifest.

Copy `run_uncapped64.py` to a new empty output directory, then run:

```bash
python run_uncapped64.py --stage3 /absolute/path/to/encore6g_sensors_stage3 --prepare
python run_uncapped64.py --stage3 /absolute/path/to/encore6g_sensors_stage3 --run
```

The preparation step copies the necessary metadata into a local input adapter.
It fetches the one power file from the exact author-repository commit if the
file is absent, verifies the original SHA256, and freezes the manifest. It
does not interpret the power values. The guarded original loader subsequently
verifies the unchanged protocol, partitions, unlock and source hash.

The run has a 600-second computation limit. It refuses to overwrite a prior
attempt or alter a frozen manifest. For a repeat, use a new directory and
preserve the earlier outputs. All files are written beside the script. The
original research directory remains unchanged.

## Outputs

- `analysis_manifest.json` records the fixed settings, script hash and input
  hashes. The original cap16 outcomes were already known when it was written.
- `recalibrated_policies.json` records the new thresholds and budgets. Within
  this run they are calculated before loading the test values.
- `calibration_metrics.csv` and `calibration_scores.npz` contain the calibration
  outcomes and record- and sequence-level scores.
- `uncapped64_metrics.csv`, `cap_comparison.csv` and `cap_differences.csv`
  contain the matched test summaries.
- `per_sequence_metrics.csv` contains each sequence's cost, regret and failures
  for the new policies and original cap16 test policies.
- `outcomes_and_orders.npz` contains the full calibration/test query orders,
  row/sequence identifiers and stopped test outcomes.
- `results.json` contains all numerical summaries, checks and interpretation
  limits. `RUN_STATUS.json` distinguishes completion from a partial run.

The verification checks whether the first 16 adaptive prefixes plus a full
scan reproduce the original saved calibration scores and test outcomes. It
also checks paid query counts, original anchors, score and threshold order,
the critical-score failure identity and the pointwise cost/regret order. The
query order after the first 16 observations changes under the uncapped rule.
The original cap16 policy has no stopping decision in that tail.

Exclude `input_adapter/` from the deliverable archive. It contains copied
metadata and the retrieved raw source file, which can be fetched again from
the pinned URL. Do not redistribute that raw power file as part of the paper.

Any cost difference here measures sensitivity to the acquisition cap and
recalibration. The same previously examined test data cannot provide new
independent statistical evidence, and 21 test sequences do not establish a
population failure rate below 5%.
