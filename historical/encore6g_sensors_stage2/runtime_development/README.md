# Sequential software runtime

Stopped single-vector software execution with a local scalar callback, on train/validation data only.

CPU: AMD EPYC 9V74 80-Core Processor; two requested CPU threads. Each case uses 200 chronological validation vectors after 20 warm-up decisions.

| Operator | Case/model | Acquisition | Median ms | p95 ms | Mean paid queries | Mean model calls |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A | prespecified_reference: gaussian_relative_s0.1 | ucb | 0.1949 | 0.2803 | 4.045 | 3.970 |
| A | prespecified_reference: mixture_relative_k4_r0.25 | ucb | 0.5842 | 0.9416 | 3.830 | 3.740 |
| B | prespecified_reference: gaussian_relative_s0.1 | ucb | 0.2111 | 0.3871 | 4.190 | 4.180 |
| B | prespecified_reference: mixture_relative_k4_r0.25 | ucb | 0.5740 | 1.0024 | 4.045 | 4.045 |
| C | prespecified_reference: gaussian_relative_s0.1 | ucb | 0.2449 | 0.3798 | 4.745 | 4.690 |
| C | prespecified_reference: mixture_relative_k4_r0.25 | ucb | 0.6944 | 1.2367 | 4.675 | 4.610 |
| A | frozen_primary_mixture_model_acquisition: mixture_relative_k8_r0.25 | mixture_ei_delta | 1.0711 | 1.8580 | 3.660 | 6.245 |
| B | frozen_primary_mixture_model_acquisition: mixture_relative_k8_r1 | ei_delta | 0.7542 | 1.3473 | 4.280 | 4.280 |
| C | frozen_primary_mixture_model_acquisition: mixture_relative_k8_r0.25 | mixture_ei_delta | 1.1638 | 2.2284 | 4.335 | 7.620 |

All timing cases use delta=3 dB and q=1.5. Frozen primary mixture model/acquisition also timed; q fixed at 1.5 for every timing case.

Callback-only decisions exactly matched the shared offline replay for 2016 train/validation decisions, including absolute/relative Gaussian models, GMM, masked boosting and both exact mixture EI variants. The checks compare chosen beams, costs, complete queried prefixes and masks, callback accounting and hidden NaNs.

The timer covers the stopped single-vector decision loop and a local scalar-return callback. It excludes model/data loading, RF acquisition delay, E2 transport and live actuation. These are observed CPU software timings from one process, not a hard latency bound or a deployed RAN result.

The shared formulas calculate posterior gains from only paid observations. Acquisition uses raw SD; stopping uses the same 1e-6 floor as the normalized offline replay. Exact mixture EI performs an extra component-posterior evaluation only when continuing. Fresh model objects are loaded for each case, their mask caches are cleared, and 20 decisions warm them before timing.

`runtime_report.json` records CPU/library/thread information, source/model/data hashes and exact sampled indices. `runtime_decisions.csv` retains individual chronological times and model-call counts; `online_equivalence.json` records each comparison case. No A test or B/C test is loaded by this script.

Reproduce from the stage 2 directory with `python runtime_development.py --out runtime_reproduction`. The script rejects overwriting completed runtime evidence.
