# Terminal-Regret Calibration for Sequential Beam Measurements

Code and reproducibility files for the manuscript **Terminal-Regret Calibration for Sequential Beam Measurements** (Sensors manuscript sensors-4775370). The repository contains the fixed models and outcomes used in the paper, the original training and evaluation programs, and independent checks. The manuscript itself is not included.

## Quick start

Use Python 3.13 and the versions in `requirements.txt`. A GPU is not required. From the repository root:

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B workflow.py verify
python -B workflow.py fetch --out inputs/deepsense
python -B workflow.py frozen --out runs/frozen
```

`fetch` downloads four DeepSense arrays from a pinned source revision and verifies their sizes and hashes. The arrays are not stored in this repository. If they are already available locally, use `python -B workflow.py fetch --out inputs/deepsense --from-directory /path/to/files`. The nine prepared Vienna partitions are included. Their original scanner CSV can be obtained from [Zenodo release v5](https://zenodo.org/records/21372657) for the optional raw preprocessing check.

Each `--out` path must be new. Results are written under that path; the supplied models, inputs and archived outcomes are not overwritten.

## Reproduction commands

```sh
python -B workflow.py legacy-replay --out runs/legacy
python -B workflow.py summaries --out runs/summaries
python -B workflow.py export-s7 --out runs/s7
python -B workflow.py revision --out runs/revision
python -B workflow.py uncapped --out runs/uncapped
python -B workflow.py paired --out runs/paired
python -B workflow.py synthetic --out runs/synthetic
python -B workflow.py crc --out runs/crc
python -B workflow.py theory --out runs/theory
python -B workflow.py independent --out runs/independent
python -B workflow.py displays --out runs/displays
```

`frozen` checks all saved Vienna and DeepSense policies. `legacy-replay` runs the original evaluation programs. The other actions reconstruct the supplementary results, full 64-beam paths, paired comparisons, synthetic study, direct CRC calculation, mathematical checks and figures. `export-s7` restores the 54 S7 configuration and selection files from byte-identical originals under `historical/`; it checks each file against the archived SHA-256 manifest. The original Vienna paired-comparison JSON is stored as `historical/encore6g_sensors_stage2/results/paired_comparisons.json.gz`; `verify` checks the SHA-256 of its uncompressed content against the original release record.

For full refitting and raw Vienna preparation:

```sh
python -B workflow.py train --out runs/refit_vienna --datasets vienna --evaluate-refits
python -B workflow.py train --out runs/refit_deepsense --datasets deepsense --evaluate-refits
python -B workflow.py prepare-vienna --source /path/to/scanner_data_5g.csv --out runs/vienna_prepared
```

Refitting repeats the fixed training and validation procedure on the same partitions. It is a reproducibility check, not an independent experiment. CPU timings depend on hardware; new timing measurements do not replace the historical values in the paper.

`RESULT_MAP.json` lists the inputs, commands and outputs for each table and figure. `verification/` contains the recorded checks. `RELEASE_SHA256.json` is the current file manifest; older manifests inside `verification/` document earlier packages. No code change or new scientific result is implied by the reduced file layout.
