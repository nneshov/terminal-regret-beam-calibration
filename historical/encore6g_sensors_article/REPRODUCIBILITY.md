# Reproducing the frozen evaluation

The package contains these sibling directories:

```text
encore6g_sensors_article/
encore6g_sensors_stage2/
encore6g_sensors_stage3/
```

Run the commands below from their common parent. Evaluation uses the supplied
fitted models, frozen policy files and prepared inputs. Stage 1, the former
RAN-pivot directory and the original Vienna scanner CSV are not evaluation
dependencies. The original results remain the research record; repeated
evaluation is reproduction of already inspected data, not a new confirmation.

## Environment

The verified environment uses Python 3.12.14 and the exact versions in
`requirements-reproduction.txt`: NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0,
scikit-learn 1.8.0, joblib 1.5.3 and threadpoolctl 3.6.0. Use a separate Python
environment, then install:

```bash
python -m pip install -r encore6g_sensors_article/requirements-reproduction.txt
```

The evaluation commands below limit common BLAS/OpenMP thread pools to two.
Wall-clock timings depend on hardware and are not expected to reproduce
exactly. The verifier and byte downloader use only Python's standard library;
summary checks and evaluation require the scientific packages.

## Verify the delivered inputs

```bash
python encore6g_sensors_article/reproduce.py verify \
  --allow-missing-external --out verification_initial.json
```

This checks all files named in the original source/model/policy seals, every
prepared Vienna NPZ against its catalog, the binding of unlock records to the
actual frozen artifacts, and saved result provenance. It also verifies any
external source arrays that are present. Missing external arrays are reported
explicitly under `--allow-missing-external`; modified or mismatching arrays
still fail. No array values are interpreted during these hash checks.

The original seals cover 85 stage2 files and 33 stage3 files. All nine Vienna
partitions must be supplied as NPZ files, including their published test
partitions. Files named by a seal must remain at their recorded relative
paths, even if a particular file is used only as historical selection or audit
evidence. A missing sealed file is not repaired by weakening the verifier.

The preparation and unlock records retain their original historical status
strings. Read them with the later evaluation provenance. In particular, the
released test results are already known, and a repeated runner may retain an
original `first-evaluation` narrative flag. That flag does not make a
reproduction an independent experiment.

## Summarize and recompute the saved results

```bash
python encore6g_sensors_article/reproduce.py summarize \
  --out recomputed_saved_results
```

The output directory must not exist. This command recomputes the reported
numeric metrics from the saved per-policy cost and regret arrays, including
external sequence failure counts. It compares them with `all_metrics.csv`,
using the declared strict-loss tolerance, and writes:

- `stage2_all_primary_methods.csv`, containing every primary-objective method;
- `stage3_all_primary_methods.csv`, likewise retaining all primary methods;
- `OUTCOME_METRIC_CHECK.json`, with counts and the comparison result.

No raw beam powers, fitted model or training procedure is used for this
summary check. The recorded verification covers all 1,134 Vienna policy rows
and all 378 external policy rows, with 19,656 numeric comparisons. A complete
replay from the frozen models is the separate operation below.

## Create an isolated evaluation copy

```bash
python encore6g_sensors_article/reproduce.py make-copy \
  --dest rerun_01 --out copy_verification.json
```

The destination must be new. The helper copies all sealed inputs, the
prepared Vienna NPZ files, unlock records and sequence metadata while
preserving the three-directory layout. It omits existing evaluation results
and external power arrays. Its own verification then checks the relocated
copy. It copies 136 required stage inputs in the delivered configuration.

The copy is intended for frozen evaluation. It does not need the earlier
archives or research directories. Choose another new destination, such as
`rerun_02`, for another replay. Do not remove or replace the original
`results`, `models` or `frozen` directories.

## Restore external bytes without changing the seal

```bash
python rerun_01/encore6g_sensors_article/reproduce.py fetch-external \
  --out external_download_verification.json

python rerun_01/encore6g_sensors_article/reproduce.py verify \
  --out relocated_input_verification.json
```

The helper determines its default project root from its own path, so the
commands above operate on `rerun_01`. It fetches missing files only from the
public author repository at commit
`a95188eb527b94cc93d83e0b56d0f8cc27ae4dbf`, using the URLs in the frozen
`data/SOURCE_FILES.json`. It verifies exact byte counts, Git blob SHA1 and
the SHA256 values already recorded in `data/FILE_VERIFICATION.json`.
Existing cached files must match. Downloads are treated as opaque bytes;
there is no power-value analysis or source login.

The two power arrays total 3,310,336 bytes. Their hashes are:

```text
scenario1_power_linear.npy
4f5dc95bddd320b5d9fe741af711800b7308488ceba985f3fb62a0a62a386b70

scenario8_power_linear.npy
5a62b9f940a572bc2ca8a661d9152af0d92fa5fc2710444799b1c193d7e35047
```

Use this helper for a frozen reproduction. The original stage3
`fetch_sources.py` is the historical preparation downloader: its main entry
point rewrites `FILE_VERIFICATION.json` with new verification timestamps.
That JSON is now sealed, so running the historical downloader in the frozen
tree would invalidate the seal even if the downloaded bytes matched. The
article helper restores only source bytes and leaves sealed metadata intact.

The public author package invites research use and labels its code package
CC BY-NC-SA 4.0. A blanket unrestricted licence for every standalone array was
not established. The release therefore provides pinned download instructions
and source notices rather than redistributing the external raw power arrays.

## Replay Vienna into a new output directory

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python rerun_01/encore6g_sensors_stage2/run_evaluation.py \
  --operators B C A \
  --output rerun_01/encore6g_sensors_stage2/results_reproduction
```

The runner verifies its original seal, loads frozen models and thresholds,
and recomputes policy outcomes and the declared descriptive comparisons. It
does not refit models or select policies from test outcomes. The separate
output path preserves the original result tree. The overwrite option is not
needed and should not be used for these commands.

Compare the new results with the originals using the helper in the original
article directory:

```bash
python encore6g_sensors_article/reproduce.py compare --stage 2 \
  --candidate rerun_01/encore6g_sensors_stage2/results_reproduction \
  --out vienna_reproduction_comparison.json
```

The comparison pairs policy IDs, requires every declared policy for the
included operators, and checks all numeric outcome columns with absolute and
relative tolerance `1e-10`. It does not compare elapsed wall-clock times.

## Replay the external experiment in the disposable copy

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python rerun_01/encore6g_sensors_stage3/run_external.py \
  evaluate --scenarios 8 1

python encore6g_sensors_article/reproduce.py compare --stage 3 \
  --candidate rerun_01/encore6g_sensors_stage3/results \
  --out external_reproduction_comparison.json
```

The sealed external runner writes to its own `results` directory and refuses
an existing completed aggregate result. The disposable copy omits that
directory, so no sealed code needs to be edited and no original result needs
to be deleted. Retain the supplied source seal and original unlock records;
do not rerun preparation, fitting or sealing to reproduce this evaluation.

The replay reads the already published scenario8 test partition, applies the
frozen policies and repeats the critical-score and same-path ordering checks.
These are the original 21 held-out sequences, now used for reproduction.

## Portability evidence and input boundary

The relocation check used a new directory containing only the three sibling
project directories, with no stage1 or RAN-pivot directory. The copied sealed
files and nine NPZ inputs passed verification. The external arrays were then
downloaded anew through the article helper, and the original stage3 seal
remained valid. The delivered audit records are:

- `ORIGINAL_BUNDLE_VERIFICATION.json`;
- `RELOCATED_COPY_VERIFICATION.json`;
- `RELOCATED_DOWNLOAD_VERIFICATION.json`;
- `RELOCATED_IMPORT_CHECK.json`;
- `RELOCATED_STAGE2_REPLAY_COMPARISON.json`;
- `RELOCATED_STAGE3_REPLAY_COMPARISON.json`;
- `recomputed_saved_results/OUTCOME_METRIC_CHECK.json`.

Both relocated replays completed. All 1,134 Vienna policies across B/C/A and
all 378 external policies across scenarios 8/1 matched the original numeric
outcome metrics at absolute and relative tolerance `1e-10`. Fourteen imported
project modules resolved inside the relocated stage directories. The JSON
records retain the compared columns, policy counts, paths and success flags.
These checks establish this reproduction in the recorded environment; they
do not assert bitwise floating-point identity across all platforms.

The evaluation entry points and their imports resolve code, prepared data,
models and policies from the relocated stage directories. Stage3's optional
synthetic cross-check scripts also use the included stage2 sibling. They do
not require stage1. The historical Vienna raw-data preparation script has a
default path into the omitted RAN-pivot workspace; that default is irrelevant
to evaluation. To regenerate prepared Vienna data in a separate directory,
obtain the documented v1.0.5 source member and provide its path explicitly:

```bash
python encore6g_sensors_stage2/prepare_data.py \
  --source /absolute/path/to/scanner_data_5g.csv \
  --out vienna_data_rebuild
```

The source is the member
`Vienna-full-4G-5G-dataset-main/scanner/scanner_data_5g.csv` of the
`Vienna-full-4G-5G-dataset-v1.0.5.zip` release at
<https://zenodo.org/records/21372657>. Its recorded SHA256 is
`a8afb7aa81eaf622d93ba0f7e6e83edfc4c484445834690470c1667df53b0883`.
The raw CSV is unnecessary for the frozen evaluation commands above.
