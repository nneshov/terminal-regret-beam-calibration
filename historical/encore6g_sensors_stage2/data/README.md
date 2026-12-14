# Stage 2 prepared beam vectors

This directory contains a deterministic preparation of the Vienna 4G/5G Drive-Test Dataset v1.0.5 NR scanner records for snapshot-wise partial-query experiments. There are no fitted models or policy scores in this preparation. Operators B and C have model holdouts that remain locked until the research lead records the frozen method and hyperparameters.

## Source and scope

Source release: [Zenodo record 21372657](https://zenodo.org/records/21372657), archive `Vienna-full-4G-5G-dataset-v1.0.5.zip`. The extracted member is `Vienna-full-4G-5G-dataset-main/scanner/scanner_data_5g.csv`.

- Extracted source size: 193,318,325 bytes; 1,602,718 NR rows.
- Extracted source SHA-256: `a8afb7aa81eaf622d93ba0f7e6e83edfc4c484445834690470c1667df53b0883`.
- The source data and scanner documentation state a CC BY 4.0 licence. Retain the dataset attribution in a manuscript and any redistribution.
- The official scanner README says that NR records describe SSB measurements, with multiple detected cells and beams per measurement snapshot. Timestamps are UTC and coordinates are WGS84/EPSG:4326. Signal powers are in dBm. A preserved copy is `source_scanner_README.md`.
- The README does not establish that every configured SSB is always reported or that a missing beam has a known power. No detection threshold, exhaustive-reporting rule or equal-cost live probing mechanism is assumed here.

Each operator uses one n78 carrier. Beam indices are interpreted within a cell and carrier. The candidate sets below are all indices observed globally for that operator/carrier, not independently verified complete configured SSB codebooks.

| Operator | NR-ARFCN | Frequency | Candidate indices | Observed cell-snapshot groups | Complete vectors | Complete fraction |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| A | 636000 | 3.540 GHz | 0 through 5 | 320,023 | 33,387 | 10.433% |
| B | 639936 | 3.59904 GHz | 0 through 7 | 75,009 | 17,338 | 23.115% |
| C | 649920 | 3.7488 GHz | 0 through 7 | 89,767 | 7,795 | 8.684% |

The denominator contains observed cell-snapshot groups on the selected carrier, including incomplete groups. It does not include hypothetical undetected cells. Complete-vector selection is substantial and can depend on propagation and scanner detection. Results on this benchmark must therefore be described as conditional on complete observed candidate vectors. They do not establish performance on all road locations or on missing-beam cases. The selected carriers are FR1, not mmWave.

## Preparation rule

The first CSV pass reads only operator, carrier and time. It freezes the sorted calendar partitions in `manifests/split_A.json`, `split_B.json` and `split_C.json` before the second pass opens power columns. Hashing the source for provenance is not a model selection step.

Within each operator/carrier, a snapshot is keyed by `measurement_id`, timestamp and released `cell_id`. The script requires nonmissing identifiers and consistent `gnb_id` and `pci` within each such group. It does not join trajectories using PCI alone. Duplicate records for the same snapshot and beam are aggregated using their median RSRP. The numbers of extra duplicate records are 21 for A, 84 for B and 27 for C. Latitude and longitude use the median within the same snapshot and are retained for diagnostics.

An eligible vector has finite RSRP for every declared candidate. No unavailable powers are filled in. Each complete vector is retained, with no temporal-episode requirement. Chronological ordering uses timestamp, measurement ID and cell ID. This preparation retains the same 33,387 A vectors, all six powers, dates and split assignments as stage 1; the difference is a schema suited to static experiments with a variable candidate count.

Physical identity fields are the fields supplied in the release. Their presence is checked; this preparation does not independently validate the operator's network topology or reconstruct identities from location. Auxiliary dummy-ID descriptions in the official README should not be confused with the released `cell_id`/`gnb_id` fields used here.

## Fixed calendar partitions

| Operator | Train days / vectors | Validation days / vectors | Test days / vectors | Test status |
| --- | ---: | ---: | ---: | --- |
| A | 10 / 24,804 | 3 / 5,118 | 4 / 3,465 | Development data, already used in stage 1 |
| B | 6 / 11,204 | 2 / 3,455 | 2 / 2,679 | Locked model holdout |
| C | 6 / 4,335 | 2 / 1,996 | 2 / 1,464 | Locked model holdout |

For A, the existing 10/3/4 calendar division is preserved. Train dates are 2024-06-27, 2024-07-01, 2024-07-04, 2024-07-05, 2024-08-22, 2024-08-23, 2024-08-25, 2024-08-26, 2024-08-27 and 2024-08-28. Validation dates are 2024-08-30, 2024-10-13 and 2024-10-14. Its development test dates are 2024-10-26, 2024-10-27, 2025-02-08 and 2025-03-08.

For B and C, the rule uses sorted dates with boundaries `floor(0.6*N)` and `floor(0.8*N)`. Both have ten dates. Their six training dates are 2024-06-27, 2024-07-01, 2024-07-04, 2024-07-05, 2024-10-13 and 2024-10-14. Validation dates are 2024-10-26 and 2024-10-27. Locked test dates are 2025-02-08 and 2025-03-08. Coverage by individual date is recorded in `coverage_by_operator_date.csv`.

These are calendar holdouts, not a guarantee of independent routes or unseen cells. Calendar dates, cells and nearby records can be correlated. No independence claim or formal risk guarantee follows from the split itself. A preceding descriptive source audit included aggregate B/C availability and power-margin statistics. Consequently, B/C must not be described as never inspected in any way. Their model-specific test outcomes remain unexamined in this preparation.

## Files and schema

Accessible files are in `ready/`: A train/validation/test, B train/validation and C train/validation. B and C test files are in `locked/`. Each partition is saved as both compressed CSV and NumPy NPZ; `file_catalog.json` records relative paths, SHA-256 hashes, sizes in rows, candidate counts and lock flags.

The CSV fields are:

```text
row_id,operator,split,date,time_s,timestamp_ns,measurement_id,cell_id,gnb_id,pci,
channel_number,frequency_khz,candidate_count,rsrp_0,...,rsrp_(B-1),
latitude,longitude,raw_rows
```

Here `B` denotes the candidate count. `row_id` is `operator:measurement_id:cell_id`. `time_s` is UTC Unix epoch time in seconds and `timestamp_ns` is its integer nanosecond representation. `raw_rows` counts the source rows before duplicate aggregation for that cell-snapshot group.

The NPZ is object-free and can be loaded with `allow_pickle=False`. It contains `power`, an `N x B` array in dBm, `candidate_indices`, numeric arrays `time_s`, `timestamp_ns`, `measurement_id`, `cell_id`, `gnb_id`, `latitude`, `longitude`, `raw_rows`, and Unicode arrays `row_id`, `operator`, `split`, `date`. The CSV additionally contains carrier, PCI and candidate-count columns.

Complete powers are evaluator data. A partial-query policy must only receive the power values it has paid to query. In particular, the policy cannot compute a current complete-vector mean, current best-beam label or full-mask eligibility feature from these arrays. Time, GPS and identity columns are diagnostics by default and are not silently available prediction features. Query counts measure simulated revealed values, not radio airtime, measurement energy or a demonstrated RAN speedup.

## Loading ready partitions

From the stage 2 project directory:

```python
from data.dataset_io import load_split

batch = load_split("B", "train")
power = batch["power"]                 # (11204, 8)
candidate_ids = batch["candidate_indices"]
dates = batch["date"]
```

The loader verifies the NPZ hash and expected shape. `load_split("B", "test")` and `load_split("C", "test")` fail before reading the test file. Even `allow_locked=True` fails until the research lead explicitly creates `locked/UNLOCK_MANIFEST.json` after the method and parameters are frozen. The manifest must name `operators`, identify `unlocked_by` and `unlocked_at`, and contain valid SHA-256 references in `frozen_protocol_sha256` and `frozen_hyperparameters_sha256`. No unlock manifest is provided by this preparation. This is a workflow guard, not cryptographic access control; directly reading a locked CSV would bypass it and must not be used during development.

## Reproduction and verification

Install the dependencies in `requirements.txt`, then run from the stage 2 project directory with the extracted source CSV:

```bash
python prepare_data.py \
  --source /absolute/path/to/scanner_data_5g.csv \
  --out data_reproduction
```

The script has no dependency on old project code. Its default source path points to the existing local selective download for convenience. An existing completed output directory is rejected so that recorded evidence is preserved. The preparation script hash, source hash, calendar manifest hashes and exact Python/package versions are in `preparation_metadata.json`.

`loader_verification.json` records checks of all ready partition hashes, shapes, finite powers, unique row IDs and calendar assignments. It also records that B/C locked loads were rejected, including with `allow_locked=True` while the unlock manifest was absent. A direct comparison against stage 1 confirmed exact equality of A identifiers, all six powers, dates and split assignments. These checks did not read B/C test powers or produce model outcomes.
