# External 64-beam data preparation

This directory contains fixed whole-sequence partitions of the author-provided
DeepSense scenarios 1 and 8. Scenario 1 is development data in its entirety.
Scenario 8 has separate training, calibration and initially locked test
sequences. The partitions were fixed from sequence metadata before interpreting
any received-power values. The frozen protocol is `../PROTOCOL.json`.

## Source and measurement meaning

The source is the public author-maintained
[Position-Beam-Prediction repository](https://github.com/jmoraispk/Position-Beam-Prediction),
commit `a95188eb527b94cc93d83e0b56d0f8cc27ae4dbf`. Exact file URLs, sizes,
header shapes and Git blob IDs are in `SOURCE_FILES.json`. SHA-256 hashes of the
downloaded bytes are in `FILE_VERIFICATION.json`. The source code and README
snapshot are retained in `../sources/`; `../EXTERNAL_SOURCE_AUDIT.md` records
the independent documentation review and paper references.

The public arrays supply one vector of 64 measured receive-combining powers per
row. The author loader preserves the original CSV row order and exports its
`seq_index` column. The [official scenario 8 description](https://www.deepsense6g.net/scenarios/Scenarios%201-9/scenario-8)
identifies a sequence as one vehicle run. The array receiver has 16 elements
and an oversampled 64-beam codebook at 60 GHz. These are receive-beam
measurements, not live 5G SSB scheduling actions.

Powers are supplied in linear units. Their absolute conversion to watts or
dBm is not documented by this packaged source. The loader returns
`powers = 10 * log10(power_linear)` and evaluates differences in dB. In
particular, regret is `10 * log10(P_best / P_selected)`. No row-dependent
noise-floor subtraction, normalisation using unqueried values, clipping or
eligibility filter is applied. The original paper's aggregate noise-adjusted
power-ratio metric is different; results under these protocols must not be
presented as a direct numerical reproduction of its reported scores.

The packaged arrays do not contain the original UTC timestamps. Their sequence
IDs are contiguous and nondecreasing, but this establishes preserved source
order only. We do not claim an independently verified calendar chronology,
independent vehicle identities, independent environments or exchangeability
of sequences.

## Frozen partitions

The split rules use the number of complete sequences, never outcomes or row
counts. Scenario 1 uses boundaries `floor(0.6 * N)` and `floor(0.8 * N)`.
Scenario 8 uses `floor(0.5 * N)` and `floor(0.75 * N)`. No sequence is divided.

| Scenario | Partition | Sequence IDs | Sequences | Rows | Role |
| --- | --- | --- | ---: | ---: | --- |
| 1 | train | 1-17 | 17 | 1540 | Development |
| 1 | calibration | 18-23 | 6 | 512 | Development |
| 1 | test | 24-29 | 6 | 370 | Development |
| 8 | train | 1-41 | 41 | 2148 | Training |
| 8 | calibration | 42-62 | 21 | 988 | Calibration |
| 8 | test | 63-83 | 21 | 907 | Initially locked confirmation |

Scenario 1 has 2422 rows in 29 sequences, with sequence lengths from 40 to 125
and median 83. Scenario 8 has 4043 rows in 83 sequences, with lengths from 11
to 61 and median 48. These counts use metadata only. The explicit sequence and
row membership, protocol hash and freeze state are retained in
`manifests/scenario1_split.json` and `manifests/scenario8_split.json`.

At the initial preparation checkpoint, all scenario 1 partitions and scenario
8 training/calibration partitions passed positivity and finiteness checks.
No values were clipped and no rows were dropped. Scenario 8 test powers were
not inspected. `PRE_TEST_DATA_VERIFICATION.json` is the dated evidence for that
checkpoint, not a claim that no later authorised test evaluation can occur.

## Reproduction

Run commands from the stage3 project root. The data scripts require NumPy;
the verified version is pinned in `data/requirements.txt`. They use Python's
standard library for downloading and hashing. No account or browser session
is required for these public author files.

For a delivered project with the frozen manifests already present:

```bash
python fetch_sources.py
python verify_data_access.py --out data/reproduction_verification.json
```

The downloader verifies cached and new files against their exact sizes and
Git blob hashes. It downloads the full arrays as opaque bytes. It does not
interpret powers. The two power files together are 3,310,336 bytes; sequence
metadata adds 51,976 bytes.

To reconstruct the metadata partition in a separate clean copy, retain the
fixed protocol and `SOURCE_FILES.json`, then run:

```bash
python fetch_sources.py --metadata-only
python prepare_metadata.py
python fetch_sources.py
python verify_data_access.py
```

`prepare_metadata.py` refuses to overwrite an existing split manifest. The
metadata-only downloader does not require split manifests and never requests
power files. A fresh reconstruction records a new freeze timestamp, while the
sequence and row assignments follow the same deterministic rule.

## Loader API

```python
from data_access import load_split

train = load_split(8, "train")
calibration = load_split(8, "calibration")
P = train["powers"]             # float64, N x 64, raw 10log10 units
groups = train["sequence_id"]   # int64, one vehicle-run ID per row
```

`validation` is accepted as an alias of `calibration`. The returned dictionary
also contains `power_linear`, `sequence_order`, `group_id`, `sample_index`,
`row_id`, `scenario_id`, `split`, `development_only`, `locked_test`, `n_beams`,
`power_units`, `ordering` and source/manifest/protocol hashes. `sample_index`
is the original zero-based source row. No date or timestamp is fabricated.

The loader hashes the source file as opaque bytes, maps the NPY header, and
copies only the requested rows. It checks positivity/finiteness only in that
requested partition. A nonpositive or nonfinite value raises
`InvalidPowerValues` with exact entry, row and sequence counts, and no
partition is silently repaired. Access to one partition does not perform
eligibility checks on the other partitions.

`load_split(8, "test")` refuses access. After models, code and thresholds have
been sealed, root may create `data/TEST_UNLOCK.json` and call the loader with
`allow_locked=True`. The unlock must name scenario 8, match the frozen
protocol and split-manifest SHA-256 hashes, identify the model/policy-seal
hash, and record who unlocked it and when. `verify_data_access.py` verifies
the ordinary refusal before any array read. It never requests scenario 8
test data.

## Licence and redistribution

The author README invites research use of the included `Gathered_data_DEV`
files and identifies the code package as CC BY-NC-SA 4.0. It asks for citation
of the position-aided beam-prediction paper and the DeepSense dataset paper.
We have not established a separate unrestricted licence for redistribution
of every standalone data array. Preserve the author wording and citations.
Distributable research bundles should contain the pinned downloader,
manifests, hashes and documentation, with raw power arrays excluded by
default. Public availability is not described as an unrestricted data
licence.

The booleans concerning power inspection in `SOURCE_FILES.json` and the
split manifests describe the metadata-freeze checkpoint. Those files remain
unchanged after allowed training/calibration data are loaded. Subsequent
verification and root evaluation records describe later access explicitly.
