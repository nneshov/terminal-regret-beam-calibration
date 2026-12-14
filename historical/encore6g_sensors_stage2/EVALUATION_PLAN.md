# Final evaluation plan

This plan fixes reporting and descriptive comparison routines before the new B/C model holdouts are opened. `evaluation_helpers.py` consumes already constructed replay outcomes and metadata. It does not read data files, train models, unlock data, choose a method, or tune a threshold. Its implementation and initial checks do not evaluate A test or B/C test.

The primary loss event is selected-beam power regret strictly greater than 3 dB, with a `1e-7` dB numerical tolerance to avoid false events at the decimal boundary. The primary empirical risk target is 0.05. A reported target match is an observed fraction, not a guarantee of future risk. The shared replay must first enforce that every selected beam was queried and that every distinct query was paid.

## Reports

Each policy receives an overall report, a date table in chronological order, a physical-cell table ordered by first chronological appearance, training-seen/unseen-cell strata, and the same strata within each date. Each group reports its number of vectors, dates, physical cells and measurement IDs, together with mean paid queries, paid-query fraction, measurement-saving fraction, violation count/rate, mean/p95/p99/maximum regret, and the fraction attaining the measured maximum power. Quantiles use NumPy's linear interpolation convention.

Overall results are weighted by observed eligible vectors. The report also includes equal-day averages of query count, violation rate and mean regret, the worst observed day violation rate, and whether every observed day individually met the empirical target. Equal-day averages are separate descriptive summaries; they do not replace the primary row-weighted results or silently change selection criteria.

An unseen cell means absent from the supplied training complete-vector cell-ID set. It does not prove a new route, unseen geographical location or independence from training surroundings. GPS, cell IDs and timestamps remain evaluation metadata. They are not passed to the predictor. Operators are evaluated separately, and mixed-operator metadata is rejected so that local cell IDs and carrier-dependent results are not pooled accidentally.

Pairwise differences are candidate minus reference on the same rows. Lower differences are favourable for all six compared metrics: mean queries, violation rate, mean regret, p95 regret, p99 regret and maximum regret. Risk is stored as a fraction; multiply a difference by 100 to express percentage points. No threshold or family is selected by these helpers.

## Why cell clusters are used

Only train and validation identifier columns were inspected to choose the grouping. The prepared schema has no route/trip identifier. A measurement ID is a scanner snapshot, not a route, and can include several cells. Cells may also appear on several dates.

| Operator/split | Vectors | Dates | Cells | Measurement IDs | IDs containing multiple cells | Cells on multiple dates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A train | 24,804 | 10 | 105 | 22,747 | 2,028 | 41 |
| A validation | 5,118 | 3 | 51 | 4,386 | 657 | 9 |
| B train | 11,204 | 6 | 157 | 7,104 | 3,290 | 29 |
| B validation | 3,455 | 2 | 105 | 2,412 | 846 | 8 |
| C train | 4,335 | 6 | 58 | 4,084 | 251 | 9 |
| C validation | 1,996 | 2 | 59 | 1,764 | 204 | 4 |

These counts come from `data/ready/*_train.csv.gz` and `*_validation.csv.gz`, reading only `operator`, `date`, `time_s`, `cell_id` and `measurement_id`. Source and prepared-file hashes are recorded in the existing data metadata/catalogue. No power outcome was needed for this choice.

Treating measurement IDs as independent clusters would retain only within-snapshot dependence and omit temporal dependence across nearby snapshots. Treating each row as independent would omit even the within-snapshot dependence. The primary descriptive bootstrap instead retains all observations of each released physical cell across the supplied dates. This preserves a cell's observed time sequence and repeated-date appearances.

It does not make cells independent. Different cells can share the same measurement ID, route segment, propagation environment and time period. Consequently, the bootstrap below is a conditional sensitivity analysis, not an established confidence guarantee. Two B/C holdout dates are too few to make a credible future-day uncertainty claim from a day bootstrap. Individual date results are shown directly, with their denominators. No row-IID Wilson/binomial intervals or day-bootstrap confidence intervals are supplied by default.

## Paired cell-cluster bootstrap

For C observed cell labels, each replicate draws C labels uniformly with replacement and retains every row of each sampled label, including repeated copies of a sampled cell. Exactly the same cell multiplicities are applied to the candidate and reference. The replicate statistic is recomputed using the repeated observation counts, including the denominator; a long-record cell is not silently given equal weight to a short-record cell in the primary mean estimand.

The fixed default is 2,000 replicates, seed 20261127, and nominal 95% percentile intervals. The implementation computes weighted mean quantities from cluster sums. For p95/p99, it computes the exact linear quantile of the logically repeated observations without materialising all repeated rows. Maximum regret is also recomputed. The output records cluster counts, observed dates, cluster-size range and median, and the range and median of sampled row counts and distinct sampled cells. With only one observed cell, it returns point values and no interval.

The same draws are used for both policies. Their paired difference interval comes from the replicate differences; it is not obtained by subtracting independently calculated interval endpoints. Reference and candidate intervals are also returned for descriptive use. There are no p-values, automatic significance declarations or multiplicity-adjusted superiority claims. A zero-width failure interval after zero observed failures is not a zero-risk guarantee or an upper risk bound. Resampled maxima cannot describe unobserved tail events.

The observed dates are conditioned upon. Cell resampling can change their mixture because cells have different date coverage, but no new date or route is generated. These intervals must not be labelled as uncertainty over a population of future driving days. The number of genuinely independent driving conditions remains a material limitation, even when the table contains many thousands of rows.

## API and pairing guards

From the stage 2 directory:

```python
from evaluation_helpers import summarize_policy, compare_policies

# These outcomes must already have been produced by the frozen replay.
# metadata supplies aligned date/cell_id and, preferably, row_id,
# measurement_id, time_s and operator arrays. No power values are accessed.
summary = summarize_policy(
    candidate_result, metadata,
    training_cell_ids=training_metadata,
    delta=3.0, alpha=0.05,
)
comparison = compare_policies(
    reference_result, candidate_result, metadata,
    training_cell_ids=training_metadata,
    reference_name="prespecified reference",
    candidate_name="prespecified candidate",
    delta=3.0, alpha=0.05,
    n_bootstrap=2000, seed=20261127,
)
```

Outcomes follow the shared benchmark keys `cost`, `regret_db` and `n_beams`. If `chosen` and `queried_mask` are supplied, the helper checks that the selected beam was revealed and that the mask population count agrees with paid cost. Dates and cell IDs are mandatory metadata; `cell` is accepted as an alias of `cell_id`. If both are supplied, they must agree. Unique row IDs are checked when supplied. Identifiers carried in each result's `metadata` are compared with the evaluation metadata; misalignment raises an error rather than silently reordering one policy. If results carry no row identifiers, equal length cannot prove correct pairing, and the caller must preserve identical row order.

`training_cell_ids` accepts either a one-dimensional training-cell list or a training metadata dictionary with `cell_id`/`cell`. Provided training/evaluation operator labels must agree. Empty seen/unseen strata are retained explicitly with count zero and null numerical metrics. Subgroup intervals are not added automatically. Per-date and per-cell paired tables retain the same chronological order as the policy summaries.

`chronological_order(metadata)` is available when saving row-level evaluation outcomes. It orders by date, time, measurement ID, cell ID and row ID, with stable source-row order as the final tie break. `paired_cell_bootstrap(...)` exposes the bootstrap alone if a separate report structure is required.

## Reporting limits

The benchmark remains conditional on complete observed global candidate vectors and their recorded cells, carriers, dates and routes. It does not establish performance on missing-beam snapshots, an independently verified complete configured codebook, measured RF airtime or energy, live throughput, or deployed Open RAN control. The carrier and coverage limitations remain alongside policy metrics. Matched comparisons share the same prepared rows, paid-observation rule, splits, tolerances and reference maximum; differing implementations or source-paper performance numbers are not substituted for these comparisons.

Final article claims must be assessed from the prespecified method comparisons and newly opened model holdouts. An interval excluding zero on this descriptive bootstrap alone is not sufficient evidence of a general deployment advantage.

## Implementation checks before holdout access

The helpers were checked using constructed synthetic outcomes and identifiers, without loading any dataset partition. Checks covered the strict 3 dB floating-point boundary, chronological tables, seen/unseen denominators, JSON output without NaN, deterministic seeded bootstrap results, zero paired intervals for identical policies, a known constant paired query difference, rejection of mismatched row IDs, empty strata, omission of intervals with one cell, six/eight-candidate support, and rejection of an unpaid selected beam. In 200 independently generated small examples, the weighted p95/p99/maximum calculations matched literal integer repetition of rows and NumPy linear quantiles. No A test or B/C test outcomes were examined in implementing or checking these helpers.
