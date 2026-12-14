# Stage3 implementation audit before external test access

Status: cleared for the declared frozen evaluation. No material correctness blocker remains in the reviewed implementation. This clearance concerns the implementation and its recorded protocol; it does not establish exchangeability, a successful external result or a publication claim.

The review covered `generalized_replay.py`, `general_mixture.py`, `external_comparators.py`, `run_external.py`, `data_access.py`, `seal_external.py`, the protocol, split manifests, model metadata and all frozen policy records. No real power arrays, saved fitted models or scenario 8 test outcomes were loaded for this audit. The reviewer inspected source code and metadata, used the completed synthetic checks, and independently checked the frozen policy universe and split disjointness from JSON manifests.

## Acquisition and observation accounting

The acquisition path is generated before choosing a stopping multiplier. During its adaptive portion, the sole revelation is the requested beam for each record; the model sees finite acquired powers and NaN at every hidden entry. Conditional prediction is grouped by measured mask. The relative Gaussian variance of hidden-beam advantage includes both marginal variances and their covariance with the strongest measured beam. The mixture updates component probabilities from paid contrasts and includes the between-component covariance term.

The default 64-beam path has costs 1 through 16 followed by 64. The final prefix acquires all remaining beams together, records a complete Python-integer mask and returns the measured maximum. Evaluation indexes the explicit `prefix_cost` vector, so it cannot charge 17 for the full fallback. No stopping prefix with cost 17 through 63 exists on this adaptive path. Every returned beam belongs to its paid mask, the recorded full order contains no duplicates, and the initial anchor is charged.

The static comparators intentionally allow every fixed prefix length from 1 to 64. The batch comparator pays its two training-ranked initial powers, makes one conditional prediction, fixes its entire additional queried set, then returns the best beam in that acquired set. Complete hidden powers are used only for offline terminal selection after the set has been fixed and for oracle regret labels. They do not affect batch inclusion or the prediction. Scalar counts do not equate the number of feedback rounds or physical execution time across these policies.

## Critical and integer-budget calibration

The sequential score takes the maximum inverse stopping threshold only over bad available prefixes. Monotone measured-maximum regret preserves the exact failure identity, including the jump to complete acquisition. Simultaneous path scores cover every omitted beam at each available nonfinal prefix. The scale floor and strict threshold guard are applied consistently.

`group_max_scores` takes one maximum over all rows with the same sequence ID. The preparation code applies this operation before the corrected conformal rank for every sequence-calibrated critical score, path-residual score and batch score. The grouping does not count rows as independent calibration units.

For the one-shot batch, an initially acceptable record has critical score negative infinity. Otherwise, the critical score is the minimum inverse inclusion threshold among acceptable hidden beams. Batch inclusion is strict, so failure occurs exactly when q is at most that minimum. This orientation and its equality convention are correct.

For fixed budgets, `sufficient_costs` finds the first acceptable available prefix. Group calibration takes the maximum required cost within a sequence. `rank_budget` returns the corrected order statistic itself: failure is selected budget < required budget, so equality succeeds and no strict increment should be added. A rank exceeding the calibration-unit count returns 64. `fixed_budget_result` requires an exact available prefix cost and rejects unavailable intermediate costs on a capped adaptive trace.

The implementation uses regret > delta + 1e-7 for failure labels. The mathematical statements use the exact event regret > delta, with the numerical tolerance stated separately.

## Independence of fitting and calibration

Preparation calls only the training and calibration split loaders. Each model is fitted exclusively to the scenario's training rows and saved before any calibration path is generated. Its family and settings are hardcoded consistently with the protocol: relative Gaussian shrinkage 0.1, or a four-component relative GMM with regularization 0.25, seed 20261127, one initialization and at most 200 iterations. Acquisition is UCB with beta 1 and an adaptive budget of 16.

The mean-power rank and each tolerance-specific greedy coverage rank are computed only from training vectors. Calibration chooses the declared threshold or prefix budget, not model families, covariance settings, query rules or static orders. The mean-rank initialization uses mean training log power, matching the protocol.

The two model families and the row-calibrated ablations remain separate predeclared methods. The implementation does not select a new winner using test scores. A guarantee for each fixed sequence-calibrated method is not a simultaneous guarantee over every reported method or over a method selected afterward.

## Frozen-policy and partition consistency

The frozen file contains 378 policies with 378 distinct IDs. Its SHA-256 is:

`b2b5abd3375fb1c83f35a43d0bb51789acb755a40c175dde95a94ea31bc2a96c`

Each scenario has 72 sequential policies, 36 batch policies, 36 fixed-budget policies, 36 static policies and 9 full-scan references. All declared calibration-unit counts agree with the split manifests. All fixed adaptive budgets belong to {1,...,16,64}. Every policy whose corrected sequence rank exceeds the sequence count uses complete acquisition. Every stored calibration metric satisfies its own declared calibration-unit target; this was a manifest-level consistency check, not a recomputation from real powers.

Scenario 1 has 17/6/6 training/calibration/test-labelled sequences and 1540/512/370 rows. Scenario 8 has 41/21/21 sequences and 2148/988/907 rows. For each scenario, the sequence-ID sets and row-index sets are pairwise disjoint. Scenario 1 remains development data. The scenario 8 test partition was not opened in this review.

For 21 calibration sequences, the 5% corrected rank is the largest sequence score and its marginal rank bound is 1/22 under the whole-sequence exchangeability assumption. At 1%, the rank exceeds 21 and the complete-acquisition fallback is required. Source-order partitioning does not itself establish that assumption.

## Access and sealing

The loader verifies pinned source and split manifests, maps the source array and copies only requested indices. It performs positivity and finiteness checks only on the requested split, then converts each entry individually with 10 log10. It neither subtracts a current-vector noise floor nor normalizes using hidden current powers. Conversion gives relative logarithmic power units; calibrated dBm is not assumed.

Scenario 8 test access requires an explicit unlock, a matching protocol hash and a matching split-manifest hash. An initial audit observation was that the loader checked the model/policy seal hash only for valid format. The final runner now also compares the unlock's `model_policy_seal_sha256` with the actual `frozen/SOURCE_SEAL.json` hash before verifying every sealed input. This closes the cross-file binding gap for the declared evaluation entry point.

The sealing script refuses an existing seal or unlock, checks saved-model hashes against preparation metadata, and includes all Python sources, both scenarios' model artifacts, policies, calibration outputs, protocol, source/split/verification manifests and this audit. Evaluation verifies the seal before loading any test split. It loads the frozen models and settings, performs no fitting, and stores every declared policy outcome. It checks the sequential critical identity and pointwise critical-versus-path cost and regret orderings. An existing complete aggregate result prevents silent re-evaluation overwrite.

## Verification evidence

`GENERALIZED_CHECKS.json` records the reviewer's synthetic agreement checks against stage2: four identical Gaussian model fits, eight identical paths, 13,440 policy-record replay comparisons and 3,840 score comparisons. The 64-beam checks include 6,360 failure-identity comparisons, 26 exact-boundary comparisons, 240 pointwise ordering comparisons, hidden-value noninterference, common-offset invariance, per-row covariance support and explicit paid fallback cases.

`MIXTURE_CHECKS.json` records identical synthetic stage2/stage3 mixture fits, 390 masked conditional comparisons, bounded-cache eviction checks and eight identical 64-beam paths. The stage2 source files remained unchanged.

The comparator author's completed `EXTERNAL_COMPARATOR_CHECKS.json` was reviewed together with its test code. It records 12,308 exact batch-identity checks, 306 hidden-input noninterference checks, bit-63 masks, exact-budget equality, grouped sequence-event inversion and rejection of invalid capped-path budgets. Those completed tests were not redundantly rerun during this final code audit.

The grouped theorem and its limits are documented separately in `GROUP_CALIBRATION.md` and `manuscript_group_theory.tex`. In particular, zero observed failures in 21 test sequences would not establish a 95% confidence upper risk bound below 5%; even an IID one-sided binomial calculation would give approximately 13.3%.

No heldout success, measurement saving or risk result is asserted by this audit. All primary and secondary outcomes, including failures, remain to be reported under the frozen protocol.
