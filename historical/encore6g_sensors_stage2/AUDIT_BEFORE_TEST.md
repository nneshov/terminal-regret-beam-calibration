# Implementation audit before first locked evaluation

Date: 27 November 2026.

**Core audit outcome:** no blocking hidden-power leak, stopping/path coupling, relative-variance error, or paid-cost discrepancy was found in the reviewed Gaussian, mixture and masked-boosting pipelines. The current-model validation replay checks passed. The exact mixture-EI addition passed independent numerical checks. These findings support proceeding with the frozen empirical evaluation once the final source/model/policy seal is complete.

The batch candidate-set comparator has also been reviewed; its clearance and the final revised validation replay appear in the appendix below. No B/C test array was opened by this audit.

## Scope and evidence

The review covered benchmark/primitives.py, calibration.py, mixture_model.py, learned_baseline.py, run_development.py and freeze_evaluation.py. It also inspected the evaluation runner, loader, source-sealing procedure, validation-replay checker and descriptive evaluation helpers.

The independent numerical checks used constructed six/eight-beam vectors and fixed synthetic mixture parameters. They did not fit a predictive model or read any research-data partition. A subsequent consistency check used only the existing A/B/C validation partitions and already saved model artifacts. It did not alter model parameters, thresholds or selection criteria.

Supporting records:

- theory/CONDITIONAL_AUDIT.json: independent conditional-model and exact-EI checks.
- theory/audit_conditionals.py: those checks in executable form.
- theory/MATH_CHECKS.json and theory/check_math.py: critical-score identities, ties and assumption counterexamples.
- theory/VALIDATION_REPLAY_AUDIT.json: saved development choices replayed against current artifacts.
- frozen/VALIDATION_REPLAY_CHECK.json: root's frozen-policy validation replay.

At the reviewed core-policy revision, root's check reported 891 nontrivial frozen policies passing, for policy-manifest SHA256 fcf576cc62b90e4e60032c49b332b8ef519918395ce0ed8d64c4eeaf5c0d88db. It deliberately skips the full-scan references. Any later unsealed manifest revision must receive a new replay check.

The independent validation check reproduced seven stored quantities for each of 648 selected development rows, giving 4,536 matching metric comparisons. These included mean queries, violation rate/count, and mean/p95/maximum regret. It covered 216 saved choices per operator from the original, boosting and exact-mixture-acquisition development outputs. Input hashes were checked again after execution to detect concurrent artifact changes.

## Information available to decisions

The shared path generator exposes exactly the queried entries in an otherwise NaN matrix. It starts by charging the declared anchor, then acquires each requested beam once. Its full-vector maximum is calculated after path construction for evaluation only.

The Gaussian absolute predictor conditions on acquired absolute powers. The relative Gaussian predictor conditions on differences between acquired powers. Full-vector centering appears only in fitting its training prior.

The mixture is fitted in a fixed zero-sum Helmert subspace using training vectors. At inference, its component likelihoods use acquired contrasts. Neither the current full-vector mean nor a hidden coordinate enters its likelihood, conditional mean or acquisition rule.

Masked boosting also receives acquired contrasts to the paid anchor. Every target regressor is trained only on masked examples in which that target's own coordinate is hidden. Inference predicts only hidden coordinates and restores measured coordinates to their exact observed contrasts.

Date, cell and row identifiers are passed as evaluation metadata. They do not enter any reviewed predictor. The complete-vector eligibility restriction remains a population-selection condition, which the final paper must disclose; it does not license a claim about missing-beam snapshots.

## Gaussian and mixture conditioning

The Gaussian conditioning equations use the correct contrast observation matrix. Relative means can have an uncertain centered reference level even when a particular absolute power has been measured. Consequently the uncertainty of an omitted beam's advantage over the strongest measured beam is

\[
\operatorname{Var}(Z_b-Z_j\mid P_M)
=\Sigma_{bb}+\Sigma_{jj}-2\Sigma_{bj}.
\]

The implementation uses this expression. Using only the omitted diagonal variance would not be equivalent for a centered relative model. Absolute conditioning correctly subtracts the known measured power and uses the omitted coordinate's conditional variance.

The GMM posterior weights use component-specific observation likelihoods and their covariance determinants. Its total covariance includes both the average within-component covariance and the covariance of component means. The implementation does not omit the second term.

Independent checks verified:

- Component probabilities against SciPy multivariate Gaussian likelihoods.
- Conditional means/covariances against independent linear solves.
- Total mixture covariance against a separate second-moment expression.
- Advantage variance against component-wise moments of omitted-minus-measured-best differences.
- Agreement between a one-component mixture and a Gaussian with identical supplied parameters.
- Recovery of acquired contrasts and rejection of finite hidden inputs.
- Invariance of relative decisions to a shared additive power offset.

The largest observed covariance discrepancy was approximately 1.29e-12 in these synthetic checks. This is numerical evidence for the equations and indexing, not a claim that a Gaussian mixture accurately models the network data.

## EI distinction and resolved issue

The original generic EI and EI-delta functions apply the single-Gaussian formula to the supplied mean and standard deviation. For a GMM, this is a moment-matched approximation. It must retain that label.

After this issue was reported, root added explicit mixture_ei and mixture_ei_delta acquisitions that average Gaussian EI over the conditional mixture components. The implementation uses component-specific advantage means and variances, then posterior component weights. It does not replace the mixture by one Gaussian in this branch.

The exact branch was checked against 378 independent scalar Gaussian quadratures for six/eight beams and thresholds 0,3,6 dB. Maximum absolute error was approximately 1.42e-14. Its complete paths also retained common-offset invariance. Both approximate and exact variants remain distinguishable in the saved acquisition names and pre-unlock amendment.

## Stopping, calibration and paid cost

The main acquisition paths contain no q_stop input. UCB uses its fixed acquisition beta, and each EI-delta path uses its declared acquisition tolerance. Changing the stopping multiplier only chooses a different prefix of that existing path.

Every prefix returns the strongest acquired beam. Its actual recorded regret is therefore nonincreasing with prefix length. Full scanning pays B observations and returns zero regret relative to the declared recorded candidate universe. Static policies pay for every member of their subset, and fixed-budget adaptive policies pay their full selected budget.

The same positive hidden-scale floor is applied before calibration scoring and replay. The strict quantile guard correctly addresses the atom at a critical score because the stopping inequality includes equality. The implementation uses a 1e-7 dB tolerance in the failure label; the theory note distinguishes that numerical event from the exact delta event.

The mathematical checks included 38,400 exact failure-identity comparisons, with 19,392 boundary comparisons and no discarded near-tie cases; 1,728 pointwise comparisons of critical versus path-residual calibration; and 820 exhaustive exchangeable finite-score-multiset cases.

Critical calibration can produce a smaller multiplier and fewer observations than simultaneous path-residual calibration on the same path. Its recorded regret can consequently be larger. This is not a lower-risk or universal Pareto-dominance theorem.

## Selection and statistical scope

Model shrinkage/components, acquisition settings and thresholds are selected using validation. No reviewed development or freezing function loads B/C test data. All primary and sensitivity policies are recorded before evaluation, including negative comparators.

Because a family-selected variant uses the same validation outcomes to choose its model/acquisition and calibrate its threshold, it is an empirical selection procedure. It does not satisfy the independent fixed-policy premise of the simple conformal theorem. The code and final plan state this distinction. Fixed-reference calibration ablations separately compare the same predetermined path.

Only two B/C validation dates are available. Pooling their rows does not establish exchangeability with future days. The worst-validation-day threshold is a declared robustness heuristic, not a new-day guarantee. Cell-cluster bootstrap output is explicitly descriptive and conditional on the observed dates. It is not a substitute for an independent-day risk bound.

The model families have different numbers of structural configurations. Report those counts; sharing the stopping grid and data does not mean the parameter-search budgets are numerically identical. The expanded mixture acquisition set was added before locked evaluation and is documented as a development amendment.

B and C supply newly held-out model outcomes from the same released collection. They should not be described as independently collected external datasets merely because the carrier differs.

## Artifact consistency and resolved issue

The exact-mixture development run refits and writes the same model identifiers used by earlier development results. A fixed seed alone does not prove that a saved earlier threshold still refers to the current model.

This concern was resolved for the reviewed core revision by validation replay against the current artifacts. Root's check covers its frozen policy list, and the independent check also reproduced the earlier selected rows from all three development outputs. No mismatch was found.

The source-sealing procedure now includes every referenced model artifact, policy files, selection-source hashes and code. The evaluation runner checks that seal before loading test data. The seal is an internal research record, not external preregistration or cryptographic access control. Its usefulness depends on completing it before the first locked evaluation and retaining the original results.

The loader's manifest checks alone verify the presence and formatting of frozen references. The runner's complete source/model verification supplies the stronger reproducibility check. No model refit or source change should occur between sealing and evaluation.

## Remaining reporting boundaries

The implementation counts revealed scalar observations. It does not measure transmitted SSB savings, RF airtime, energy, throughput or deployed Open RAN latency. The eligible records do not independently establish a complete configured physical codebook. The selected candidates and same-vector maximum are the declared comparison universe.

A held-out violation rate above its target remains a transfer failure at that objective. Descriptive test curves cannot choose a replacement threshold. Sensitivity objectives cannot silently replace the primary delta=3 dB, alpha=0.05 objective.

This audit concerns correctness and experimental discipline. It does not establish scientific novelty, confirm the performance hypothesis or certify readiness for publication.

## Appendix: batch candidate-set comparator and final revision

The additional review covered batch_baseline.py, run_batch_development.py, and their revised freeze/evaluation integration. No blocking implementation defect was found.

The comparator pays for one or two fixed training-ranked initial observations, calls the predictive model once, and fixes its entire additional query set from those initial observations. Its query-mask function does not read the stored evaluation-power array. Only after the mask is fixed does replay reveal the selected entries, charge every one and return their measured maximum. There is no hidden sequential update or early exit within the batch.

For each omitted beam, write

\[
T_b=(\delta-\mu_b)/\sigma_b.
\]

The comparator includes it precisely when \(q>T_b\). If the initial observations already contain a delta-acceptable beam, subsequent measurements cannot worsen the returned maximum and the critical score is negative infinity.

Otherwise let \(A_\delta\) be the hidden beams whose recorded powers lie within the permitted delta loss of the complete-vector maximum. This set is nonempty. Success means at least one acceptable beam is included, equivalently

\[
q>\min_{b\in A_\delta}T_b.
\]

Thus the implemented batch critical score is the minimum threshold over acceptable hidden beams, and its failure identity is again \(q\le C_{\mathrm{batch}}\). The code's numerical acceptability label uses the same 1e-7 dB tolerance as the shared metrics.

The inverse threshold form is used for both set inclusion and the score, avoiding inconsistent strict ties from a divide/multiply round trip. Scales receive the same positive floor as the sequential procedure. An infinite multiplier includes all beams and costs B.

The batch implementation's existing synthetic verification reports 37,115 failure-identity comparisons across six/eight beams, one/two paid initial observations, absolute/relative predictors and shared/per-row covariance. The reviewed checks include exact threshold ties, numerical-tolerance boundaries, changes to unpaid powers with unchanged query sets, unique paid costs and exactly one posterior call per trace. This appendix reports review of that test implementation and its saved verification record; it does not claim an additional independent 37,115-case run.

The development runner loads existing model artifacts and checks their hashes against training metadata. It does not fit or rewrite them. It loads the literal validation split, has no test-split argument, and creates no unlock manifest. Configuration selection and threshold calibration share validation labels, so its selected batch variants have the same empirical-selection caveat as the selected sequential families.

The revised policy manifest stores batch model IDs, initial counts, calibration modes, objectives and thresholds. The evaluation branch caches predictions by model and initial count, then applies the already frozen threshold. It does not select a new set size from test outcomes. The paired report includes batch references under the corresponding calibration mode. The source-sealing procedure captures the new Python files and the added validation-selection source.

The pre-unlock revision preserves the earlier unsealed manifest rather than overwriting the historical record. The final manifest contains 1,134 policies, including 216 batch policies. Its updated validation replay passes all 1,107 non-full-scan policies against the current model artifacts. The replay-check policy hash matches the revised manifest.

**Final implementation audit outcome:** the Gaussian, mixture, masked-boosting, static, fixed-budget and batch pipelines are clear for the first frozen evaluation, provided the reviewed complete source/model/policy seal is written and verified. Further model fitting, configuration selection or parameter changes are not part of this frozen evaluation. Later development needs a separate experiment record and cannot relabel these opened outcomes as unseen confirmation data.
