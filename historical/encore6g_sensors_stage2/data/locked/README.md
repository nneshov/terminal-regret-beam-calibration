# Locked model holdouts

`B_test` contains 2,679 complete eight-candidate vectors and `C_test` contains 1,464. Both contain the calendar dates 2025-02-08 and 2025-03-08.

The files are prepared for a later evaluation, but no stage 2 model-specific test scores have been computed during preparation. Do not use them for fitting, hyperparameter selection, threshold selection, debugging policy performance, plotting risk curves or choosing the contribution. Row counts and candidate-completeness coverage are in the data metadata.

The research lead must freeze the method and hyperparameters before explicitly unlocking the intended operator(s). The supplied loader requires `allow_locked=True` and a root-written `UNLOCK_MANIFEST.json` with the operator list, who unlocked it, when, and SHA-256 references to the frozen protocol and hyperparameters. No such file exists at preparation completion.

A prior descriptive source audit included aggregate availability and power-margin information. The appropriate description is a locked model holdout, not a dataset that has never been inspected. The dates are shared by B and C, so they are not independent geographical replications by construction.
