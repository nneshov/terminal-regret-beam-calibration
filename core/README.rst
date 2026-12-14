Terminal-Regret Calibration for Sequential Beam Measurements
===========================================================

The source is maintained in a private GitHub repository while the manuscript
is under review. Public release is planned upon paper acceptance. No paper
DOI or acceptance date is claimed. Software reuse terms for the project code
remain to be selected by the authors.

Setup
-----

Use Python 3.12 and the recorded package versions::

    python -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python reproduce.py verify
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python checks.py

Only load the included trusted joblib models after verifying the manifest.
The original numerical environment was Python 3.12.14. Package versions are
pinned in requirements.txt. Different sklearn versions can break serialized
estimators. Set both thread limits to 1 for the commands below.

Reproduce the stored evaluations
-------------------------------

Vienna prepared measurements are included with their CC BY 4.0 attribution.
Download the small, pinned DeepSense arrays from their original repository::

    .venv/bin/python reproduce.py fetch
    .venv/bin/python reproduce.py replay --dataset vienna --all --output output/vienna
    .venv/bin/python reproduce.py replay --dataset deepsense --all --output output/deepsense

Each output must be a new directory. Without --all, only the nominal 3 dB,
5 percent configurations are replayed. --units B C or --units 8 restricts
the chosen dataset. Every replayed policy is compared against the original
row-level paid costs, chosen measured beams and regrets, with exact discrete
equality and 1e-9 dB absolute tolerance for regret. A mismatch stops execution.
CHECK.json and metrics.csv record the result. Saved reference outcomes are
never overwritten. ``python displays.py`` regenerates the historical table
and figure assets from the saved metrics, not from a new model selection.
The manuscript's editable method diagrams are in the separate LaTeX package.

Training and calibration
------------------------

The core modules include Gaussian and relative GMM fitting, masked boosting,
acquisition paths, terminal-critical and path-residual scores, corrected
ranks, fixed-budget and static controls, and one-shot batch adaptations.
For a new train/calibration-only fit of a fixed reference configuration::

    .venv/bin/python reproduce.py fit --dataset vienna --unit B --model mixture --output output/fit_B
    .venv/bin/python reproduce.py fit --dataset deepsense --unit 8 --model gaussian --output output/fit_8

The fit command uses UCB, beta 1, relative Gaussian shrinkage 0.1 or GMM with
four components and regularization 0.25, and seed 20261127. DeepSense uses
sequence-maximum calibration scores and the original 16-query cap followed
by a charged 64-beam fallback. --calibration path_residual selects the
simultaneous path score. The command does not read test rows. It illustrates
the fixed-reference training recipe and does not rerun the historical
Vienna hyperparameter search. The complete originally frozen selected
models and policy settings are included for exact evaluation reproduction.

Protocol and interpretation
---------------------------

An unobserved power is NaN at prediction time. All measurements, including
initialization, are charged. The returned beam must have been measured.
The batch comparator is a matched-access adaptation, not an original
implementation of an external published method. Vienna models are fitted
separately per operator; this is not cross-operator transfer. DeepSense uses
whole-sequence partitions. Row calibration is retained only as a sensitivity
comparison and does not establish sequence-level reliability.

These tests were already inspected in the original study. A replay is not
a new independent evaluation. Do not tune new parameters on their outcomes.
The selected Vienna GMM misses the nominal target on B and C. The primary
DeepSense GMM fails on 3 of 21 sequences. The prespecified Gaussian variant
has zero failures in those 21 sequences; this does not establish a 5 percent
population-risk bound. Scalar query counts are not measured radio airtime,
energy, throughput or an Open RAN deployment result. Primary and secondary
status, comparison scope and limitations are defined in the manuscript.

Source history
--------------

provenance.json maps copied files to the original supplied snapshot using
SHA-256. Numerical modules have only comments and docstrings removed and
formatting changed. Their executable abstract syntax trees are unchanged.
The new downloader and CLI are separate from historical workflow scripts.
The historical archive and its evidence seals were not modified or resealed.
Readable names are retained where needed for model serialization and APIs.
This release contains no Python comments, docstrings or try/except blocks.

Data sources, attribution and reuse terms are listed in DATA_SOURCES.txt.
The software dependencies keep their own licenses; they are installed from
their distributions rather than bundled here. Internal research notes and
unrelated exploratory experiments are not part of this code release.

Validation included in this draft
---------------------------------

validation/SUMMARY.json and the per-dataset reports record a successful replay
of all 1512 policies and 4536 outcome arrays. The verification environment is
recorded in validation/environment.json. It used Python 3.10 and sklearn
1.7.2, with a version warning for the original sklearn 1.8.0 boosting models.
Their paid costs, chosen beams and regrets nevertheless matched the saved
outcomes. The original Python 3.12 package pins remain the recommended setup.
The newly refitted examples were checked without accessing test rows.
