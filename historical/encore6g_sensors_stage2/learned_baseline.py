"""Masked histogram boosting comparator using only paid power contrasts.

The learner is a fixed baseline, not a claimed novel acquisition method. Each
hidden-beam regressor predicts power relative to the first paid anchor. Its
residual scale is an empirical nuisance scale, not a calibrated uncertainty
bound. No function in this module reads a dataset path or a held-out test file.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import re
import time

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


SEED = 20261127
MASKS_PER_VECTOR = 8
SCALE_FLOOR_DB = 0.1
FIXED_PARAMETERS = dict(
    loss="squared_error",
    learning_rate=0.05,
    max_iter=150,
    max_leaf_nodes=15,
    max_depth=None,
    min_samples_leaf=50,
    l2_regularization=0.0,
    max_bins=255,
    categorical_features=None,
    early_stopping=False,
)


def _training_inputs(training_data, dates):
    """Validate explicitly supplied training data; never perform a test split."""
    if isinstance(training_data, Mapping):
        available = [k for k in ("powers", "power") if k in training_data]
        if len(available) != 1:
            raise ValueError("Supply exactly one of 'powers' or 'power'.")
        raw_power = training_data[available[0]]
        if dates is None:
            dates = training_data.get("date")
        if "split" in training_data:
            labels = np.asarray(training_data["split"])
            if labels.ndim != 1 or not np.all(labels == "train"):
                raise ValueError("Training input contains a non-training split.")
    else:
        raw_power = training_data
    power = np.asarray(raw_power, dtype=np.float64)
    if power.ndim != 2 or power.shape[1] not in (6, 8) or len(power) < 2:
        raise ValueError("Expected at least two complete training vectors with 6 or 8 beams.")
    if not np.isfinite(power).all():
        raise ValueError("Training powers must all be finite; missing beams are not imputed.")
    date = np.asarray(dates)
    if date.ndim != 1 or len(date) != len(power):
        raise ValueError("Supply one training calendar date for every vector.")
    date = date.astype(str)
    if not all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", d) for d in np.unique(date)):
        raise ValueError("Training dates must have YYYY-MM-DD format.")
    if isinstance(training_data, Mapping) and "split" in training_data:
        if len(np.asarray(training_data["split"])) != len(power):
            raise ValueError("Split labels and powers have different lengths.")
    return power, date


def _masked_design(power, anchor, seed):
    """Eight uniformly drawn proper anchor-containing masks per source row.

    Sampling is with replacement. Every target is trained only on expanded
    examples where its own coordinate is unobserved. NaNs encode missing paid
    contrasts; their pattern is legitimate acquisition information.
    """
    n, b = power.shape
    masks = np.array([m for m in range(1, 1 << b)
                      if m & (1 << anchor) and m != (1 << b) - 1], dtype=np.uint16)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(masks, size=(n, MASKS_PER_VECTOR), replace=True).reshape(-1)
    source_rows = np.repeat(np.arange(n), MASKS_PER_VECTOR)
    selected = (sampled[:, None] & (1 << np.arange(b))) != 0
    contrast = power - power[:, anchor, None]
    features = contrast[source_rows].copy()
    features[~selected] = np.nan
    features[:, anchor] = 0.0
    return features, sampled, source_rows


def _fit_regressors(power, anchor, mask_seed, model_seed, n_threads):
    features, masks, source_rows = _masked_design(power, anchor, mask_seed)
    b = power.shape[1]
    regressors = [None] * b
    counts = [0] * b
    elapsed = [0.0] * b
    with threadpool_limits(limits=n_threads):
        for beam in range(b):
            if beam == anchor:
                continue
            hidden = (masks & (1 << beam)) == 0
            counts[beam] = int(hidden.sum())
            if counts[beam] == 0:
                raise ValueError("A target has no hidden training examples under the frozen mask draws.")
            x = features[hidden]
            if not np.isnan(x[:, beam]).all():
                raise AssertionError("A training target leaked into its own input feature.")
            row = source_rows[hidden]
            target = power[row, beam] - power[row, anchor]
            model = HistGradientBoostingRegressor(**FIXED_PARAMETERS, random_state=int(model_seed + beam))
            started = time.perf_counter()
            model.fit(x, target)
            elapsed[beam] = time.perf_counter() - started
            regressors[beam] = model
    return regressors, counts, elapsed


@dataclass
class MaskedBoostingModel:
    """Independent hidden-beam predictors with empirical diagonal error scale.

    The conditional mean is relative to the paid anchor. Its absolute level is
    irrelevant to gain comparisons. The returned working covariance does not
    assert Gaussian residuals, conditional calibration or independent errors.
    """
    regressors: list
    residual_sd: np.ndarray
    rank: np.ndarray
    anchor: int
    fit_info: dict = field(default_factory=dict)
    n_threads: int = 2
    relative: bool = field(default=True, init=False)
    _covariance_cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.rank = np.asarray(self.rank, dtype=int).copy()
        self.residual_sd = np.asarray(self.residual_sd, dtype=float).copy()
        self.n_beams = len(self.regressors)
        b = self.n_beams
        self.anchor = int(self.anchor)
        if b not in (6, 8) or sorted(self.rank.tolist()) != list(range(b)):
            raise ValueError("Expected six/eight regressors and a valid beam rank.")
        if not 0 <= self.anchor < b or self.regressors[self.anchor] is not None:
            raise ValueError("The anchor has zero relative power and no regressor.")
        if self.residual_sd.shape != (b,) or not np.isfinite(self.residual_sd).all():
            raise ValueError("Expected one finite residual scale per beam.")
        other = np.arange(b) != self.anchor
        if self.residual_sd[self.anchor] != 0 or np.any(self.residual_sd[other] < SCALE_FLOOR_DB):
            raise ValueError("Invalid residual scales.")
        if any(self.regressors[j] is None for j in np.flatnonzero(other)):
            raise ValueError("A hidden-beam regressor is missing.")
        if self.n_threads not in (1, 2):
            raise ValueError("This comparator uses one or two CPU threads.")

    def conditional(self, mask, observed):
        """Return anchor-relative mean and shared (B,B) diagonal covariance.

        Inputs may be (B,) or (N,B). The mask must include the first paid
        anchor. Paid entries must be finite and every unpaid entry must be NaN.
        """
        if not isinstance(mask, (int, np.integer)):
            raise ValueError("Mask must be an integer bit mask.")
        mask = int(mask)
        b = self.n_beams
        if mask <= 0 or mask >= 1 << b or not mask & (1 << self.anchor):
            raise ValueError("Mask must contain the paid anchor and only declared beams.")
        x = np.asarray(observed, dtype=float)
        one = x.ndim == 1
        rows = x[None, :] if one else x
        if rows.ndim != 2 or rows.shape[1] != b:
            raise ValueError("Observed powers must have shape (B,) or (N,B).")
        selected = np.array([j for j in range(b) if mask & (1 << j)], dtype=int)
        hidden = np.array([j for j in range(b) if not mask & (1 << j)], dtype=int)
        if not np.isfinite(rows[:, selected]).all():
            raise ValueError("A paid observation is missing or nonfinite.")
        if len(hidden) and not np.isnan(rows[:, hidden]).all():
            raise ValueError("Unqueried powers must be hidden with NaN.")
        # Subtract only the paid anchor. Never center using a full current vector.
        features = rows - rows[:, self.anchor, None]
        mean = features.copy()
        with threadpool_limits(limits=self.n_threads):
            for beam in hidden:
                if len(rows):
                    mean[:, beam] = self.regressors[int(beam)].predict(features)
        mean[:, selected] = features[:, selected]
        if mask not in self._covariance_cache:
            variance = self.residual_sd ** 2
            variance[selected] = 0.0
            self._covariance_cache[mask] = np.diag(variance)
        covariance = self._covariance_cache[mask].copy()
        return (mean[0] if one else mean), covariance

    def posterior_batch(self, mask, observed):
        return self.conditional(mask, observed)


def fit_masked_booster(training_data, dates=None, *, anchor=None, seed=SEED, n_threads=2):
    """Fit the fixed comparator on explicitly supplied training data only.

    A dictionary may use either `powers` or `power`, plus `date`. If split
    labels are present, every label must be `train`. Calendar and identity
    arrays are never prediction features. The last training date estimates
    residual SD using temporary models fitted to earlier training dates; all
    final regressors are subsequently refitted using every training date.

    Anchor/rank come from all supplied training rows unless an anchor is
    explicitly fixed by the caller. Thus the internal date split estimates
    a nuisance scale; it is not a fully independent calibration sample.
    """
    started = time.perf_counter()
    if n_threads not in (1, 2):
        raise ValueError("Use one or two CPU threads.")
    power, date = _training_inputs(training_data, dates)
    seed = int(seed)
    n, b = power.shape
    rank = np.argsort(-power.mean(axis=0), kind="stable")
    anchor = int(rank[0]) if anchor is None else int(anchor)
    if not 0 <= anchor < b:
        raise ValueError("Invalid anchor index.")
    dates_unique = np.unique(date)
    last_date = str(dates_unique[-1])
    residual_rows = date == last_date
    earlier_rows = ~residual_rows
    contrasts = power - power[:, anchor, None]
    # This fallback is fixed before inspection of any validation/test outcome.
    sd = np.maximum(np.std(contrasts, axis=0, ddof=1), SCALE_FLOOR_DB)
    sd[anchor] = 0.0
    scale_sources = ["global_training_contrast_sd"] * b
    scale_sources[anchor] = "exact_zero_anchor"
    residual_counts = [0] * b
    residual_bias = [None] * b
    inner_fit_counts, inner_fit_times = None, None
    if earlier_rows.sum() >= 2 and residual_rows.sum() >= 1:
        temporary, inner_fit_counts, inner_fit_times = _fit_regressors(
            power[earlier_rows], anchor, seed + 1, seed, n_threads)
        features, masks, source_rows = _masked_design(power[residual_rows], anchor, seed + 2)
        held_power = power[residual_rows]
        with threadpool_limits(limits=n_threads):
            for beam in range(b):
                if beam == anchor:
                    continue
                hidden = (masks & (1 << beam)) == 0
                residual_counts[beam] = int(hidden.sum())
                if residual_counts[beam] < 2:
                    continue
                row = source_rows[hidden]
                prediction = temporary[beam].predict(features[hidden])
                residual = held_power[row, beam] - held_power[row, anchor] - prediction
                sd[beam] = max(float(np.std(residual, ddof=1)), SCALE_FLOOR_DB)
                residual_bias[beam] = float(np.mean(residual))
                scale_sources[beam] = "last_training_date_centered_residual_sd"
        del temporary
    regressors, final_counts, final_times = _fit_regressors(power, anchor, seed, seed, n_threads)
    info = dict(
        kind="masked_histogram_gradient_boosting",
        training_rows=n, n_beams=b, training_dates=dates_unique.tolist(),
        training_power_sha256=hashlib.sha256(np.ascontiguousarray(power).tobytes()).hexdigest(),
        training_dates_sha256=hashlib.sha256("\n".join(date.tolist()).encode()).hexdigest(),
        split_guard="All supplied split labels, if present, must be train",
        anchor=anchor, rank=rank.tolist(),
        anchor_rule="training mean-power rank[0] unless caller supplied an anchor",
        representation="Only paid contrasts P_b - P_anchor; unknown coordinates are NaN",
        mask_samples_per_vector=MASKS_PER_VECTOR,
        mask_distribution="Uniform with replacement over nonempty anchor-containing proper subsets",
        model_parameters=FIXED_PARAMETERS.copy(),
        seed=seed, mask_seed_final=seed, mask_seed_internal_fit=seed + 1,
        mask_seed_internal_residual=seed + 2, regressor_seed="seed + target beam index",
        final_masked_training_counts=final_counts, final_fit_seconds_per_beam=final_times,
        residual_date=last_date, residual_source_rows=int(residual_rows.sum()),
        internal_fit_source_rows=int(earlier_rows.sum()),
        internal_masked_training_counts=inner_fit_counts,
        internal_fit_seconds_per_beam=inner_fit_times,
        residual_masked_counts=residual_counts,
        centered_residual_sd_db=sd.tolist(), residual_bias_db=residual_bias,
        scale_sources=scale_sources, scale_floor_db=SCALE_FLOOR_DB,
        scale_interpretation="Fixed empirical nuisance scales; not calibrated predictive bounds",
        internal_anchor_exposure="The fixed anchor/rank may use all training dates; only the temporary regression fit excludes the last date",
        n_threads=n_threads, numpy_version=np.__version__, sklearn_version=sklearn.__version__,
        total_fit_seconds=time.perf_counter() - started,
    )
    return MaskedBoostingModel(regressors, sd, rank, anchor, fit_info=info, n_threads=n_threads)


# Short alias for callers that already name the baseline by family.
fit_booster = fit_masked_booster
