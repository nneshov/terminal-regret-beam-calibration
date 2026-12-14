"""Paid six/eight-beam replay, Gaussian baselines and fixed-path stopping.

No function reads a dataset path. Supply a powers array, or a dictionary whose
powers key holds one and whose date/cell keys optionally identify evaluation
groups. No model sees those group identifiers. Main acquisition paths have no
q_stop input: the stopping grid is evaluated only after each path is fixed.

These are adaptations of established Gaussian beam search/acquisition ideas to
recorded dBm observations, not exact reproductions of a published PHY model.
"""
from dataclasses import dataclass, field
from itertools import combinations
from typing import Mapping

import numpy as np
from scipy.special import ndtr

SEED = 20261127
SHRINKAGE_GRID = (0.01, 0.1, 0.3)
DELTA_GRID = (1.0, 3.0, 6.0)
ALPHA_GRID = (0.01, 0.05, 0.1)
STOP_Q_GRID = tuple(np.linspace(0.0, 4.0, 81)) + (6.0, 10.0, np.inf)
VIOLATION_TOLERANCE = 1e-7
VARIANCE_TARGET_FLOOR = 1e-10


def _powers(data):
    raw = data["powers"] if isinstance(data, Mapping) else data
    power = np.asarray(raw, dtype=float)
    if power.ndim != 2 or power.shape[1] not in (6, 8) or len(power) == 0:
        raise ValueError("Expected nonempty complete powers with shape (N,6) or (N,8).")
    if not np.isfinite(power).all():
        raise ValueError("Complete replay vectors must be finite; no missing-beam imputation.")
    return power


def _metadata(data, n):
    output = {}
    if isinstance(data, Mapping):
        for key in ("date", "cell", "cell_id", "measurement_id", "row_id"):
            if key in data:
                value = np.asarray(data[key])
                if value.ndim != 1 or len(value) != n:
                    raise ValueError(f"Metadata {key} must contain one value per vector.")
                output[key] = value.copy()
    return output


def _mask_indices(mask, b):
    mask = int(mask)
    if mask <= 0 or mask >= 1 << b:
        raise ValueError("A mask must be nonempty and use only available beam indices.")
    selected = np.array([i for i in range(b) if mask & (1 << i)], dtype=int)
    hidden = np.array([i for i in range(b) if not mask & (1 << i)], dtype=int)
    return selected, hidden


@dataclass
class GaussianPowerModel:
    """May be constructed directly from saved mean/covariance/rank parameters.

    A relative mean/covariance lives in the zero-sum contrast subspace. Its
    conditional mean is centered relative power, not absolute dBm. The
    conditional method accepts one row or a batch and rejects unmasked powers.
    """
    mean: np.ndarray
    covariance: np.ndarray
    relative: bool
    rank: np.ndarray
    anchor: int | None = None
    shrinkage: float | None = None
    cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.mean = np.asarray(self.mean, dtype=float).copy()
        self.covariance = np.asarray(self.covariance, dtype=float).copy()
        self.rank = np.asarray(self.rank, dtype=int).copy()
        self.n_beams = len(self.mean)
        b = self.n_beams
        if b not in (6, 8) or self.covariance.shape != (b, b):
            raise ValueError("Only six/eight-beam models are supported.")
        if sorted(self.rank.tolist()) != list(range(b)):
            raise ValueError("rank must be a permutation of beam indices.")
        if not np.isfinite(self.mean).all() or not np.isfinite(self.covariance).all():
            raise ValueError("Nonfinite model parameters.")
        if not np.allclose(self.covariance, self.covariance.T, atol=1e-9):
            raise ValueError("Covariance must be symmetric.")
        self.anchor = int(self.rank[0]) if self.anchor is None else int(self.anchor)
        if not 0 <= self.anchor < b:
            raise ValueError("Invalid anchor.")

    def parameters_for_mask(self, mask):
        mask = int(mask)
        if mask in self.cache:
            return self.cache[mask]
        b = self.n_beams
        selected, hidden = _mask_indices(mask, b)
        if self.relative:
            anchor = self.anchor if self.anchor in selected else int(selected[0])
            others = selected[selected != anchor]
            design = np.zeros((len(others), b))
            if len(others):
                design[np.arange(len(others)), others] = 1.0
                design[:, anchor] = -1.0
        else:
            anchor, others = -1, selected
            design = np.eye(b)[selected]
        if len(design):
            gram = design @ self.covariance @ design.T
            gain = np.linalg.solve(gram, design @ self.covariance).T
            cov = self.covariance - gain @ design @ self.covariance
        else:
            gain = np.zeros((b, 0))
            cov = self.covariance.copy()
        cov = (cov + cov.T) / 2.0
        params = selected, hidden, anchor, others, design, gain, cov
        self.cache[mask] = params
        return params

    def conditional(self, mask, observed):
        observed = np.asarray(observed, dtype=float)
        one = observed.ndim == 1
        rows = observed[None, :] if one else observed
        if rows.ndim != 2 or rows.shape[1] != self.n_beams:
            raise ValueError("Observed powers must have shape (B,) or (N,B).")
        selected, hidden, anchor, others, design, gain, cov = self.parameters_for_mask(mask)
        if not np.isfinite(rows[:, selected]).all():
            raise ValueError("An acquired power is missing.")
        if len(hidden) and not np.isnan(rows[:, hidden]).all():
            raise ValueError("Unqueried values must be hidden with NaN.")
        values = rows[:, others] - rows[:, anchor, None] if self.relative else rows[:, selected]
        mean = self.mean[None, :] + (values - self.mean @ design.T) @ gain.T
        return (mean[0] if one else mean), cov.copy()

    def posterior_batch(self, mask, observed):
        return self.conditional(mask, observed)


def fit_gaussian(training_data, relative=True, shrinkage=0.1, anchor=None):
    """Fit on explicitly supplied training vectors only; no implicit splitting.

    The same intrinsic-subspace shrinkage formula is used in both variants.
    Each variant can independently select lambda from SHRINKAGE_GRID using
    validation. This comparison does not isolate invariance as a causal factor.
    """
    power = _powers(training_data)
    if len(power) < 2 or not 0 < shrinkage <= 1:
        raise ValueError("At least two training rows and 0 < shrinkage <= 1 required.")
    b = power.shape[1]
    if relative:
        values = power - power.mean(axis=1, keepdims=True)
        projection = np.eye(b) - np.ones((b, b)) / b
        dimension = b - 1
    else:
        values = power
        projection = np.eye(b)
        dimension = b
    empirical = np.cov(values, rowvar=False, ddof=1)
    scale = max(float(np.trace(empirical) / dimension), VARIANCE_TARGET_FLOOR)
    covariance = (1 - shrinkage) * empirical + shrinkage * scale * projection
    rank = np.argsort(-power.mean(axis=0), kind="stable")
    return GaussianPowerModel(values.mean(axis=0), covariance, bool(relative), rank,
                              anchor=anchor, shrinkage=float(shrinkage))


def _conditional_excess(model, mask, observed):
    """Accept either shared covariance (B,B) or row-specific covariance (N,B,B)."""
    n, b = observed.shape
    selected, hidden = _mask_indices(mask, b)
    best = selected[np.argmax(observed[:, selected], axis=1)]
    if not len(hidden):
        return best, hidden, np.empty((n, 0)), np.empty((n, 0))
    mean, raw_cov = model.conditional(int(mask), observed)
    mean, raw_cov = np.asarray(mean, dtype=float), np.asarray(raw_cov, dtype=float)
    if mean.shape != (n, b):
        raise ValueError("conditional must return batch mean with shape (N,B).")
    if raw_cov.shape == (b, b):
        cov = np.broadcast_to(raw_cov, (n, b, b))
    elif raw_cov.shape == (n, b, b):
        cov = raw_cov
    else:
        raise ValueError("conditional covariance must have shape (B,B) or (N,B,B).")
    if not np.isfinite(mean).all() or not np.isfinite(cov).all():
        raise ValueError("Nonfinite conditional moments.")
    row = np.arange(n)
    diagonal = np.diagonal(cov, axis1=1, axis2=2)
    if model.relative:
        excess = mean[:, hidden] - mean[row, best, None]
        variance = (diagonal[:, hidden] + diagonal[row, best, None]
                    - 2 * cov[row[:, None], best[:, None], hidden[None, :]])
    else:
        excess = mean[:, hidden] - observed[row, best, None]
        variance = diagonal[:, hidden]
    if np.min(variance) < -1e-7:
        raise ValueError("Conditional excess variance is materially negative.")
    sd = np.sqrt(np.maximum(variance, 0.0))
    return best, hidden, excess, sd


def _acquisition_scores(excess, sd, acquisition, beta, acquisition_delta):
    if acquisition == "ucb":
        return excess + beta * sd
    if acquisition in ("ei", "ei_delta"):
        threshold = acquisition_delta if acquisition == "ei_delta" else 0.0
        difference = excess - threshold
        score = np.maximum(difference, 0.0)
        positive = sd > 0
        z = np.divide(difference, sd, out=np.zeros_like(difference), where=positive)
        ei = difference * ndtr(z) + sd * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
        score[positive] = np.maximum(ei[positive], 0.0)
        return score
    raise ValueError("Acquisition must be ucb, ei, ei_delta or fixedrank.")


def exact_mixture_ei(model, mask, observed, threshold=0.0):
    """Component-weighted EI of improvement over the paid best plus threshold.

    This is an established Bayesian acquisition adapter, not a new acquisition
    rule. Unlike ei/ei_delta, it does not replace a mixture by one Gaussian.
    """
    selected, hidden = _mask_indices(mask, model.n_beams)
    best = selected[np.argmax(observed[:, selected], axis=1)]
    weights, means, cov = model.component_posterior(mask, observed)
    n, k, _ = means.shape
    best_mean = np.take_along_axis(means, np.broadcast_to(best[:, None, None], (n, k, 1)), axis=2)
    gain_mean = means[:, :, hidden] - best_mean - float(threshold)
    diagonal = np.diagonal(cov, axis1=1, axis2=2)
    best_cov = cov[:, best, :].transpose(1, 0, 2)
    variance = diagonal[:, hidden][None, :, :] + diagonal[:, best].T[:, :, None] - 2 * best_cov[:, :, hidden]
    if np.min(variance) < -1e-7:
        raise ValueError("Negative component gain variance")
    sd = np.sqrt(np.maximum(variance, 0.0))
    z = np.divide(gain_mean, sd, out=np.zeros_like(gain_mean), where=sd > 0)
    ei = gain_mean * ndtr(z) + sd * np.exp(-.5 * z*z) / np.sqrt(2*np.pi)
    ei = np.where(sd > 0, np.maximum(ei, 0.), np.maximum(gain_mean, 0.))
    return np.sum(weights[:, :, None] * ei, axis=1)


@dataclass
class PathTrace:
    """Complete offline path; every prefix is a valid paid causal acquisition.

    prefix_excess_* has shape (N,B,B): vector, prefix length minus one, beam.
    Already acquired beams have mean -inf and SD 0. Full-information regret
    exists only for evaluation, after the acquisition path has been generated.
    """
    query_order: np.ndarray
    prefix_choice: np.ndarray
    prefix_masks: np.ndarray
    prefix_excess_mean: np.ndarray
    prefix_excess_sd: np.ndarray
    prefix_regret: np.ndarray
    metadata: dict
    acquisition: str
    acquisition_beta: float
    acquisition_delta: float

    @property
    def n_beams(self):
        return self.query_order.shape[1]

    @property
    def n_rows(self):
        return self.query_order.shape[0]


def generate_paths(data, model, acquisition="ucb", beta=1.0, acquisition_delta=0.0):
    """Generate every prefix without any q_stop-dependent action or stopping.

    data may be {"powers": array, "date": array, "cell": array}. Model attributes
    are n_beams, relative, anchor, rank; its conditional method receives only
    masked acquired powers. EI-delta depends on its declared tolerance but
    remains independent of the later stopping multiplier.
    """
    power = _powers(data)
    n, b = power.shape
    if int(model.n_beams) != b:
        raise ValueError("Model and data beam counts differ.")
    if acquisition not in ("ucb", "ei", "ei_delta", "fixedrank", "mixture_ei", "mixture_ei_delta"):
        raise ValueError("Unknown acquisition.")
    if not np.isfinite(beta) or beta < 0 or acquisition_delta < 0:
        raise ValueError("Nonnegative finite acquisition parameters required.")
    rank = np.asarray(model.rank, dtype=int)
    if sorted(rank.tolist()) != list(range(b)):
        raise ValueError("Model rank must be a beam permutation.")
    anchor = int(model.anchor)
    if not 0 <= anchor < b:
        raise ValueError("Invalid model anchor.")
    revealed = np.full((n, b), np.nan)
    masks = np.zeros(n, np.uint16)
    order = np.full((n, b), -1, int)
    choice = np.full((n, b), -1, int)
    prefix_masks = np.zeros((n, b), np.uint16)
    mu = np.full((n, b, b), -np.inf)
    sigma = np.zeros((n, b, b))
    chosen_power = np.full((n, b), np.nan)
    next_beams = np.full(n, anchor, dtype=int)
    rows_all = np.arange(n)
    for depth in range(b):
        if not np.isnan(revealed[rows_all, next_beams]).all():
            raise AssertionError("A beam would be queried twice.")
        # The only access to an unqueried entry during policy construction.
        revealed[rows_all, next_beams] = power[rows_all, next_beams]
        order[:, depth] = next_beams
        masks |= (1 << next_beams).astype(np.uint16)
        prefix_masks[:, depth] = masks
        proposals = np.full(n, -1, int)
        for mask in np.unique(masks):
            rows = np.flatnonzero(masks == mask)
            best, hidden, excess, sd = _conditional_excess(model, int(mask), revealed[rows])
            choice[rows, depth] = best
            chosen_power[rows, depth] = revealed[rows, best]
            if not len(hidden):
                continue
            mu[np.ix_(rows, [depth], hidden)] = excess[:, None, :]
            sigma[np.ix_(rows, [depth], hidden)] = sd[:, None, :]
            if acquisition == "fixedrank":
                next_one = next(int(candidate) for candidate in rank if candidate in hidden)
                proposals[rows] = next_one
            elif acquisition in ("mixture_ei", "mixture_ei_delta"):
                threshold = acquisition_delta if acquisition == "mixture_ei_delta" else 0.
                scores = exact_mixture_ei(model, int(mask), revealed[rows], threshold)
                proposals[rows] = hidden[np.argmax(scores, axis=1)]
            else:
                scores = _acquisition_scores(excess, sd, acquisition, beta, acquisition_delta)
                proposals[rows] = hidden[np.argmax(scores, axis=1)]
        next_beams = proposals
    if not np.all(np.sort(order, axis=1) == np.arange(b)[None, :]):
        raise AssertionError("The full path must query each beam exactly once.")
    if not np.all(order[:, 0] == anchor):
        raise AssertionError("Initial paid query differs from anchor.")
    # Oracle powers are used only after paths are fixed, solely for evaluation.
    regret = np.maximum(power.max(axis=1, keepdims=True) - chosen_power, 0.0)
    return PathTrace(order, choice, prefix_masks, mu, sigma, regret,
                     _metadata(data, n), acquisition, float(beta), float(acquisition_delta))


def evaluate_paths(paths, delta=3.0, q_stop=1.0):
    """Choose first passing prefix; q_stop=+inf explicitly means a full scan."""
    if delta < 0 or not np.isfinite(delta) or q_stop < 0 or np.isnan(q_stop):
        raise ValueError("A finite nonnegative delta and nonnegative q_stop are required.")
    n, b = paths.n_rows, paths.n_beams
    if np.isposinf(q_stop):
        depth = np.full(n, b - 1, dtype=int)
    else:
        upper = paths.prefix_excess_mean + float(q_stop) * paths.prefix_excess_sd
        passed = np.max(upper, axis=2) <= float(delta)
        if not passed[:, -1].all():
            raise AssertionError("A complete scan must always terminate.")
        depth = np.argmax(passed, axis=1)
    row = np.arange(n)
    cost = depth + 1
    order = paths.query_order.copy()
    order[np.arange(b)[None, :] >= cost[:, None]] = -1
    chosen = paths.prefix_choice[row, depth]
    mask = paths.prefix_masks[row, depth]
    if not np.all((mask & (1 << chosen)) != 0):
        raise AssertionError("An unmeasured beam was selected.")
    if not ((cost >= 1) & (cost <= b)).all():
        raise AssertionError("Every replay must pay for at least its first probe.")
    return dict(chosen=chosen, cost=cost, query_order=order, queried_mask=mask,
                regret_db=paths.prefix_regret[row, depth].copy(), n_beams=b,
                delta=float(delta), q_stop=float(q_stop), metadata=paths.metadata)


def replay_static(data, subset):
    """Pay for a fixed nonempty subset and return its measured maximum."""
    power = _powers(data)
    n, b = power.shape
    subset = tuple(sorted(int(x) for x in subset))
    if not subset or len(set(subset)) != len(subset) or min(subset) < 0 or max(subset) >= b:
        raise ValueError("Invalid static subset.")
    selected = np.array(subset)
    chosen = selected[np.argmax(power[:, selected], axis=1)]
    order = np.full((n, b), -1, int)
    order[:, :len(subset)] = selected
    regret = np.maximum(power.max(axis=1) - power[np.arange(n), chosen], 0.0)
    return dict(chosen=chosen, cost=np.full(n, len(subset), int), query_order=order,
                queried_mask=np.full(n, sum(1 << i for i in subset), np.uint16),
                regret_db=regret, n_beams=b, metadata=_metadata(data, n))


def metric_values(data_or_result, result=None, delta=None):
    """Accept metric_values(result) or the stage1-style (data,result) call."""
    if result is None:
        result = data_or_result
        regret = np.asarray(result["regret_db"], dtype=float)
        b = int(result["n_beams"])
    else:
        power = _powers(data_or_result)
        b = power.shape[1]
        regret = np.maximum(power.max(axis=1) - power[np.arange(len(power)), result["chosen"]], 0.)
    delta = float(result.get("delta", 3.0) if delta is None else delta)
    if not np.isfinite(delta) or delta < 0:
        raise ValueError("A finite nonnegative delta is required.")
    cost = np.asarray(result["cost"])
    if len(cost) != len(regret) or len(cost) == 0:
        raise ValueError("Cost and regret vectors must have matching nonzero lengths.")
    return dict(n=len(regret), mean_queries=float(cost.mean()),
                query_fraction=float(cost.mean() / b),
                measurement_saving_fraction=float(1 - cost.mean() / b),
                violation_rate=float(np.mean(regret > delta + VIOLATION_TOLERANCE)),
                violation_count=int(np.sum(regret > delta + VIOLATION_TOLERANCE)),
                mean_regret_db=float(regret.mean()), p95_regret_db=float(np.quantile(regret, .95)),
                max_regret_db=float(regret.max()),
                top1_power_match_fraction=float(np.mean(regret <= 1e-9)))


def train_optimal_subsets(training_data, delta=3.0):
    """Enumerate all 2^B-1 subsets on supplied TRAINING data; return best_by_size, rows.

    For each size select minimum violation fraction, mean regret, then lexical
    subset. Select the deployed size later using validation, never test.
    """
    power = _powers(training_data)
    b = power.shape[1]
    rows, best_by_size = [], {}
    for size in range(1, b + 1):
        current = []
        for subset in combinations(range(b), size):
            metrics = metric_values(replay_static(power, subset), delta=delta)
            item = dict(k=size, subset=subset, delta=float(delta), **metrics)
            rows.append(item)
            current.append(item)
        winner = min(current, key=lambda x: (x["violation_rate"], x["mean_regret_db"], x["subset"]))
        best_by_size[size] = winner["subset"]
    return best_by_size, rows


def grid_metrics(paths, deltas=DELTA_GRID, q_grid=STOP_Q_GRID):
    """Pure lookup of fixed path prefixes; call only on approved development data."""
    rows = []
    for delta in deltas:
        for index, q in enumerate(q_grid):
            result = evaluate_paths(paths, delta=delta, q_stop=q)
            rows.append(dict(delta=float(delta), q_stop=float(q), parameter_order=index,
                             **metric_values(result, delta=delta)))
    return rows


def select_validation(rows, alpha=0.05):
    """Caller supplies candidates for ONE delta, including the full-scan fallback.

    A candidate may include model/acquisition/shrinkage keys. Its declared
    parameter_order breaks the final tie; enumeration must be fixed in advance.
    """
    candidates = list(rows)
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one.")
    if len({float(r["delta"]) for r in candidates}) != 1:
        raise ValueError("Select one tolerance at a time.")
    feasible = [r for r in candidates if r["violation_rate"] <= alpha]
    if not feasible:
        raise ValueError("No feasible candidate; include an explicit full-scan fallback.")
    return min(feasible, key=lambda r: (r["mean_queries"], r["violation_rate"],
                                        r["mean_regret_db"], r["parameter_order"])).copy()
