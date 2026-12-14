"""Descriptive paired evaluation for already constructed replay outcomes.

No function reads data files, fits a model, or unlocks a holdout. The primary
bootstrap resamples whole released physical-cell groups across the supplied
dates. Its percentile intervals are conditional descriptive sensitivity
intervals, not guarantees for future days, routes, cells or radio operation.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date as calendar_date

import numpy as np


PRIMARY_DELTA_DB = 3.0
PRIMARY_ALPHA = 0.05
VIOLATION_TOLERANCE = 1e-7
BOOTSTRAP_SEED = 20261127
BOOTSTRAP_REPLICATES = 2000
PAIRED_METRICS = (
    "mean_queries", "violation_rate", "mean_regret_db",
    "p95_regret_db", "p99_regret_db", "max_regret_db",
)


def _outcomes(result):
    if not isinstance(result, Mapping):
        raise ValueError("Supply a replay result with cost, regret_db and n_beams.")
    cost = np.asarray(result["cost"], dtype=float)
    regret = np.asarray(result["regret_db"], dtype=float)
    if cost.ndim != 1 or regret.ndim != 1 or len(cost) != len(regret) or len(cost) == 0:
        raise ValueError("Cost and regret must be equal-length nonempty vectors.")
    raw_b = result["n_beams"]
    b = int(raw_b)
    if b not in (6, 8) or b != raw_b:
        raise ValueError("Expected six or eight candidates.")
    if not np.isfinite(cost).all() or not np.isfinite(regret).all():
        raise ValueError("Replay outcomes must be finite.")
    if np.any(cost < 1) or np.any(cost > b) or np.any(cost != np.round(cost)):
        raise ValueError("Every row must pay an integer number of queries between one and B.")
    if np.any(regret < -VIOLATION_TOLERANCE):
        raise ValueError("Power regret cannot be materially negative.")
    if "chosen" in result and "queried_mask" in result:
        chosen = np.asarray(result["chosen"])
        masks = np.asarray(result["queried_mask"])
        if chosen.shape != cost.shape or masks.shape != cost.shape:
            raise ValueError("Chosen beams and masks must align with outcomes.")
        if (not np.issubdtype(chosen.dtype, np.integer)
                or not np.issubdtype(masks.dtype, np.integer)
                or np.any(chosen < 0) or np.any(chosen >= b)
                or np.any(masks <= 0) or np.any(masks >= 1 << b)):
            raise ValueError("Invalid chosen beam or queried mask.")
        if not np.all((masks & (1 << chosen)) != 0):
            raise ValueError("A selected beam was not paid for.")
        paid_counts = np.array([int(m).bit_count() for m in masks])
        if not np.array_equal(paid_counts, cost):
            raise ValueError("Paid query counts do not match the revealed masks.")
    return cost, np.maximum(regret, 0.0), b


def _metadata(metadata, n):
    if not isinstance(metadata, Mapping):
        raise ValueError("Metadata must contain date and cell_id/cell arrays.")
    out = {}
    for key in ("date", "cell_id", "cell", "measurement_id", "time_s", "row_id", "operator"):
        if key in metadata:
            values = np.asarray(metadata[key])
            if values.ndim != 1 or len(values) != n:
                raise ValueError(f"Metadata {key} is not aligned with outcomes.")
            out[key] = values.copy()
    if "date" not in out or ("cell_id" not in out and "cell" not in out):
        raise ValueError("Date and released cell identifiers are required.")
    if "cell_id" in out and "cell" in out:
        if not np.array_equal(out["cell_id"].astype(str), out["cell"].astype(str)):
            raise ValueError("cell and cell_id aliases disagree.")
    out["cell_id"] = out.get("cell_id", out.get("cell")).astype(str)
    if np.isin(out["cell_id"], ["", "None", "nan", "NaN", "inf", "-inf"]).any():
        raise ValueError("Missing or nonfinite cell identifiers.")
    out["date"] = out["date"].astype(str)
    for value in np.unique(out["date"]):
        try:
            parsed = calendar_date.fromisoformat(str(value))
        except ValueError as exc:
            raise ValueError("Dates must have YYYY-MM-DD format.") from exc
        if parsed.isoformat() != value:
            raise ValueError("Dates must have canonical YYYY-MM-DD format.")
    if "time_s" in out:
        out["time_s"] = out["time_s"].astype(float)
        if not np.isfinite(out["time_s"]).all():
            raise ValueError("Nonfinite timestamps.")
    if "row_id" in out:
        out["row_id"] = out["row_id"].astype(str)
        if len(np.unique(out["row_id"])) != n:
            raise ValueError("Repeated row IDs would double-count an observation.")
    if "operator" in out:
        operators = np.unique(out["operator"].astype(str))
        if len(operators) != 1:
            raise ValueError("Evaluate operators separately; do not pool local cell IDs or carrier results.")
        out["operator"] = out["operator"].astype(str)
    return out


def _check_result_alignment(result, meta):
    """Check identifiers carried by the result when available; do not realign."""
    checked = []
    supplied = result.get("metadata", {})
    if not isinstance(supplied, Mapping):
        raise ValueError("Result metadata must be a mapping when supplied.")
    for key in ("row_id", "date", "measurement_id", "cell_id", "cell"):
        if key not in supplied:
            continue
        canonical = "cell_id" if key == "cell" else key
        if canonical not in meta:
            continue
        values = np.asarray(supplied[key])
        if not np.array_equal(values.astype(str), meta[canonical].astype(str)):
            raise ValueError(f"Result and evaluation metadata disagree in {key}; paired rows cannot be assumed.")
        checked.append(key)
    return checked


def _check_targets(delta, alpha):
    if not np.isfinite(delta) or delta < 0 or not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("Require finite delta >= 0 and 0 < alpha < 1.")


def chronological_order(metadata):
    """Stable row order by date, timestamp, measurement, cell and row identity."""
    n = len(np.asarray(metadata["date"]))
    meta = _metadata(metadata, n)
    keys = [np.arange(n)]
    for key in ("row_id", "cell_id", "measurement_id", "time_s", "date"):
        if key in meta:
            keys.append(meta[key])
    return np.lexsort(tuple(keys))


def _counts(meta, rows):
    n = int(np.sum(rows))
    return dict(
        n=n,
        n_days=int(len(np.unique(meta["date"][rows]))),
        n_cells=int(len(np.unique(meta["cell_id"][rows]))),
        n_measurement_ids=(int(len(np.unique(meta["measurement_id"][rows])))
                           if "measurement_id" in meta else None),
    )


def _metrics(cost, regret, b, delta, alpha):
    if len(cost) == 0:
        return dict(n=0, n_beams=b, mean_queries=None, query_fraction=None,
                    measurement_saving_fraction=None, violation_count=0,
                    violation_rate=None, mean_regret_db=None, p95_regret_db=None,
                    p99_regret_db=None, max_regret_db=None,
                    top1_power_match_fraction=None, empirical_target_met=None)
    failure = regret > float(delta) + VIOLATION_TOLERANCE
    rate = float(failure.mean())
    return dict(n=len(cost), n_beams=b, mean_queries=float(cost.mean()),
                query_fraction=float(cost.mean() / b),
                measurement_saving_fraction=float(1 - cost.mean() / b),
                violation_count=int(failure.sum()), violation_rate=rate,
                mean_regret_db=float(regret.mean()),
                p95_regret_db=float(np.quantile(regret, .95, method="linear")),
                p99_regret_db=float(np.quantile(regret, .99, method="linear")),
                max_regret_db=float(regret.max()),
                top1_power_match_fraction=float(np.mean(regret <= 1e-9)),
                empirical_target_met=bool(rate <= alpha))


def _group_summary(cost, regret, b, meta, rows, delta, alpha):
    return {**_metrics(cost[rows], regret[rows], b, delta, alpha), **_counts(meta, rows)}


def _seen_cells(meta, training_cell_ids):
    if training_cell_ids is None:
        return None
    if isinstance(training_cell_ids, Mapping):
        training = training_cell_ids
        raw = training.get("cell_id", training.get("cell"))
        if raw is None:
            raise ValueError("Training metadata has no cell IDs.")
        if "operator" in training and "operator" in meta:
            if not np.array_equal(np.unique(np.asarray(training["operator"]).astype(str)),
                                  np.unique(meta["operator"].astype(str))):
                raise ValueError("Training and evaluated operator identities differ.")
    else:
        raw = training_cell_ids
    cells = np.asarray(raw)
    if cells.ndim != 1:
        raise ValueError("Training cell IDs must be a one-dimensional sequence.")
    return np.isin(meta["cell_id"], cells.astype(str))


def summarize_policy(result, metadata, training_cell_ids=None,
                     delta=PRIMARY_DELTA_DB, alpha=PRIMARY_ALPHA):
    """Summarize overall, chronological day/cell groups and training-cell strata.

    Outcome inputs are cost/regret arrays already produced by the frozen
    replay. No full power array is accessed here. Per-row intervals are not
    calculated. A seen cell means present in the supplied training vector set.
    """
    _check_targets(delta, alpha)
    cost, regret, b = _outcomes(result)
    n = len(cost)
    meta = _metadata(metadata, n)
    checked = _check_result_alignment(result, meta)
    seen = _seen_cells(meta, training_cell_ids)
    all_rows = np.ones(n, dtype=bool)
    overall = _group_summary(cost, regret, b, meta, all_rows, delta, alpha)
    per_date = []
    for day in np.unique(meta["date"]):
        rows = meta["date"] == day
        per_date.append(dict(date=str(day), **_group_summary(cost, regret, b, meta, rows, delta, alpha)))
    order = chronological_order(meta)
    _, first = np.unique(meta["cell_id"][order], return_index=True)
    cell_order = meta["cell_id"][order[np.sort(first)]]
    per_cell = []
    for cell in cell_order:
        rows = meta["cell_id"] == cell
        dates = np.unique(meta["date"][rows])
        item = dict(cell_id=str(cell), first_date=str(dates[0]), last_date=str(dates[-1]),
                    dates=dates.tolist(), **_group_summary(cost, regret, b, meta, rows, delta, alpha))
        if "time_s" in meta:
            item["first_time_s"] = float(meta["time_s"][rows].min())
            item["last_time_s"] = float(meta["time_s"][rows].max())
        if seen is not None:
            item["seen_in_training_vectors"] = bool(seen[rows][0])
        per_cell.append(item)
    cell_strata, date_cell_strata = [], []
    if seen is not None:
        for label, mask in (("seen_training_cell", seen), ("unseen_training_cell", ~seen)):
            cell_strata.append(dict(stratum=label, **_group_summary(cost, regret, b, meta, mask, delta, alpha)))
        for day in np.unique(meta["date"]):
            for label, mask in (("seen_training_cell", seen), ("unseen_training_cell", ~seen)):
                rows = (meta["date"] == day) & mask
                date_cell_strata.append(dict(date=str(day), stratum=label,
                                            **_group_summary(cost, regret, b, meta, rows, delta, alpha)))
    return dict(
        delta_db=float(delta), alpha=float(alpha), violation_tolerance=VIOLATION_TOLERANCE,
        operator=(str(meta["operator"][0]) if "operator" in meta else None),
        overall=overall, per_date=per_date, per_cell=per_cell,
        cell_strata=cell_strata, per_date_cell_strata=date_cell_strata,
        day_balanced_means={key: float(np.mean([d[key] for d in per_date]))
                            for key in ("mean_queries", "violation_rate", "mean_regret_db")},
        worst_observed_day_violation_rate=max(d["violation_rate"] for d in per_date),
        all_observed_days_meet_empirical_target=all(d["empirical_target_met"] for d in per_date),
        alignment_identifiers_checked=checked,
        seen_cell_definition="Present among supplied training complete-vector cell IDs; not necessarily an unseen geographical route",
        interval_policy="No row-IID Wilson/binomial interval is reported",
    )


def _weighted_linear_quantiles(sorted_values, sorted_cluster, multiplicity, probabilities=(.95, .99)):
    """Exact np.quantile(method='linear') for integer repeated observations."""
    weights = multiplicity[sorted_cluster]
    cumulative = np.cumsum(weights)
    size = int(cumulative[-1])
    if size <= 0:
        raise ValueError("An empty cluster bootstrap sample is invalid.")
    output = []
    for probability in probabilities:
        location = (size - 1) * probability
        low, high = int(np.floor(location)), int(np.ceil(location))
        lo_index = int(np.searchsorted(cumulative, low, side="right"))
        hi_index = int(np.searchsorted(cumulative, high, side="right"))
        output.append(float(sorted_values[lo_index] + (location - low) *
                            (sorted_values[hi_index] - sorted_values[lo_index])))
    maximum_index = int(np.searchsorted(cumulative, size - 1, side="right"))
    return output + [float(sorted_values[maximum_index])]


def paired_cell_bootstrap(reference_result, candidate_result, metadata, *,
                          delta=PRIMARY_DELTA_DB, n_bootstrap=BOOTSTRAP_REPLICATES,
                          confidence_level=.95, seed=BOOTSTRAP_SEED):
    """Paired whole-cell percentile sensitivity intervals, conditional on days.

    Resample C cell labels C times with replacement; retain every row of each
    sampled cell across the supplied dates. Apply identical multiplicities to
    both policies. The point estimand and bootstrap means weight observations,
    not cells equally. No unseen-day uncertainty or cell-independence guarantee
    is asserted. A single observed cell yields no interval.
    """
    if not np.isfinite(delta) or delta < 0:
        raise ValueError("delta must be finite and nonnegative.")
    if (not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 1
            or not np.isfinite(confidence_level) or not 0 < confidence_level < 1):
        raise ValueError("Require positive integer replicates and 0 < confidence_level < 1.")
    ref_cost, ref_regret, b = _outcomes(reference_result)
    cand_cost, cand_regret, other_b = _outcomes(candidate_result)
    if b != other_b or len(ref_cost) != len(cand_cost):
        raise ValueError("Paired policies must use the same rows and candidate count.")
    meta = _metadata(metadata, len(ref_cost))
    checked = dict(reference=_check_result_alignment(reference_result, meta),
                   candidate=_check_result_alignment(candidate_result, meta))
    labels, inverse = np.unique(meta["cell_id"], return_inverse=True)
    c = len(labels)
    sizes = np.bincount(inverse, minlength=c)
    point_ref = _metrics(ref_cost, ref_regret, b, delta, PRIMARY_ALPHA)
    point_cand = _metrics(cand_cost, cand_regret, b, delta, PRIMARY_ALPHA)
    report = dict(
        method="paired whole-physical-cell percentile bootstrap",
        interpretation="Descriptive sensitivity conditional on the supplied days; no future-day or independence guarantee",
        difference_direction="candidate minus reference; negative is lower for every listed metric",
        point_weighting="row-weighted over complete candidate vectors",
        cluster_key="released cell_id within one operator, retained across all supplied dates",
        n_rows=len(ref_cost), n_cells=c, n_days=int(len(np.unique(meta["date"]))),
        dates=np.unique(meta["date"]).tolist(),
        cluster_rows_min=int(sizes.min()), cluster_rows_median=float(np.median(sizes)),
        cluster_rows_max=int(sizes.max()),
        n_bootstrap=int(n_bootstrap) if c > 1 else 0,
        requested_replicates=int(n_bootstrap), nominal_confidence_level=float(confidence_level),
        seed=int(seed), delta_db=float(delta), alignment_identifiers_checked=checked,
        caveats=[
            "Cells can share a scanner snapshot and nearby propagation conditions, so separate cell clusters need not be independent.",
            "The observed dates are conditioned upon. Their mixture can change when cell multiplicities change; no new dates or routes are resampled.",
            "With very few dates, these intervals do not quantify generalization to a population of future driving days.",
            "Zero observed failures can yield a zero-width interval; this is not a zero-risk guarantee or an upper risk bound.",
            "Maximum-regret resampling cannot describe unobserved extreme losses.",
            "These are descriptive unadjusted comparisons, without p-values or a multiplicity-adjusted superiority claim.",
        ], metrics={},
    )
    if c < 2:
        report["interval_status"] = "Unavailable: fewer than two observed cell clusters"
        for key in PAIRED_METRICS:
            report["metrics"][key] = dict(reference=point_ref[key], candidate=point_cand[key],
                                          difference=point_cand[key] - point_ref[key],
                                          reference_interval=None, candidate_interval=None,
                                          paired_difference_interval=None)
        return report
    prepared = []
    for cost, regret in ((ref_cost, ref_regret), (cand_cost, cand_regret)):
        aggregates = np.column_stack([
            np.bincount(inverse, weights=cost, minlength=c),
            np.bincount(inverse, weights=(regret > delta + VIOLATION_TOLERANCE), minlength=c),
            np.bincount(inverse, weights=regret, minlength=c),
        ])
        order = np.argsort(regret, kind="stable")
        prepared.append((aggregates, regret[order], inverse[order]))
    draws = np.empty((int(n_bootstrap), 2, len(PAIRED_METRICS)), dtype=float)
    rng = np.random.default_rng(seed)
    unique_sampled = np.empty(int(n_bootstrap), dtype=int)
    sampled_rows = np.empty(int(n_bootstrap), dtype=int)
    probabilities = np.full(c, 1.0 / c)
    for iteration in range(int(n_bootstrap)):
        multiplicity = rng.multinomial(c, probabilities)
        denominator = int(multiplicity @ sizes)
        unique_sampled[iteration] = int(np.count_nonzero(multiplicity))
        sampled_rows[iteration] = denominator
        for policy, (aggregates, values, sorted_cluster) in enumerate(prepared):
            draws[iteration, policy, :3] = multiplicity @ aggregates / denominator
            draws[iteration, policy, 3:] = _weighted_linear_quantiles(values, sorted_cluster, multiplicity)
    tail = (1 - confidence_level) / 2
    bounds = [tail, 1 - tail]
    differences = draws[:, 1] - draws[:, 0]
    for index, key in enumerate(PAIRED_METRICS):
        report["metrics"][key] = dict(
            reference=point_ref[key], candidate=point_cand[key],
            difference=point_cand[key] - point_ref[key],
            reference_interval=np.quantile(draws[:, 0, index], bounds, method="linear").tolist(),
            candidate_interval=np.quantile(draws[:, 1, index], bounds, method="linear").tolist(),
            paired_difference_interval=np.quantile(differences[:, index], bounds, method="linear").tolist(),
        )
    report["interval_status"] = "Descriptive cell-cluster percentile intervals calculated"
    report["resampled_unique_cells_min"] = int(unique_sampled.min())
    report["resampled_unique_cells_median"] = float(np.median(unique_sampled))
    report["resampled_unique_cells_max"] = int(unique_sampled.max())
    report["resampled_rows_min"] = int(sampled_rows.min())
    report["resampled_rows_median"] = float(np.median(sampled_rows))
    report["resampled_rows_max"] = int(sampled_rows.max())
    return report


def _paired_groups(reference, candidate, identity):
    if len(reference) != len(candidate):
        raise AssertionError("Paired group tables have different lengths.")
    output = []
    for left, right in zip(reference, candidate):
        if any(left[key] != right[key] for key in identity):
            raise AssertionError("Paired group tables are misaligned.")
        differences = {key: (None if left[key] is None or right[key] is None else right[key] - left[key])
                       for key in PAIRED_METRICS}
        output.append({**{key: left[key] for key in identity},
                       "n": left["n"], "n_days": left["n_days"], "n_cells": left["n_cells"],
                       "n_measurement_ids": left["n_measurement_ids"],
                       "reference": left, "candidate": right, "difference": differences})
    return output


def compare_policies(reference_result, candidate_result, metadata, training_cell_ids=None, *,
                     delta=PRIMARY_DELTA_DB, alpha=PRIMARY_ALPHA,
                     n_bootstrap=BOOTSTRAP_REPLICATES, confidence_level=.95, seed=BOOTSTRAP_SEED,
                     reference_name="reference", candidate_name="candidate"):
    """Paired descriptive report on identical supplied outcomes and metadata.

    Both policies must already be frozen. This function does not select a
    preferred method, alter a stopping threshold or read any unprovided data.
    Cell-stratum bootstrap intervals are not silently added; subgroup point
    tables report their counts and observed metrics explicitly.
    """
    reference = summarize_policy(reference_result, metadata, training_cell_ids, delta, alpha)
    candidate = summarize_policy(candidate_result, metadata, training_cell_ids, delta, alpha)
    if reference["overall"]["n"] != candidate["overall"]["n"]:
        raise ValueError("Paired reports must evaluate identical row counts.")
    bootstrap = paired_cell_bootstrap(reference_result, candidate_result, metadata,
                                      delta=delta, n_bootstrap=n_bootstrap,
                                      confidence_level=confidence_level, seed=seed)
    return dict(
        reference_name=str(reference_name), candidate_name=str(candidate_name),
        delta_db=float(delta), alpha=float(alpha),
        difference_direction="candidate minus reference; negative is lower for all paired metrics",
        risk_units="fraction of vectors; multiply differences by 100 for percentage points",
        reference=reference, candidate=candidate,
        overall_difference={key: candidate["overall"][key] - reference["overall"][key]
                            for key in PAIRED_METRICS},
        paired_per_date=_paired_groups(reference["per_date"], candidate["per_date"], ("date",)),
        paired_per_cell=_paired_groups(reference["per_cell"], candidate["per_cell"], ("cell_id",)),
        paired_cell_strata=_paired_groups(reference["cell_strata"], candidate["cell_strata"], ("stratum",)),
        paired_per_date_cell_strata=_paired_groups(reference["per_date_cell_strata"],
                                                    candidate["per_date_cell_strata"], ("date", "stratum")),
        paired_cell_bootstrap=bootstrap,
        interpretation="Empirical point comparisons and conditional descriptive sensitivity; no acceptance guarantee or inferential superiority decision",
    )
