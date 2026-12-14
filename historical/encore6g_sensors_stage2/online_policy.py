"""One-vector sequential querying with callback-only access to hidden powers.

This module does not build a full offline path or receive the complete current
power vector. Shared numeric acquisition helpers receive only the paid mask
and the observed vector with NaN in every unqueried position.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from benchmark.primitives import _conditional_excess, _acquisition_scores, exact_mixture_ei


STOP_SCALE_FLOOR = 1e-6
ACQUISITIONS = ("ucb", "ei", "ei_delta", "fixedrank", "mixture_ei", "mixture_ei_delta")


def select_online(model, query: Callable[[int], float], *, acquisition="ucb", beta=1.0,
                  acquisition_delta=0.0, delta=3.0, q_stop=1.5,
                  scale_floor=STOP_SCALE_FLOOR, return_trace=False):
    """Acquire one paid scalar at a time and return the best measured beam.

    query(index) is the only access to current unmeasured RSRP. It must return
    a finite scalar in dBm. Callback failures propagate: no invented power or
    uncharged fallback is substituted. A beam is never queried twice.

    Conditional/scoring routines match the shared replay. Acquisition uses
    the raw posterior scale. Only the stopping scale is floored, as in the
    offline normalize_scales operation. Positive infinity q forces a complete
    paid scan while retaining the same acquisition order.

    model_calls counts top-level conditional evaluations plus extra explicit
    component-posterior calls needed by exact mixture EI. A GMM conditional
    evaluation already contains one component-posterior calculation internally;
    it is counted once, not twice. Per-tree boosting calls are not enumerated.
    """
    b = int(model.n_beams)
    if b not in (6, 8):
        raise ValueError("Expected a six- or eight-candidate model.")
    anchor = int(model.anchor)
    rank = np.asarray(model.rank, dtype=int)
    if not 0 <= anchor < b or sorted(rank.tolist()) != list(range(b)):
        raise ValueError("Invalid anchor or training beam rank.")
    if not callable(query) or acquisition not in ACQUISITIONS:
        raise ValueError("Supply a query callback and a supported acquisition.")
    if acquisition.startswith("mixture_ei") and not callable(getattr(model, "component_posterior", None)):
        raise ValueError("Exact mixture EI requires a component posterior model.")
    if (not np.isfinite(beta) or beta < 0 or not np.isfinite(acquisition_delta)
            or acquisition_delta < 0 or not np.isfinite(delta) or delta < 0):
        raise ValueError("Acquisition beta, acquisition delta and loss delta must be finite and nonnegative.")
    if np.isnan(q_stop) or q_stop < 0 or not np.isfinite(scale_floor) or scale_floor <= 0:
        raise ValueError("q_stop must be nonnegative; stopping scale floor must be finite and positive.")
    observed = np.full((1, b), np.nan)
    mask, next_beam = 0, anchor
    order, powers, traces = [], [], []
    conditional_calls = 0
    extra_component_calls = 0
    stop_reason = "all_candidates_paid"
    while len(order) < b:
        if mask & (1 << next_beam):
            raise AssertionError("An already paid candidate would be queried again.")
        value = np.asarray(query(int(next_beam)))
        if value.ndim != 0 or not np.isfinite(value).item():
            raise ValueError("The query callback must return one finite scalar power.")
        power = float(value)
        observed[0, next_beam] = power
        mask |= 1 << next_beam
        order.append(int(next_beam))
        powers.append(power)
        selected = np.array([j for j in range(b) if mask & (1 << j)], dtype=int)
        chosen = int(selected[np.argmax(observed[0, selected])])
        if len(order) == b:
            if return_trace:
                traces.append(dict(cost=len(order), queried_mask=mask, chosen=chosen,
                                   max_stop_upper=None, stopped=True, reason="all_candidates_paid"))
            break
        best, hidden, gain_mean, raw_sd = _conditional_excess(model, mask, observed)
        conditional_calls += 1
        if int(best[0]) != chosen:
            raise AssertionError("Conditional helper disagrees with the measured-best decision.")
        stopping_sd = np.maximum(raw_sd, scale_floor)
        maximum_upper = (float(np.max(gain_mean + float(q_stop) * stopping_sd))
                         if np.isfinite(q_stop) else np.inf)
        stopped = bool(np.isfinite(q_stop) and maximum_upper <= delta)
        if return_trace:
            traces.append(dict(cost=len(order), queried_mask=mask, chosen=chosen,
                               max_stop_upper=maximum_upper, stopped=stopped,
                               reason="bound_passed" if stopped else "continue"))
        if stopped:
            stop_reason = "bound_passed"
            break
        if acquisition == "fixedrank":
            next_beam = next(int(j) for j in rank if not mask & (1 << int(j)))
        elif acquisition in ("mixture_ei", "mixture_ei_delta"):
            threshold = acquisition_delta if acquisition == "mixture_ei_delta" else 0.0
            scores = exact_mixture_ei(model, mask, observed, threshold=threshold)
            extra_component_calls += 1
            next_beam = int(hidden[np.argmax(scores[0])])
        else:
            scores = _acquisition_scores(gain_mean, raw_sd, acquisition, beta, acquisition_delta)
            next_beam = int(hidden[np.argmax(scores[0])])
    if not mask & (1 << chosen) or len(order) != mask.bit_count():
        raise AssertionError("Returned action or accounting is inconsistent with paid observations.")
    output = dict(
        chosen=chosen, chosen_power_dbm=float(observed[0, chosen]), cost=len(order),
        query_order=order, queried_powers_dbm=powers, queried_mask=mask,
        observed=observed[0].copy(), n_beams=b, stop_reason=stop_reason,
        conditional_calls=conditional_calls, extra_component_posterior_calls=extra_component_calls,
        model_calls=conditional_calls + extra_component_calls,
        acquisition=acquisition, beta=float(beta), acquisition_delta=float(acquisition_delta),
        delta=float(delta), q_stop=float(q_stop), scale_floor=float(scale_floor),
    )
    if return_trace:
        output["trace"] = traces
    return output


run_online_policy = select_online
