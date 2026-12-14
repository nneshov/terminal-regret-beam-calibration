"""Synthetic checks only. This file never loads an external measurement array."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from external_comparators import (
    batch_predictions, evaluate_batch, batch_critical_scores, rank_trace,
    train_greedy_coverage_rank, fixed_budget_result, group_max_scores, rank_budget,
)
from generalized_replay import fit_gaussian, generate_paths, VIOLATION_TOLERANCE


def run_checks():
    rng = np.random.default_rng(20261127)
    train = rng.normal(size=(120, 64)) * 4 + rng.normal(size=(120, 1)) * 10
    power = rng.normal(size=(17, 64)) * 4 + rng.normal(size=(17, 1)) * 10
    identity_checks = 0
    noninterference_checks = 0
    model_calls = []

    class Spy:
        def __init__(self, model):
            self.model = model
            self.n_beams = model.n_beams
            self.rank = model.rank
            self.relative = model.relative
            self.anchor = model.anchor

        def conditional(self, mask, observed):
            selected = [beam for beam in range(self.n_beams) if int(mask) & (1 << beam)]
            hidden = [beam for beam in range(self.n_beams) if not int(mask) & (1 << beam)]
            assert np.isfinite(observed[:, selected]).all()
            assert np.isnan(observed[:, hidden]).all()
            model_calls.append((int(mask), observed.shape))
            return self.model.conditional(mask, observed)

    for relative in (False, True):
        model = fit_gaussian(train, relative=relative, shrinkage=.1)
        spy = Spy(model)
        for initial_count in (1, 2, 63, 64):
            calls_before = len(model_calls)
            trace = batch_predictions(power, spy, initial_count)
            assert len(model_calls) - calls_before == int(initial_count < 64)
            assert all(isinstance(int(trace.initial_mask), int) for _ in (0,))
            for delta in (0., 1., 3., 6.):
                scores = batch_critical_scores(trace, delta)
                eligible = np.unique(scores[np.isfinite(scores) & (scores >= 0)])
                qs = [0., .5, 1., 2., np.inf]
                for q in eligible:
                    qs.extend([float(q), float(np.nextafter(q, np.inf))])
                    if q > 0:
                        qs.append(float(np.nextafter(q, -np.inf)))
                for q in qs:
                    result = evaluate_batch(trace, delta, q)
                    failed = result['regret_db'] > delta + VIOLATION_TOLERANCE
                    assert np.array_equal(failed, q <= scores)
                    assert all(int(mask).bit_count() == cost
                               for mask, cost in zip(result['queried_mask'], result['cost']))
                    assert all(int(mask) & (1 << int(chosen))
                               for mask, chosen in zip(result['queried_mask'], result['chosen']))
                    assert np.array_equal((result['query_order'] >= 0).sum(axis=1), result['cost'])
                    if np.isposinf(q):
                        assert (result['cost'] == 64).all()
                        assert (result['regret_db'] == 0).all()
                        assert all(int(mask) == (1 << 64) - 1 for mask in result['queried_mask'])
                    identity_checks += len(power)
            if initial_count < 64:
                changed = power.copy()
                changed[:, trace.hidden] += rng.normal(size=(len(power), len(trace.hidden))) * 100
                modified = batch_predictions(changed, spy, initial_count)
                assert np.array_equal(trace.initial_choice, modified.initial_choice)
                assert np.array_equal(trace.excess_mean, modified.excess_mean)
                assert np.array_equal(trace.excess_sd, modified.excess_sd)
                for q in (0., 1., np.inf):
                    before = evaluate_batch(trace, 3., q)
                    after = evaluate_batch(modified, 3., q)
                    assert np.array_equal(before['queried_mask'], after['queried_mask'])
                    assert np.array_equal(before['query_order'], after['query_order'])
                    assert np.array_equal(before['cost'], after['cost'])
                    noninterference_checks += len(power)

    # Known greedy solutions distinguish coverage, mean-regret and index ties.
    training = np.asarray([[10, 0, 7], [10, 0, 7], [0, 10, 7], [0, 10, 7]], float)
    assert train_greedy_coverage_rank(training, 3.).tolist() == [2, 0, 1]
    assert train_greedy_coverage_rank(training, 0.).tolist() == [0, 1, 2]
    training = np.asarray([[10, 9, 0], [9, 10, 0], [0, 9, 10]], float)
    assert train_greedy_coverage_rank(training, 0.).tolist() == [1, 0, 2]

    rank = np.arange(63, -1, -1)
    metadata = {'powers': power, 'row_id': np.arange(len(power)),
                'sequence_id': np.repeat(np.arange(6), 3)[:len(power)]}
    static = rank_trace(metadata, rank)
    for k in (1, 2, 17, 63, 64):
        result = fixed_budget_result(static, k, delta=3.)
        expected_best = power[:, rank[:k]].max(axis=1)
        assert np.array_equal(result['regret_db'], power.max(axis=1) - expected_best)
        assert all(int(mask) & (1 << 63) for mask in result['queried_mask'])
        assert np.array_equal(result['metadata']['sequence_id'], metadata['sequence_id'])

    capped = generate_paths(power[:5], fit_gaussian(train), max_adaptive_queries=3)
    assert capped.prefix_cost.tolist() == [1, 2, 3, 64]
    assert (fixed_budget_result(capped, 64)['cost'] == 64).all()
    assert (fixed_budget_result(capped, 64)['regret_db'] == 0).all()
    try:
        fixed_budget_result(capped, 4)
    except ValueError:
        pass
    else:
        raise AssertionError('Unavailable intermediate budget was accepted.')

    assert np.array_equal(group_max_scores([-np.inf, 0, 4, np.inf, 2], ['a', 'a', 'b', 'c', 'b']),
                          [0, 4, np.inf])
    assert rank_budget(np.arange(1, 22), .05, 64) == 21
    assert rank_budget(np.arange(1, 22), .01, 64) == 64
    assert rank_budget([1] * 6, .05, 64) == 64
    assert rank_budget([4] * 21, .05, 64) == 4
    # Whole-sequence inversion is exact for the batch policy too.
    ids = np.asarray([0] * 6 + [1] * 5 + [2] * 6)
    trace = batch_predictions(power, fit_gaussian(train), 2)
    grouped = group_max_scores(batch_critical_scores(trace, 3.), ids)
    for q in (0., 1., 2., np.inf):
        fail = evaluate_batch(trace, 3., q)['regret_db'] > 3. + VIOLATION_TOLERANCE
        assert np.array_equal(group_max_scores(fail.astype(float), ids).astype(bool), q <= grouped)

    return {
        'status': 'passed', 'data': 'generated synthetic arrays only',
        'complete_codebook_size': 64,
        'exact_failure_identity_record_checks': identity_checks,
        'unpaid_input_noninterference_record_checks': noninterference_checks,
        'greedy_known_order_checks': 3,
        'group_rank_checks': 4,
        'checks': ['linear-scale transformation not performed here',
                   'paid initial values only passed to conditional predictor',
                   'batch predictor called once or zero times for a full initial scan',
                   'inverse threshold ties and adjacent representable q values',
                   'bit 63 and full 64-bit mask without signed overflow',
                   'fixed-budget charged full fallback and invalid intermediate budget',
                   'sequence-any-failure critical-score inversion',
                   'exact-budget equality accepted without a spurious increment'],
    }


if __name__ == '__main__':
    result = run_checks()
    output = Path(__file__).with_name('EXTERNAL_COMPARATOR_CHECKS.json')
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
