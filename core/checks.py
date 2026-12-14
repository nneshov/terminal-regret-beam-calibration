import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'vienna'), str(ROOT / 'deepsense')]

from benchmark import primitives as v
import calibration as c
import generalized_replay as g
import external_comparators as e
from online_policy import select_online
from batch_baseline import run_self_checks


class Checks(unittest.TestCase):
    def test_paid_queries(self):
        rng = np.random.default_rng(20261127)
        train = rng.normal(size=(120, 8)) * 4 + rng.normal(size=(120, 1)) * 10
        test = rng.normal(size=(12, 8)) * 4 + rng.normal(size=(12, 1)) * 10
        model = v.fit_gaussian(train, relative=True, shrinkage=.1)
        path = v.generate_paths(test, model, 'ucb', 1., 0.)
        result = v.evaluate_paths(path, 3., 1.5)
        for i, row in enumerate(test):
            paid = []
            def query(j):
                self.assertNotIn(j, paid)
                paid.append(j)
                return row[j]
            online = select_online(model, query, q_stop=1.5, delta=3.)
            self.assertEqual(online['cost'], len(paid))
            self.assertEqual(online['chosen'], result['chosen'][i])
            self.assertEqual(online['cost'], result['cost'][i])
            self.assertIn(online['chosen'], paid)

    def test_offset_and_scores(self):
        rng = np.random.default_rng(20261127)
        for beams in (6, 8, 64):
            train = rng.normal(size=(120, beams)) * 3
            test = rng.normal(size=(13, beams)) * 3
            model = g.fit_gaussian(train, relative=True, shrinkage=.1)
            path = g.generate_paths(test, model, max_adaptive_queries=min(beams, 16))
            shifted = g.generate_paths(test + np.arange(len(test))[:, None] * 10, model, max_adaptive_queries=min(beams, 16))
            np.testing.assert_array_equal(path.query_order, shifted.query_order)
            score = g.critical_scores(path, 3.)
            for q in (0., .5, 1.5, 3., np.inf):
                a = g.evaluate_paths(path, 3., q)
                b = g.evaluate_paths(shifted, 3., q)
                np.testing.assert_array_equal(a['cost'], b['cost'])
                np.testing.assert_allclose(a['regret_db'], b['regret_db'], rtol=0, atol=1e-9)
                np.testing.assert_array_equal(a['regret_db'] > 3. + 1e-7, q <= score)
                self.assertTrue(all(int(mask).bit_count() == cost for mask, cost in zip(a['queried_mask'], a['cost'])))
            full = g.evaluate_paths(path, 3., np.inf)
            self.assertTrue(np.all(full['cost'] == beams))
            self.assertTrue(np.all(full['regret_db'] == 0))

    def test_sequence_rank(self):
        scores = np.array([1., 4., 2., 3., 5.])
        ids = np.array([7, 7, 9, 9, 11])
        np.testing.assert_array_equal(e.group_max_scores(scores, ids), [4., 3., 5.])
        self.assertTrue(np.isposinf(g.rank_threshold(np.arange(6), .05)))
        self.assertTrue(np.isfinite(g.rank_threshold(np.arange(21), .05)))
        with self.assertRaises(ValueError):
            e.group_max_scores(np.array([np.nan]), np.array([1]))

    def test_masked_batch(self):
        self.assertTrue(run_self_checks()['passed'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
