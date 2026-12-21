import unittest

import numpy as np

from src.seasonal_timing import expected_freshness, greedy_visits, grid_survival


class SeasonalTimingTests(unittest.TestCase):
    def test_constant_rate_matches_periodic_freshness(self):
        hazards, integrals = grid_survival(np.ones((4, 1)), 4)
        value = expected_freshness(hazards, integrals, [(1, 0), (2, 0), (3, 0)], 4)
        self.assertAlmostEqual(value, 1 - np.exp(-1))

    def test_insertion_gain_matches_expected_integral(self):
        hazards, integrals = grid_survival(np.array([[0.0, 0.4], [2.0, 0.2], [0.1, 0.3]]), 4)
        visits, gains = greedy_visits(hazards, integrals, 8, 4)
        self.assertEqual(len(set(visits)), 8)
        self.assertTrue(np.all(np.diff(gains) <= 1e-12))
        old = expected_freshness(hazards, integrals, [], 4)
        new = expected_freshness(hazards, integrals, visits, 4)
        self.assertAlmostEqual(new - old, gains.sum() / 6)
