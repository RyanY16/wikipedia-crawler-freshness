import unittest

import numpy as np

from src.paper_simulation import benchmark_visits, simulate_revisions
from src.scheduling import optimal_frequencies


class PaperSimulationTests(unittest.TestCase):
    def test_published_example_5_4(self):
        found = optimal_frequencies(np.arange(1, 6), 5)
        np.testing.assert_array_equal(found.round(2), [1.15, 1.36, 1.35, 1.14, 0.00])

    def test_simulation_zero_rate_and_shared_slots(self):
        rates = np.array([[0.0, 1.0], [0.0, 2.0]])
        events = simulate_revisions(rates, 7, np.random.default_rng(42))
        self.assertEqual(len(events[0]), 0)
        self.assertTrue(np.all((events[1] >= 0) & (events[1] < 14)))
        a = benchmark_visits("Uniform", np.array([0.1, 0.2]), rates, 7, 14, 11)
        b = benchmark_visits("Seasonal NHPP", np.array([0.1, 0.2]), rates, 7, 14, 11)
        self.assertEqual(len(a), 11)
        self.assertEqual([time for time, _ in a], [time for time, _ in b])
