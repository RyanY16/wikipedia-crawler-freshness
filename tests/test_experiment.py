import unittest

import numpy as np

from src.backtest import RevisionObserver, schedule, score_replay
from src.estimation import poisson_scores, rolling_rates
from src.scheduling import (
    annual_schedule, freshness, marginal, optimal_frequencies, round_frequencies,
    schedule_daily_rates,
)


class ExperimentTests(unittest.TestCase):
    def test_stationary_optimum_and_boundaries(self):
        np.testing.assert_allclose(freshness([0, 0, 1, 1], [0, 1, 0, 1]), [1, 1, 0, 1 - np.exp(-1)])
        rates = np.array([0.0, 0.5, 1.0, 4.0])
        f = optimal_frequencies(rates, 5)
        self.assertAlmostEqual(f.sum(), 5)
        self.assertEqual(f[0], 0)
        m = np.array([marginal(r, x) for r, x in zip(rates[1:], f[1:])])
        np.testing.assert_allclose(m[f[1:] > 0], m[f[1:] > 0][0], atol=1e-10)
        self.assertTrue(np.all(m[f[1:] == 0] <= m[f[1:] > 0][0] + 1e-10))
        self.assertGreaterEqual(freshness(rates, f).sum(), freshness(rates, 1.25).sum())

    def test_forecasts_precede_observations(self):
        predictions = rolling_rates(np.array([1.0]), np.array([[5], [0]]), 1, 0.01)
        np.testing.assert_allclose(predictions[:, 0], [1, 3])
        np.testing.assert_array_equal(poisson_scores([0, 1], [0, 0]), [0, -np.inf])

    def test_replay_and_metadata_at_crawl(self):
        events = [np.array([0.25, 0.5, 0.75])]
        score = score_replay(events, [(0.5, 0)], 1).iloc[0]
        self.assertAlmostEqual(score.freshness, 0.5)
        self.assertAlmostEqual(score.age_days, 0.0625)
        observer = RevisionObserver(events)
        self.assertEqual(observer.crawl(0, 0.5), (2, 0.5))
        self.assertEqual(observer.crawl(0, 0.6)[0], 0)
        self.assertEqual(score_replay([np.array([0.0])], [], 1).iloc[0].freshness, 0)

    def test_shared_slots_and_no_future_dependence(self):
        rates = np.array([0.6, 1.1])
        weekday = np.tile(rates, (7, 1))
        budget = 3
        schedules = []
        for events in ([np.array([]), np.array([])], [np.array([1.1]), np.array([1.2])]):
            schedules.append(schedule("Adaptive Poisson", rates, weekday, [0, 1, 2], budget,
                                      RevisionObserver(events), half_life=1, floor=0.01))
        self.assertEqual(schedules[0][:6], schedules[1][:6])
        uniform = schedule("Uniform", rates, weekday, [0, 1, 2], budget)
        self.assertEqual(len(uniform), 9)
        self.assertEqual([t for t, _ in uniform], [t for t, _ in schedules[0]])

    def test_fractional_allocation_carries_across_days(self):
        rates = np.array([0.1, 0.2, 0.7])
        balance = np.zeros(3)
        counts = [round_frequencies(rates, 1, day, balance) for day in range(10)]
        np.testing.assert_array_equal(np.sum(counts, axis=0), [1, 2, 7])
        np.testing.assert_allclose(balance, 0, atol=1e-12)

    def test_annual_scheduler_moves_budget_between_days(self):
        rates = np.array([[0.01, 0.01], [1.0, 1.0], [0.01, 0.01], [1.0, 1.0]])
        visits, daily = annual_schedule(rates, 8)
        self.assertEqual(len(visits), 8)
        self.assertEqual(daily.sum(), 8)
        self.assertGreater(daily[1::2].sum(), daily[::2].sum())
        self.assertTrue(all(0 <= time < len(rates) for time, _ in visits))

    def test_daily_calendar_rates_keep_common_slots(self):
        rates = np.array([[0.1, 3.0], [3.0, 0.1], [0.1, 3.0]])
        visits = schedule_daily_rates(rates, 2)
        self.assertEqual([time for time, _ in visits], [0.25, 0.75, 1.25, 1.75, 2.25, 2.75])
