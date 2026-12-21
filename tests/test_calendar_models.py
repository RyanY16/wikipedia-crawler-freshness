import unittest

import numpy as np
import pandas as pd

from src.calendar_models import CANDIDATES, features, fit_poisson, pick_model


class CalendarModelTests(unittest.TestCase):
    def test_month_end_uses_calendar_length(self):
        dates = pd.to_datetime(['2024-02-01', '2024-02-22', '2024-02-23', '2024-02-29'], utc=True)
        np.testing.assert_array_equal(features(dates)["within_month"].argmax(axis=1), [0, 1, 2, 2])

    def test_requires_gain_in_both_validation_years(self):
        scores = {key: np.zeros((2, 1)) for key in CANDIDATES}
        scores[("weekly",)] = np.array([[0.2], [-0.1]])
        scores[("annual_smooth",)] = np.array([[0.02], [0.03]])
        scores[("weekly", "annual_smooth")] = np.array([[0.01], [0.1]])
        self.assertEqual(pick_model(scores, 0, 0.005), ("annual_smooth",))

    def test_poisson_fit_recovers_constant_mean(self):
        x = np.column_stack([np.ones(3), [-1, 0, 1]])
        coef = fit_poisson(x, np.array([2, 2, 2]), 1.0)
        np.testing.assert_allclose(np.exp(x @ coef), [2, 2, 2], atol=1e-6)
