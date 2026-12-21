import unittest

import pandas as pd

from src.build_pattern_panel import ORDER, select_panel


class PatternPanelTests(unittest.TestCase):
    def test_balances_groups_excludes_combined_and_matches_counts(self):
        screen = pd.DataFrame([
            ("Weekly", "w1", 1.0, 0.1, 0.1),
            ("Weekly", "w2", 2.0, 0.01, 0.01),
            ("Within-month", "m", 1.0, 0.1, 0.1),
            ("Annual", "a", 1.0, 0.1, 0.1),
            ("No supported seasonality", "near", 1.1, 0.0, 0.0),
            ("No supported seasonality", "far", 10.0, 0.0, 0.0),
            ("Combined excluded", "combined", 1.0, 3.0, 3.0),
        ], columns=["pattern", "article", "pretest_edits_per_day", "gain_2024", "gain_2025"])
        panel, _ = select_panel(screen, target=15)
        self.assertEqual(panel.pattern.tolist(), ORDER)
        self.assertEqual(panel.article.tolist(), ["w1", "m", "a", "near"])
