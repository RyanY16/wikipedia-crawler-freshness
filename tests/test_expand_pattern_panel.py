import unittest
from unittest.mock import Mock

from src.expand_pattern_panel import DAYS, daily_metrics


class ExpandedPatternPanelTests(unittest.TestCase):
    def test_sparse_counts_are_aligned_to_full_pretest_window(self):
        fetch = Mock(return_value={"items": [{"results": [
            {"timestamp": "2022-01-03T00:00:00.000Z", "edits": 4},
            {"timestamp": "2025-12-31T00:00:00.000Z", "edits": 9},
        ]}]})
        counts = daily_metrics(fetch, "Article title")
        self.assertEqual(len(counts), len(DAYS))
        self.assertEqual(counts[:4].tolist(), [0, 0, 4, 0])
        self.assertEqual(counts[-1], 9)
        self.assertEqual(counts.sum(), 13)
        self.assertIn("Article_title", fetch.call_args.args[0])
