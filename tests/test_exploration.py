import unittest

import pandas as pd

from src.exploration import daily_counts, hourly_counts, interarrival_days


class ExplorationTests(unittest.TestCase):
    def test_quiet_pages_and_half_open_window(self):
        start = pd.Timestamp("2023-01-01", tz="UTC")
        end = start + pd.Timedelta(days=1)
        edits = pd.DataFrame({"page_id": [1, 1], "timestamp": [start, end]})
        hours = hourly_counts(edits, [1, 2], start, end)
        self.assertEqual(len(hours), 48)
        self.assertEqual(daily_counts(hours)["count"].tolist(), [1, 0])

    def test_simultaneous_edits_retain_zero_gaps(self):
        edits = pd.DataFrame({
            "page_id": [1, 1, 2],
            "timestamp": pd.to_datetime(["2023-01-01"] * 3, utc=True),
            "revision_id": [1, 2, 3],
        })
        self.assertEqual(interarrival_days(edits).gap_days.tolist(), [0.0])
