import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from src.collection import collect_article, fetch_page

START = "2023-01-01T00:00:00Z"
END = "2026-01-01T00:00:00Z"


def page(revs):
    return {"query": {"pages": [{"pageid": 1, "title": "Linux", "revisions": revs}]}}


class CollectionTests(unittest.TestCase):
    def test_pagination_and_boundaries(self):
        first = page([{"timestamp": START, "revid": 1}])
        first["continue"] = {"continue": "||", "rvcontinue": "next"}
        fetch = Mock(side_effect=[first, page([{"timestamp": END, "revid": 2}])])
        rows, record = collect_article("Linux", "technology", START, END, fetch)
        self.assertEqual([r[3] for r in rows], [1])
        self.assertEqual(record["revision_count"], 1)
        self.assertEqual(fetch.call_args.args[0]["rvcontinue"], "next")

    def test_empty_page(self):
        rows, record = collect_article("Linux", "technology", START, END, lambda _: page([]))
        self.assertEqual(rows, [])
        self.assertEqual(record["status"], "complete")

    def test_missing_page(self):
        with self.assertRaises(ValueError):
            collect_article("Missing", "test", START, END,
                            lambda _: {"query": {"pages": [{"missing": True}]}})

    @patch("src.collection.time.sleep")
    def test_offline_cache(self, sleep):
        with TemporaryDirectory() as directory:
            session = Mock()
            response = session.get.return_value
            response.status_code = 200
            response.json.return_value = page([])
            args = (session, {"titles": "Linux"}, Path(directory))
            live = fetch_page(*args, "fixture@example.org", False)
            self.assertEqual(fetch_page(*args, "", True), live)
            session.get.assert_called_once()

    @patch("src.collection.time.sleep")
    @patch("src.collection.requests.Session")
    def test_collect_and_rebuild_dataset_from_cache(self, session_factory, sleep):
        import pandas as pd
        from src.collection import collect

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            (root / "config/articles.csv").write_text("article,category\nLinux,technology\nPi,mathematics\n")
            quiet = {"query": {"pages": [{"pageid": 2, "title": "Pi"}]}}
            response = session_factory.return_value.__enter__.return_value.get.return_value
            response.status_code = 200
            response.json.side_effect = [page([{"timestamp": START, "revid": 42}]), quiet]
            live, summary = collect(root, START, END, "fixture@example.org")
            offline, replay_summary = collect(root, START, END, offline=True)
            pd.testing.assert_frame_equal(live, offline)
            pd.testing.assert_frame_equal(summary, replay_summary)
            self.assertEqual(summary.revision_count.tolist(), [1, 0])
            exported = pd.read_csv(root / "data/processed/revisions.csv")
            self.assertEqual(exported.revision_id.tolist(), [42])
