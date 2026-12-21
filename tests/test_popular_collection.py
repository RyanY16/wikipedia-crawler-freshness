import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from src.popular_collection import START, rank_and_select


class PopularCollectionTests(unittest.TestCase):
    @patch("src.popular_collection.cached_get")
    def test_ranks_canonical_human_views_and_excludes_new_pages(self, fetch):
        def response(session, url, params, raw, offline):
            if "pageviews" in url:
                article = url.split("/")[-4]
                views = {"Newest": 500, "Popular": 100, "Niche": 10}[article]
                return {"items": [{"views": views} for _ in range(12)]}
            if "prop" in params:
                return {"query": {"pages": [{"revisions": [] if params["titles"] == "Newest"
                                             else [{"timestamp": "2021-12-31T00:00:00Z"}]}]}}
            return {"query": {
                "redirects": [{"from": "Popular alias", "to": "Popular"}],
                "pages": [{"title": title, "pageid": i, "ns": 0}
                          for i, title in enumerate(["Newest", "Popular", "Niche"], 1)],
            }}

        fetch.side_effect = response
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config"
            config.mkdir()
            (config / "candidate_titles.txt").write_text(
                "[sports]\nNewest\nPopular alias\nPopular\nNiche\n"
            )
            rank_and_select(root, "", offline=True, limit=1)
            result = pd.read_csv(config / "ranking_2024.csv")
            selected = result.loc[result.selected].iloc[0]
            self.assertEqual(selected.article, "Popular")
            self.assertEqual(selected.views_2024, 1200)
            self.assertLess(selected.prewindow_revision_timestamp, START)
            self.assertIn("no_prewindow_revision", set(result.status))
            self.assertIn("duplicate_page", set(result.status))
