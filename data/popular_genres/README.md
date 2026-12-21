# English Wikipedia popular-page revision panel

The panel targets 20 pages from each of eight genres. The manually defined candidate pools are recorded in `config/candidate_titles.txt`. These pools cover widely read pages in each genre, not an exhaustive classification of English Wikipedia.

Titles are resolved through the Action API, and aliases that resolve to a page already in the pool are excluded. Eligible pages have all 12 months of 2024 human pageview data for their resolved title across all access methods, plus a publicly visible revision before January 1, 2022 UTC. Counts are for the resolved title and do not include views of its redirects. The rank uses total 2024 views, with alphabetical ties. The full ranking records exclusions and the selected titles.

The revision window includes January 1, 2022 UTC and excludes December 1, 2026 UTC. Each row records a public revision ID and its UTC timestamp. The manifest includes every completed article and its count, including successful empty histories. Deleted or otherwise inaccessible revisions are outside the public API dataset.

| Period | Intended use |
| --- | --- |
| Jan 2022 through Dec 2024 | Training |
| Jan through Dec 2025 | Validation |
| Jan through Nov 2026 | Final test |

From the repository root, expose your public Wikimedia contact as `WIKI_CONTACT`, then run:

```sh
python3 -m src.popular_collection
```

The command preserves successful response pages and can be restarted after an interruption. For verification after the live run:

```sh
python3 -m src.popular_collection --offline
```

The resulting files are `config/ranking_2024.csv`, `config/articles.csv`, `data/processed/revisions.csv`, and `data/processed/manifest.csv`. Raw selection responses and revision responses are cached separately in `data/raw_selection` and `data/raw`.
