# Wikipedia crawler freshness experiment

This project compares constant-rate and calendar-dependent Poisson forecasts for scheduling page refreshes. It replays public Wikipedia revision timestamps and measures the fraction of time a crawler's stored copies are current.

## Setup

Use Python 3.12 and install the dependencies in `requirements.txt`. Open the notebooks in a Jupyter-compatible editor with the Python environment selected.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For a live collection, set `WIKI_CONTACT` to your public email address or contact URL. It is sent in the Wikimedia API User-Agent. Raw response caches are included to make the collected panel reproducible offline.

## Main experiment

- `data/pattern_panel_40/config/pages.csv` lists the 40 pages in each of the weekly, within-month, annual and no-supported-seasonality groups.
- `data/pattern_panel_40/data/processed/revisions.csv` contains public revision IDs and UTC timestamps from January 2022 through November 2026.
- `notebooks/14_expanded_pattern_panel.ipynb` compares policies on the balanced panel at two whole-period budgets.
- `notebooks/15_lower_crawl_budgets.ipynb` compares four lower budgets.
- `notebooks/16_selected_budget.ipynb` reproduces the 4,400-check example in `seasonal-crawl-report/main.tex`.
- `data/pattern_panel_40/README.md` explains recruitment, screening, and cache dependencies.

The page groups were selected using validation data from 2024 and 2025. The held-out replay covers January through November 2026. Each policy in a group gets the same total budget, and the forecast-driven policies use the same greedy scheduler on a six-hour grid. The chosen 4,400-check example was selected after inspecting results across budgets. The groups are deliberately enriched for seasonal behavior and do not represent the prevalence of seasonality across Wikipedia.

Earlier notebooks and datasets record the incremental pilot, paper benchmark, and original experiments. The collection scripts use public Wikimedia APIs, cache successful responses, and can resume after interruption. Verify the expanded panel offline with:

```sh
python -m src.expand_pattern_panel --offline
```

Raw responses are cached in this panel and the two earlier panels, so keep those datasets together for offline verification. Revision histories describe publicly accessible revisions and can be affected by later changes to Wikimedia's available records.
