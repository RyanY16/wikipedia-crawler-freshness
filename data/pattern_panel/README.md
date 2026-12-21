# Wikipedia seasonality panel

The panel targets 15 pages per group, balanced to the smallest eligible group. The four groups are weekly, within-month, annual, and no supported seasonality. Genre is not a selection rule.

The starting pool is drawn from complete public revision histories already cached for the popular-page study. `config/targeted_candidates.txt` adds calendar-motivated pages such as regular chart, ranking, release, and award pages. The targeted pool is intentionally selected and does not estimate how common seasonality is across Wikipedia.

Screening uses 2022–2023 to forecast 2024 and 2022–2024 to forecast 2025. A calendar model must improve on the trend-only baseline and on removing each component in both years, with a mean gain of at least 0.005 nats per day. The weekly and within-month selections prioritize the smaller of the two yearly gains. Annual and control pages are matched to the edit-rate distribution of those groups using pretest edit rates. Combined patterns are excluded. Calendar labels and membership are fixed before assembling the 2026 replay.

The revision window is January 2022 through November 2026 UTC. The test period is January–November 2026. Times and IDs represent publicly available revisions.

- `config/pages.csv` records the selected pages and their validation scores.
- `config/screening.csv` records the full screen and selected status.
- `config/targeted_audit.csv` records title resolution and other eligibility exclusions.
- `data/processed/revisions.csv` contains the event histories.
- `data/processed/manifest.csv` records the collection coverage and revision totals.
- `data/results/` contains the equal-budget, flexible-time crawl replay.

Run from the workspace root with `WIKI_CONTACT` set for live Wikimedia requests:

```sh
python3 -m src.build_pattern_panel
```

Run `python3 -m src.build_pattern_panel --offline` to reproduce the panel from both the new and existing caches.
