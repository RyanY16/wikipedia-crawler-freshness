# Expanded Wikipedia seasonality panel

The target is 40 English Wikipedia pages in each of four groups: weekly, within-month, annual, and no supported seasonality. The earlier 44-page panel is preserved. There are no genre quotas, and combined calendar-pattern pages are outside the comparison.

The verified candidate pool starts with the pretest screening results from the earlier pattern panel. Recruitment adds previously unexamined popular pages and reproducibly sampled members of the categories in `config/recruitment_categories.txt`. The recruitment order is frozen using a seeded shuffle within categories and then interleaved across categories. Daily Wikimedia edit counts are used as a quick pretest screen from January 2022 through December 2025. A new page can qualify only after its pattern is independently verified using actual revision timestamps and its existence before January 2022 is confirmed.

The calendar comparison uses the same trend baseline, penalty, validation years, and thresholds as the initial panel. Final membership uses pretest data alone. Annual and control samples are matched to the two scarcer groups on historical edit rates. The benchmarks use the smaller of the requested target and the eligible count in the scarcest group.

The files in `config/` contain the recruitment order, screening audit, verified candidates, and selected page list. The files in `data/processed/` contain full public revision histories through November 2026 UTC. The main replay gives each model the same whole-period budget within a group, with no daily quota.

To collect using the same rules, set `WIKI_CONTACT` and run from the workspace root:

```sh
python3 -m src.expand_pattern_panel
```

After successful collection, `python3 -m src.expand_pattern_panel --offline` verifies the same recruitment and collection using cached responses from this panel and the two earlier panels. This dataset is intentionally enriched by edit pattern.
