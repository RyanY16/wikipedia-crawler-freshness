"""Build comparable cohorts selected by pretest seasonality, independent of genre."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import linear_sum_assignment

from src.calendar_models import pick_model, validation_evidence
from src.collection import API, atomic_write, collect_article, fetch_page, COLUMNS
from src.popular_collection import cached_get, resolve_titles

START = "2022-01-01T00:00:00Z"
SPLIT = "2026-01-01T00:00:00Z"
END = "2026-12-01T00:00:00Z"
PENALTY = 4.0
THRESHOLD = 0.005
TARGET_PER_GROUP = 15
PATTERNS = {
    (): "No supported seasonality",
    ("weekly",): "Weekly",
    ("within_month",): "Within-month",
    ("annual_smooth",): "Annual",
    ("annual_blocks",): "Annual",
}
ORDER = ["Weekly", "Within-month", "Annual", "No supported seasonality"]


def legacy_candidates(root):
    ranking = pd.read_csv(root / "config/ranking_2024.csv")
    complete = set()
    for path in (root / "data/raw").glob("*.json"):
        body = json.loads(path.read_bytes())["response"]
        if "continue" not in body:
            complete.update(page["pageid"] for page in body["query"]["pages"])
    return ranking.loc[ranking.page_id.isin(complete), ["article", "page_id"]].reset_index(drop=True)


def candidate_count_history(root, legacy_root, session, contact, offline):
    """Collect only pretest edits for ranking and carry unresolved titles into an audit."""
    def resolve(url, params):
        return cached_get(session, url, params, root / "data/raw_selection", offline)

    def revisions(title, cache, end, cached_only):
        return collect_article(title, "candidate", START, end,
                               lambda params: fetch_page(session, params, cache, contact, cached_only))

    records, audit, history = [], [], []
    legacy = legacy_candidates(legacy_root)
    for page in legacy.itertuples():
        rows, _ = revisions(page.article, legacy_root / "data/raw", END, True)
        records.append((page.article, int(page.page_id), "Popular-page cache"))
        history.append([row[-1] for row in rows if row[-1] < SPLIT])
    print(f"Loaded {len(legacy)} cached pages for pretest screening.", flush=True)

    titles = [s.strip() for s in (root / "config/targeted_candidates.txt").read_text().splitlines() if s.strip()]
    resolved = resolve_titles([(title, "candidate") for title in titles], resolve)
    seen = set(legacy.page_id)
    for number, title in enumerate(titles, 1):
        if title not in resolved:
            audit.append((title, "", "Unresolved"))
            continue
        canonical, page_id = resolved[title]
        if page_id in seen:
            audit.append((title, canonical, "Already in pool"))
            continue
        seen.add(page_id)
        anchor = resolve(API, dict(action="query", prop="revisions", titles=canonical,
                                  rvstart=START, rvdir="older", rvlimit=1, rvprop="timestamp",
                                  format="json", formatversion=2, maxlag=5))
        page, = anchor["query"]["pages"]
        versions = page.get("revisions", [])
        if not versions or versions[0]["timestamp"] >= START:
            audit.append((title, canonical, "No pre-window revision"))
            continue
        rows, _ = revisions(canonical, root / "data/raw_pretest", SPLIT, offline)
        records.append((canonical, page_id, "Targeted calendar candidates"))
        history.append([row[-1] for row in rows])
        audit.append((title, canonical, "Screened"))
        if number % 10 == 0:
            print(f"Processed {number}/{len(titles)} targeted titles.", flush=True)

    audited = pd.DataFrame(audit, columns=["requested_title", "article", "status"])
    atomic_write(root / "config/targeted_audit.csv", audited.to_csv(index=False).encode())
    return records, history


def screen_candidates(records, history):
    days = pd.date_range(START, SPLIT, freq="D", inclusive="left")
    dates = days.year.to_numpy()
    folds = [(dates < 2024, dates == 2024), (dates < 2025, dates == 2025)]
    counts = np.zeros((len(days), len(records)), dtype=int)
    for i, stamps in enumerate(history):
        edits = pd.to_datetime(stamps, utc=True)
        positions = ((edits - days[0]) / pd.Timedelta(days=1)).to_numpy(dtype=int)
        counts[:, i] = np.bincount(positions, minlength=len(days))
    scores = validation_evidence(days, counts, folds, PENALTY)
    results = pd.DataFrame(records, columns=["article", "page_id", "source"])
    results["pretest_edits_per_day"] = counts.mean(axis=0)
    models = [pick_model(scores, i, THRESHOLD) for i in range(len(results))]
    results["selected_model"] = [" + ".join(model) if model else "trend_only" for model in models]
    results["pattern"] = [PATTERNS.get(model, "Combined excluded") for model in models]
    for year_index, year in enumerate((2024, 2025)):
        results[f"gain_{year}"] = [scores[model][year_index, i] - scores[()][year_index, i]
                                   for i, model in enumerate(models)]
    return results


def select_panel(screen, target):
    """Balance to the smallest eligible cohort and match annual/control on edit rate."""
    counts = screen.pattern.value_counts().reindex(ORDER, fill_value=0)
    size = min(target, int(counts.min()))
    if size == 0:
        raise ValueError("At least one pattern group has no eligible pages.")
    chosen = []
    for group in ORDER[:2]:
        candidates = screen.loc[screen.pattern.eq(group)].copy()
        candidates["minimum_gain"] = candidates[["gain_2024", "gain_2025"]].min(axis=1)
        chosen.append(candidates.sort_values(["minimum_gain", "article"], ascending=[False, True])
                      .head(size).index.to_numpy())
    # Use the average of corresponding log rates in the two scarcer groups as a matching target.
    def log_rates(rows):
        return np.sort(np.log1p(rows.pretest_edits_per_day.to_numpy()))
    targets = (log_rates(screen.loc[chosen[0]]) + log_rates(screen.loc[chosen[1]])) / 2
    for group in ORDER[2:]:
        candidates = screen.loc[screen.pattern.eq(group)].sort_values("article")
        distance = np.abs(targets[:, None] - np.log1p(candidates.pretest_edits_per_day.to_numpy()))
        _, cols = linear_sum_assignment(distance)
        chosen.append(candidates.iloc[cols].index.to_numpy())
    return screen.loc[np.concatenate(chosen)].reset_index(drop=True), counts


def run(root, legacy, contact, offline, target):
    if not offline and not contact.strip():
        raise ValueError("Set WIKI_CONTACT for Wikimedia access.")
    with requests.Session() as session:
        session.headers["User-Agent"] = f"IndexFreshnessStudy/0.1 ({contact})"
        records, history = candidate_count_history(root, legacy, session, contact, offline)
        screen = screen_candidates(records, history)
        panel, counts = select_panel(screen, target)
        print("Eligible candidates by group:", counts.to_dict(), flush=True)
        screen["selected"] = screen.page_id.isin(panel.page_id)
        atomic_write(root / "config/screening.csv", screen.to_csv(index=False).encode())
        atomic_write(root / "config/pages.csv", panel.to_csv(index=False).encode())
        revs, manifests = [], []
        for page in panel.itertuples():
            def fetch(params):
                cache = legacy / "data/raw" if page.source == "Popular-page cache" else root / "data/raw_test"
                return fetch_page(session, params, cache, contact, offline or page.source == "Popular-page cache")
            if page.source == "Popular-page cache":
                rows, record = collect_article(page.article, page.pattern, START, END, fetch)
            else:
                train, _ = collect_article(
                    page.article, page.pattern, START, SPLIT,
                    lambda params: fetch_page(session, params, root / "data/raw_pretest", contact, True),
                )
                test, record = collect_article(page.article, page.pattern, SPLIT, END, fetch)
                rows = train + test
                record.update(start_utc=START, revision_count=len(rows))
            if record["page_id"] != page.page_id:
                raise RuntimeError(f"Page identity changed: {page.article}")
            revs.extend(rows)
            manifests.append(record)
    frame = pd.DataFrame(revs, columns=COLUMNS).rename(columns={"category": "pattern"})
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame = frame.sort_values(["timestamp", "revision_id"])
    manifest = (pd.DataFrame(manifests).rename(columns={"category": "pattern"})
                .merge(panel[["page_id", "source", "selected_model"]], on="page_id", validate="one_to_one"))
    assert frame.revision_id.is_unique and manifest.page_id.is_unique
    assert len(frame) == manifest.revision_count.sum()
    assert frame.timestamp.between(pd.Timestamp(START), pd.Timestamp(END), inclusive="left").all()
    atomic_write(root / "data/processed/revisions.csv", frame.to_csv(index=False).encode())
    atomic_write(root / "data/processed/manifest.csv", manifest.to_csv(index=False).encode())
    print(manifest.groupby("pattern").revision_count.agg(pages="size", revisions="sum").to_string())
    print(f"Total: {len(manifest)} pages, {len(frame):,} revisions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--target", type=int, default=TARGET_PER_GROUP)
    options = parser.parse_args()
    if options.target < 1:
        parser.error("--target must be positive")
    run(Path("data/pattern_panel"), Path("data/popular_genres"),
        os.environ.get("WIKI_CONTACT", ""), options.offline, options.target)
