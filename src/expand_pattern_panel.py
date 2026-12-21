"""Expand to 40 pages per pattern using daily edit metrics to recruit candidates."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

from src.build_pattern_panel import (
    START, SPLIT, END, ORDER, PATTERNS, PENALTY, THRESHOLD, screen_candidates, select_panel,
)
from src.calendar_models import pick_model, validation_evidence
from src.collection import API, COLUMNS, atomic_write, collect_article, fetch_page
from src.popular_collection import cached_get, resolve_titles

EDIT_COUNTS = "https://wikimedia.org/api/rest_v1/metrics/edits/per-page"
ADDITIONS = {"Weekly", "Within-month"}
BATCH = 80
DAYS = pd.date_range(START, SPLIT, freq="D", inclusive="left")
YEARS = DAYS.year.to_numpy()
FOLDS = [(YEARS < 2024, YEARS == 2024), (YEARS < 2025, YEARS == 2025)]


def action_pages(fetch, params, key, max_batches):
    entries = []
    for _ in range(max_batches):
        body = fetch(API, params)
        entries.extend(body["query"].get(key, []))
        if "continue" not in body:
            break
        params = {**params, **body["continue"]}
    return entries


def discover(root, popular, seed, fetch):
    """Record a deterministic, diverse candidate order before seeing edit counts."""
    seen = set(seed.article)
    order = []

    def add(titles, origin):
        for title in titles:
            if title not in seen:
                seen.add(title)
                order.append((title, origin))

    ranking = pd.read_csv(popular / "config/ranking_2024.csv")
    remaining = ranking.loc[ranking.article.notna()].sort_values("views_2024", ascending=False)
    add(remaining.article, "Popular candidates")
    rng = np.random.default_rng(2603)
    categories = root / "config/recruitment_categories.txt"
    samples = []
    for category in categories.read_text().splitlines():
        if not category:
            continue
        params = dict(action="query", list="categorymembers", cmtitle=f"Category:{category}",
                      cmnamespace=0, cmlimit=200, formatversion=2, format="json", maxlag=5)
        choices = action_pages(fetch, params, "categorymembers", 2)
        titles = sorted({page["title"] for page in choices})
        if titles:
            samples.append((category, list(rng.permutation(titles)[:55])))
    # Interleave category entries to avoid exhausting a single topic first.
    for i in range(max((len(titles) for _, titles in samples), default=0)):
        for category, titles in samples:
            if i < len(titles):
                add([titles[i]], category)
    result = pd.DataFrame(order, columns=["requested_title", "recruitment_source"])
    atomic_write(root / "config/recruitment_order.csv", result.to_csv(index=False).encode())
    return result


def daily_metrics(fetch, title):
    slug = quote(title.replace(" ", "_"), safe="")
    url = f"{EDIT_COUNTS}/en.wikipedia.org/{slug}/all-editor-types/daily/20220101/20251231"
    body = fetch(url, None)
    items = body["items"]
    if not items or not items[0]["results"]:
        return np.zeros(len(DAYS), dtype=int)
    series = items[0]["results"]
    times = pd.to_datetime([day["timestamp"] for day in series], utc=True)
    counts = pd.Series([day["edits"] for day in series], index=times)
    return counts.reindex(DAYS, fill_value=0).to_numpy(dtype=int)


def counts_by_group(screen):
    return screen.pattern.value_counts().reindex(ORDER, fill_value=0)


def search(root, popular, prior, seed, session, contact, offline, target, candidate_cap):
    def fetch(url, params):
        return cached_get(session, url, params, root / "data/raw_discovery", offline)

    candidates = discover(root, popular, seed, fetch)
    updated = seed.copy()
    audit = []
    verified_frames = []
    seen = set(seed.page_id)
    candidates = candidates.head(candidate_cap)
    print(f"Starting verified pool: {counts_by_group(seed).to_dict()}", flush=True)
    print(f"Screening up to {len(candidates)} of {len(pd.read_csv(root/'config/recruitment_order.csv'))} new candidates.", flush=True)
    for offset in range(0, len(candidates), BATCH):
        batch = candidates.iloc[offset:offset + BATCH]
        resolved = resolve_titles([(title, "") for title in batch.requested_title], fetch)
        records, counts = [], []
        for row in batch.itertuples():
            if row.requested_title not in resolved:
                audit.append((row.requested_title, None, None, row.recruitment_source, "", "Unresolved"))
                continue
            title, page_id = resolved[row.requested_title]
            if page_id in seen:
                audit.append((row.requested_title, title, page_id, row.recruitment_source, "", "Previously screened"))
                continue
            seen.add(page_id)
            values = daily_metrics(fetch, title)
            counts.append(values)
            records.append((row.requested_title, title, page_id, row.recruitment_source))
        if records:
            metric_scores = validation_evidence(DAYS, np.column_stack(counts), FOLDS, PENALTY)
        for i, record in enumerate(records):
            _, title, page_id, source = record
            model = pick_model(metric_scores, i, THRESHOLD)
            pattern = PATTERNS.get(model, "Combined excluded")
            status = "Daily edit-count screen only"
            if pattern in ADDITIONS and counts_by_group(updated)[pattern] < target:
                anchor = fetch(API, dict(action="query", prop="revisions", titles=title,
                                         rvstart=START, rvdir="older", rvlimit=1, rvprop="timestamp",
                                         format="json", formatversion=2, maxlag=5))
                page, = anchor["query"]["pages"]
                versions = page.get("revisions", [])
                if versions and versions[0]["timestamp"] < START:
                    revisions, _ = collect_article(title, "candidate", START, SPLIT, lambda params:
                        fetch_page(session, params, root / "data/raw_pretest", contact, offline))
                    exact = screen_candidates([(title, page_id, "Expansion candidates")],
                                              [[row[-1] for row in revisions]])
                    verified_frames.append(exact.assign(daily_screen_pattern=pattern, recruitment_source=source))
                    status = f"Verified: {exact.pattern.iloc[0]}"
                    updated = pd.concat([updated, exact], ignore_index=True)
                else:
                    status = "No pre-window revision"
            audit.append((*record, pattern, status))
        audit_frame = pd.DataFrame(audit, columns=[
            "requested_title", "article", "page_id", "recruitment_source", "daily_screen_pattern", "status"
        ])
        atomic_write(root / "config/recruitment_audit.csv", audit_frame.to_csv(index=False).encode())
        if verified_frames:
            atomic_write(root / "config/exact_verification.csv",
                         pd.concat(verified_frames, ignore_index=True).to_csv(index=False).encode())
        verified_counts = counts_by_group(updated)
        print(f"Screened {len(audit)}/{len(candidates)} candidates. "
              f"Timestamp-verified: {verified_counts.to_dict()}", flush=True)
        if verified_counts.ge(target).all():
            break
    return updated


def assemble(root, popular, prior, panel, session, contact, offline):
    rows, records = [], []

    def fetch(params, paths):
        for cache in paths[:-1]:
            try:
                return fetch_page(session, params, cache, contact, True)
            except FileNotFoundError:
                continue
        return fetch_page(session, params, paths[-1], contact, offline)

    for i, page in enumerate(panel.itertuples(), 1):
        if page.source == "Popular-page cache":
            revisions, record = collect_article(page.article, page.pattern, START, END,
                lambda params: fetch_page(session, params, popular / "data/raw", contact, True))
        else:
            folder = prior if page.source == "Targeted calendar candidates" else root
            pretest, _ = collect_article(page.article, page.pattern, START, SPLIT,
                lambda params: fetch_page(session, params, folder / "data/raw_pretest", contact, True))
            test, record = collect_article(page.article, page.pattern, SPLIT, END, lambda params:
                fetch(params, [prior / "data/raw_test", root / "data/raw_test"]))
            revisions = pretest + test
            record.update(start_utc=START, revision_count=len(revisions))
        if record["page_id"] != page.page_id:
            raise RuntimeError(f"Page identity changed: {page.article}")
        rows.extend(revisions)
        records.append(record)
        if i % 20 == 0:
            print(f"Collected replay histories for {i}/{len(panel)} pages.", flush=True)

    frame = pd.DataFrame(rows, columns=COLUMNS).rename(columns={"category": "pattern"})
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame = frame.sort_values(["timestamp", "revision_id"])
    manifest = (pd.DataFrame(records).rename(columns={"category": "pattern"})
                .merge(panel[["page_id", "source", "selected_model"]], on="page_id", validate="one_to_one"))
    assert frame.revision_id.is_unique and manifest.page_id.is_unique
    assert len(frame) == manifest.revision_count.sum()
    assert frame.timestamp.between(pd.Timestamp(START), pd.Timestamp(END), inclusive="left").all()
    atomic_write(root / "data/processed/revisions.csv", frame.to_csv(index=False).encode())
    atomic_write(root / "data/processed/manifest.csv", manifest.to_csv(index=False).encode())
    print(manifest.groupby("pattern").revision_count.agg(pages="size", revisions="sum").to_string())


def run(root, popular, prior, target, cap, contact, offline):
    if not offline and not contact.strip():
        raise ValueError("Set WIKI_CONTACT for Wikimedia access.")
    seed = pd.read_csv(prior / "config/screening.csv").drop(columns="selected")
    with requests.Session() as session:
        session.headers["User-Agent"] = f"IndexFreshnessStudy/0.1 ({contact})"
        screen = search(root, popular, prior, seed, session, contact, offline, target, cap)
        panel, _ = select_panel(screen, target)
        screen["selected"] = screen.page_id.isin(panel.page_id)
        atomic_write(root / "config/screening.csv", screen.to_csv(index=False).encode())
        atomic_write(root / "config/pages.csv", panel.to_csv(index=False).encode())
        assemble(root, popular, prior, panel, session, contact, offline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--target", type=int, default=40)
    parser.add_argument("--candidate-cap", type=int, default=2000)
    args = parser.parse_args()
    run(Path("data/pattern_panel_40"), Path("data/popular_genres"), Path("data/pattern_panel"),
        args.target, args.candidate_cap, os.environ.get("WIKI_CONTACT", ""), args.offline)
