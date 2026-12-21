"""Rank English Wikipedia candidate titles, then fetch and verify public revisions."""
import argparse
import hashlib
import json
import os
import time
from itertools import islice
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

from src.collection import API, atomic_write, collect

START = "2022-01-01T00:00:00Z"
END = "2026-12-01T00:00:00Z"
RANKING_YEAR = 2024
CANDIDATES_PER_GENRE = 20
PAGEVIEWS = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"


def read_candidates(path):
    category = None
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("[") and line.endswith("]"):
            category = line[1:-1]
        elif line:
            rows.append((line, category))
    return rows


def cached_get(session, url, params, raw, offline):
    request = [url, params]
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    path = raw / f"{key}.json"
    if path.exists():
        return json.loads(path.read_bytes())["response"]
    if offline:
        raise FileNotFoundError(f"No cache entry for {request}")
    for attempt in range(6):
        time.sleep(0.12)
        try:
            response = session.get(url, params=params, timeout=(10, 40))
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
            continue
        if response.status_code in {429, 500, 502, 503, 504}:
            retry_after = response.headers.get("Retry-After", "")
            time.sleep(max(2 ** attempt, int(retry_after) if retry_after.isdigit() else 0))
            continue
        if response.status_code == 404 and (
            url.startswith(PAGEVIEWS)
            or url.startswith("https://wikimedia.org/api/rest_v1/metrics/edits/per-page/")
        ):
            body = {"items": []}
        else:
            response.raise_for_status()
            body = response.json()
        if body.get("error", {}).get("code") in {"maxlag", "ratelimited"}:
            time.sleep(5 * 2 ** attempt)
            continue
        if "error" in body:
            raise RuntimeError(body["error"])
        atomic_write(path, json.dumps({"request": request, "response": body}).encode())
        return body
    raise RuntimeError(f"Request retries exhausted: {request}")


def resolve_titles(candidates, fetch):
    titles = iter(dict.fromkeys(title for title, _ in candidates))
    resolved = {}
    while batch := list(islice(titles, 50)):
        query = fetch(API, dict(action="query", titles="|".join(batch), redirects=1,
                                format="json", formatversion=2, maxlag=5))["query"]
        redirects = {entry["from"]: entry["to"] for name in ("normalized", "redirects")
                     for entry in query.get(name, [])}
        pages = {page["title"]: page for page in query["pages"]}
        for title in batch:
            canonical = title
            while canonical in redirects:
                canonical = redirects[canonical]
            page = pages.get(canonical, {})
            if page.get("ns") == 0 and "pageid" in page:
                resolved[title] = (canonical, page["pageid"])
    return resolved


def rank_and_select(root, contact, offline, limit):
    if not offline and not contact.strip():
        raise ValueError("Set WIKI_CONTACT to a public email or contact URL")
    candidates = read_candidates(root / "config/candidate_titles.txt")
    with requests.Session() as session:
        session.headers["User-Agent"] = f"IndexFreshnessStudy/0.1 ({contact})"
        def fetch(url, params):
            return cached_get(session, url, params, root / "data/raw_selection", offline)

        resolved = resolve_titles(candidates, fetch)
        rows = []
        seen = set()
        for number, (title, category) in enumerate(candidates, 1):
            canonical, page_id = resolved.get(title, (None, None))
            views, months = None, 0
            status = "unresolved"
            if canonical is not None and page_id not in seen:
                seen.add(page_id)
                slug = quote(canonical.replace(" ", "_"), safe="")
                url = (f"{PAGEVIEWS}/en.wikipedia/all-access/user/{slug}/monthly/"
                       f"{RANKING_YEAR}0101/{RANKING_YEAR}1231")
                items = fetch(url, None)["items"]
                months = len(items)
                views = sum(item["views"] for item in items)
                status = "rankable" if months == 12 else "incomplete_pageviews"
            elif canonical is not None:
                status = "duplicate_page"
            rows.append(dict(requested_title=title, article=canonical, category=category,
                             page_id=page_id, views_2024=views, months=months, status=status))
            if not offline and number % 50 == 0:
                print(f"Ranked {number}/{len(candidates)} candidates", flush=True)
        ranking = pd.DataFrame(rows).sort_values(
            ["category", "views_2024", "article"], ascending=[True, False, True]
        ).reset_index(drop=True)
        ranking["selected"] = False
        ranking["prewindow_revision_timestamp"] = ""
        for category, group in ranking.groupby("category", sort=False):
            selected = 0
            for row in group.loc[group.status.eq("rankable")].itertuples():
                query = fetch(API, dict(action="query", prop="revisions", titles=row.article,
                                        rvprop="timestamp", rvstart=START, rvdir="older",
                                        rvlimit=1, format="json", formatversion=2, maxlag=5))
                page, = query["query"]["pages"]
                revs = page.get("revisions", [])
                if not revs or revs[0]["timestamp"] >= START:
                    ranking.loc[row.Index, "status"] = "no_prewindow_revision"
                    continue
                ranking.loc[row.Index, "prewindow_revision_timestamp"] = revs[0]["timestamp"]
                ranking.loc[row.Index, "selected"] = True
                selected += 1
                if selected == limit:
                    break
            if not offline:
                print(f"Selected {selected}/{limit} {category} articles", flush=True)
        atomic_write(root / "config/ranking_2024.csv", ranking.to_csv(index=False).encode())
        selections = ranking.loc[ranking.selected, ["article", "category"]]
        if not selections.groupby("category").size().reindex(ranking.category.unique(), fill_value=0).eq(limit).all():
            raise RuntimeError("Too few eligible pages in a genre. See ranking_2024.csv.")
        atomic_write(root / "config/articles.csv", selections.to_csv(index=False).encode())


def run(root, contact, offline, limit):
    rank_and_select(root, contact, offline, limit)
    revisions, manifest = collect(root, START, END, contact=contact, offline=offline,
                                  progress=not offline)
    assert revisions.revision_id.is_unique
    assert len(revisions) == manifest.revision_count.sum()
    assert revisions.timestamp.between(pd.Timestamp(START), pd.Timestamp(END), inclusive="left").all()
    print(manifest.groupby("category").revision_count.agg(pages="size", revisions="sum").to_string())
    print(f"Total: {len(manifest):,} pages, {len(revisions):,} revisions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/popular_genres"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--per-genre", type=int, default=CANDIDATES_PER_GENRE)
    options = parser.parse_args()
    if options.per_genre < 1:
        parser.error("--per-genre must be positive")
    run(options.root, os.environ.get("WIKI_CONTACT", ""), options.offline, options.per_genre)
