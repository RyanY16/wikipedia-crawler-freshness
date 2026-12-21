"""Collect public English Wikipedia revision metadata in a half-open UTC window."""
import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import requests

API = "https://en.wikipedia.org/w/api.php"
COLUMNS = ["article", "category", "page_id", "revision_id", "timestamp"]


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(content)
    os.replace(tmp.name, path)


def fetch_page(session, params, cache, contact, offline):
    key = json.dumps([API, params], sort_keys=True).encode()
    path = cache / (hashlib.sha256(key).hexdigest() + ".json")
    if path.exists():
        return json.loads(path.read_bytes())["response"]
    if offline:
        raise FileNotFoundError(f"No cached response for {params['titles']}")
    if not contact.strip():
        raise ValueError("Set WIKI_CONTACT to your public email or contact URL for live requests.")
    headers = {"User-Agent": f"IndexFreshnessStudy/0.1 ({contact}) python-requests/{requests.__version__}"}
    for attempt in range(5):
        time.sleep(0.5)
        try:
            response = session.get(API, params=params, headers=headers, timeout=(10, 45))
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 4:
                raise
            time.sleep(5 * 2**attempt)
            continue
        transient = response.status_code in (429, 500, 502, 503, 504)
        if not transient:
            response.raise_for_status()
            body = response.json()
            error = body.get("error")
            if not error:
                if "query" not in body or "warnings" in body:
                    raise RuntimeError(f"Unexpected API response: {body}")
                atomic_write(path, json.dumps({"params": params, "response": body}).encode())
                return body
            if error["code"] not in ("maxlag", "ratelimited"):
                raise RuntimeError(error)
        if attempt < 4:
            retry = response.headers.get("Retry-After", "")
            time.sleep(max(5 * 2**attempt, int(retry) if retry.isdigit() else 0))
    raise RuntimeError(f"Wikipedia repeatedly deferred the request for {params['titles']}")


def collect_article(title, category, start, end, fetch):
    """start and end are whole-second ISO UTC strings. MediaWiki includes both endpoints."""
    params = dict(action="query", prop="revisions", titles=title, redirects=1,
                  format="json", formatversion=2, rvprop="ids|timestamp", rvlimit=500,
                  rvstart=start, rvend=end, rvdir="newer", maxlag=5)
    rows = []
    seen_tokens = set()
    identity = None
    while True:
        body = fetch(params)
        page, = body["query"]["pages"]
        if "missing" in page or "invalid" in page:
            raise ValueError(f"Unknown article: {title}")
        current = (page["pageid"], page["title"])
        if identity is not None and identity != current:
            raise RuntimeError(f"Article identity changed during pagination: {title}")
        identity = current
        for rev in page.get("revisions", []):
            stamp = rev["timestamp"]
            if start <= stamp < end:
                rows.append((current[1], category, current[0], rev["revid"], stamp))
        if "continue" not in body:
            break
        token = body["continue"]
        signature = json.dumps(token, sort_keys=True)
        if signature in seen_tokens:
            raise RuntimeError(f"Repeated continuation token for {title}")
        seen_tokens.add(signature)
        params = {**params, **token}
    manifest = dict(requested_title=title, article=current[1], category=category,
                    page_id=current[0], start_utc=start, end_exclusive_utc=end,
                    status="complete", revision_count=len(rows))
    return rows, manifest


def collect(root, start, end, contact="", offline=False, progress=False):
    """Return revisions and manifest. Publish CSVs only after all queries succeed."""
    dates = pd.to_datetime([start, end], utc=True)
    if dates[0] >= dates[1] or any(t != t.floor("s") for t in dates):
        raise ValueError("Use increasing, whole-second UTC boundaries")
    start, end = dates.strftime("%Y-%m-%dT%H:%M:%SZ")
    root = Path(root)
    articles = pd.read_csv(root / "config/articles.csv")
    if articles.empty or articles[["article", "category"]].isna().any().any():
        raise ValueError("Provide article and category for every selection")
    rows, records = [], []
    with requests.Session() as session:
        def fetch(params):
            return fetch_page(session, params, root / "data/raw", contact, offline)
        for selection in articles.itertuples():
            batch, record = collect_article(selection.article, selection.category, start, end, fetch)
            rows.extend(batch)
            records.append(record)
            if progress and len(records) % 10 == 0:
                print(f"Collected {len(records)}/{len(articles)} articles ({len(rows):,} revisions)", flush=True)
    revisions = pd.DataFrame(rows, columns=COLUMNS).sort_values(["timestamp", "revision_id"])
    revisions["timestamp"] = pd.to_datetime(revisions["timestamp"], utc=True)
    manifest = pd.DataFrame(records)
    if manifest.page_id.duplicated().any() or revisions.revision_id.duplicated().any():
        raise ValueError("Duplicate resolved article or revision ID")
    for name, frame in [("revisions", revisions), ("manifest", manifest)]:
        atomic_write(root / "data/processed" / f"{name}.csv", frame.to_csv(index=False).encode())
    return revisions.reset_index(drop=True), manifest
