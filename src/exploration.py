"""Training-window revision diagnostics using equal-duration UTC bins."""
import pandas as pd


def hourly_counts(revisions, page_ids, start, end):
    """Return one count per page-hour, including observed hours with no edits."""
    if start >= end or start != start.floor("h") or end != end.floor("h"):
        raise ValueError("Use increasing boundaries aligned to whole UTC hours")
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    selected = revisions.loc[revisions.timestamp.between(start, end, inclusive="left")]
    counts = selected.groupby(["page_id", selected.timestamp.dt.floor("h")]).size()
    grid = pd.MultiIndex.from_product([page_ids, hours], names=["page_id", "hour"])
    return counts.reindex(grid, fill_value=0).rename("count").reset_index()


def daily_counts(hourly):
    """Aggregate complete UTC days. Require exactly 24 hourly bins per page-day."""
    days = hourly.groupby(["page_id", hourly.hour.dt.floor("D").rename("day")])["count"]
    if not days.size().eq(24).all():
        raise ValueError("Daily diagnostics require 24 hours per page-day")
    return days.sum().reset_index()


def interarrival_days(revisions):
    """Return gaps between successive observed revisions, in days."""
    ordered = revisions.sort_values(["page_id", "timestamp", "revision_id"]).copy()
    gaps = ordered.groupby("page_id").timestamp.diff()
    return ordered.assign(gap_days=gaps / pd.Timedelta(days=1)).dropna(subset=["gap_days"])


def calendar_rates(hourly, articles, calendar):
    """Estimate per-page rates in edits per exposed hour for a calendar grouping."""
    rates = (
        hourly.assign(**{calendar.name: calendar})
        .groupby(["page_id", calendar.name])["count"]
        .agg(edits="sum", exposure_hours="size")
        .reset_index()
    )
    rates["edits_per_hour"] = rates.edits / rates.exposure_hours
    return rates.merge(articles[["page_id", "article", "category"]], on="page_id", validate="many_to_one")
