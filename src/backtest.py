"""Historical replay. Time is in days relative to the left endpoint."""
import numpy as np
import pandas as pd

from src.estimation import smooth
from src.scheduling import daily_slots, optimal_frequencies, round_frequencies


class RevisionObserver:
    """At a crawl, reveal the number of public revisions since the last visit."""
    def __init__(self, events):
        self._events = events
        self._seen = np.zeros(len(events), dtype=int)
        self._last = np.zeros(len(events))

    def crawl(self, page, time):
        if time <= self._last[page]:
            raise ValueError("Crawls for a page must advance time")
        through = self._events[page].searchsorted(time, side="right")
        count = through - self._seen[page]
        elapsed = time - self._last[page]
        self._seen[page], self._last[page] = through, time
        return count, elapsed


def schedule(policy, stationary, weekday, days, budget, observer=None, *, half_life=None, floor=None):
    """Choose each day's schedule before observing any of that day's crawls."""
    current = stationary.copy()
    fixed = {
        "Uniform": np.ones_like(stationary),
        "Proportional": stationary,
        "Constant Poisson": optimal_frequencies(stationary, budget),
    }
    weekday_allocations = (
        [optimal_frequencies(rates, budget) for rates in weekday] if policy == "Weekday NHPP" else None
    )
    crawls = []
    balance = np.zeros_like(stationary, dtype=float)
    for day, weekday_index in enumerate(days):
        if policy in fixed:
            frequencies = fixed[policy]
        elif policy == "Weekday NHPP":
            frequencies = weekday_allocations[weekday_index]
        elif policy == "Adaptive Poisson":
            frequencies = optimal_frequencies(current, budget)
        else:
            raise ValueError(f"Unknown policy: {policy}")
        targets = frequencies * (budget / frequencies.sum()) if budget else frequencies * 0
        counts = round_frequencies(targets, budget, day, balance)
        for time, page in daily_slots(counts, day):
            crawls.append((time, page))
            if policy == "Adaptive Poisson":
                count, elapsed = observer.crawl(page, time)
                current[page] = smooth(current[page], count, elapsed, half_life, floor)
    return crawls


def score_replay(events, crawls, duration):
    """Integrate fresh time and age since the first missed revision on each interval."""
    visits = [[] for _ in events]
    for time, page in crawls:
        visits[page].append(time)
    records = []
    for changes, page_visits in zip(events, visits):
        left = np.array([0.0, *page_visits])
        right = np.array([*page_visits, duration])
        # At time zero the common initial snapshot represents the page immediately
        # before the window. An edit exactly at a later crawl is included in it.
        indexes = changes.searchsorted(left, side="right")
        indexes[0] = 0
        next_change = np.append(changes, np.inf)[indexes]
        stale = np.maximum(0, right - next_change)
        intervals = right - left
        records.append({
            "freshness": (intervals - stale).sum() / duration,
            "age_days": np.square(stale).sum() / (2 * duration),
            "crawls": len(page_visits),
        })
    return pd.DataFrame(records)
