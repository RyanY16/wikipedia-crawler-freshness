"""Synthetic revision streams and exact-budget replay for the paper benchmark."""
import numpy as np
import pandas as pd

from src.backtest import RevisionObserver
from src.estimation import smooth
from src.scheduling import daily_slots, optimal_frequencies, round_frequencies


def simulate_revisions(block_rates, block_days, rng):
    """Draw a Poisson count in each constant-rate block and uniform event times."""
    pieces = [[] for _ in range(block_rates.shape[1])]
    for index, rates in enumerate(block_rates):
        counts = rng.poisson(rates * block_days)
        for page, count in enumerate(counts):
            pieces[page].append(index * block_days + block_days * rng.random(count))
    return [np.sort(np.concatenate(blocks)) for blocks in pieces]


def learn_seasonal_rates(events, block_days, seasons, cycles, prior_days, floor):
    """Fit seasonal rates on complete synthetic historical years."""
    edges = np.arange(seasons * cycles + 1) * block_days
    counts = np.array([np.diff(page.searchsorted(edges, side="left")) for page in events])
    seasonal_counts = counts.reshape(len(events), cycles, seasons).sum(axis=1).T
    overall = np.maximum(counts.sum(axis=1) / edges[-1], floor)
    seasonal = (seasonal_counts + prior_days * overall) / (cycles * block_days + prior_days)
    return overall, np.maximum(seasonal, floor)


def benchmark_visits(policy, initial, seasonal, block_days, duration, budget, *,
                     observer=None, half_life=14, floor=0.001, decision_days=7):
    """Share the same slots, and let adaptive allocation update at weekly boundaries."""
    rate = initial.copy()
    per_day = budget / duration
    cumulative = np.floor(np.arange(duration + 1) * per_day + 0.5).astype(int)
    daily_budgets = np.diff(cumulative)
    balance = np.zeros_like(rate)
    if policy == "Uniform":
        targets = np.full_like(rate, per_day / len(rate))
    elif policy == "Proportional":
        targets = rate * per_day / rate.sum()
    elif policy == "Constant optimized":
        targets = optimal_frequencies(rate, per_day)
    elif policy == "Seasonal NHPP":
        by_season = [optimal_frequencies(values, per_day) for values in seasonal]
    elif policy != "Adaptive Poisson":
        raise ValueError(f"Unknown policy: {policy}")

    visits = []
    for day, daily_budget in enumerate(daily_budgets):
        if policy == "Seasonal NHPP":
            targets = by_season[day // block_days % len(seasonal)]
        elif policy == "Adaptive Poisson" and day % decision_days == 0:
            targets = optimal_frequencies(rate, per_day)
        counts = round_frequencies(targets * (per_day / targets.sum()), daily_budget, day, balance)
        for time, page in daily_slots(counts, day):
            visits.append((time, page))
            if policy == "Adaptive Poisson":
                count, elapsed = observer.crawl(page, time)
                rate[page] = smooth(rate[page], count, elapsed, half_life, floor)
    return visits


def pooled_summary(results):
    """Compute paired freshness differences using the shared replay within each seed."""
    baseline = results.loc[results.policy.eq("Constant optimized")].set_index(
        ["scenario", "seed"]
    ).freshness_pct
    paired = results.copy()
    runs = pd.MultiIndex.from_frame(paired[["scenario", "seed"]])
    paired["delta_pp"] = paired.freshness_pct - runs.map(baseline)
    summary = paired.groupby(["scenario", "policy"], sort=False).agg(
        freshness_pct=("freshness_pct", "mean"), age_hours=("age_hours", "mean"),
        crawls=("crawls", "first"), delta_pp=("delta_pp", "mean"),
        paired_sd=("delta_pp", "std"), n=("delta_pp", "size"),
    )
    summary["paired_se_pp"] = summary.paired_sd / np.sqrt(summary.n)
    return paired, summary.drop(columns="paired_sd")
