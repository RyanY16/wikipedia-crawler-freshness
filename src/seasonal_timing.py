"""Allocate visits across a finite horizon using piecewise-constant Poisson forecasts."""
import heapq

import numpy as np


def grid_survival(daily_rates, slots_per_day):
    """Return cumulative hazards and within-slot survival integrals for each page."""
    if slots_per_day < 1:
        raise ValueError("Use at least one interval per day")
    rates = np.asarray(daily_rates, dtype=float)
    if rates.ndim != 2 or not rates.size or not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("Expected a nonempty matrix of finite, nonnegative daily rates")
    grid_rates = np.repeat(rates.T, slots_per_day, axis=1)
    width = 1 / slots_per_day
    increments = grid_rates * width
    hazards = np.column_stack([np.zeros(len(grid_rates)), increments.cumsum(axis=1)])
    integrals = np.divide(-np.expm1(-increments), grid_rates,
                          out=np.full(grid_rates.shape, width), where=grid_rates > 0)
    return hazards, np.log(integrals)


def interval_survival(hazard, log_integrals, left, right):
    """Integrals through right of survival starting at each slot in [left, right)."""
    log_mass = log_integrals[left:right] - hazard[left:right]
    suffix = np.logaddexp.accumulate(log_mass[::-1])[::-1]
    return np.exp(suffix + hazard[left:right])


def greedy_visits(hazards, log_integrals, budget, slots_per_day):
    """Return visits in greedy insertion order, plus each insertion's expected gain."""
    pages, points = hazards.shape
    end = points - 1
    if not 0 <= budget <= pages * (end - 1):
        raise ValueError("Budget exceeds the number of allowed page-time pairs")
    heap = []

    def offer(page, left, right):
        if right - left < 2:
            return
        hz = hazards[page]
        potential = interval_survival(hz, log_integrals[page], left + 1, right)
        stale_probability = -np.expm1(-(hz[left + 1:right] - hz[left]))
        gains = stale_probability * potential
        offset = int(np.argmax(gains))
        heapq.heappush(heap, (-gains[offset], page, left, right, left + 1 + offset))

    for page in range(pages):
        offer(page, 0, end)
    visits, gains = [], []
    for _ in range(budget):
        negative_gain, page, left, right, at = heapq.heappop(heap)
        visits.append((at / slots_per_day, page))
        gains.append(-negative_gain)
        offer(page, left, at)
        offer(page, at, right)
    return visits, np.asarray(gains)


def expected_freshness(hazards, log_integrals, visits, slots_per_day):
    """Compute model-expected freshness, starting each page fresh at time zero."""
    visits_by_page = [[] for _ in hazards]
    for time, page in visits:
        visits_by_page[page].append(round(time * slots_per_day))
    end = hazards.shape[1] - 1
    total = 0.0
    for hazard, integrals, page_visits in zip(hazards, log_integrals, visits_by_page):
        bounds = [0, *sorted(page_visits), end]
        total += sum(interval_survival(hazard, integrals, left, right)[0]
                     for left, right in zip(bounds, bounds[1:]))
    return total / (len(hazards) * end / slots_per_day)
