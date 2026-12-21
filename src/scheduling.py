"""Continuous stationary freshness and shared daily scheduling approximations."""
import numpy as np
from scipy.optimize import brentq


def freshness(rate, frequency):
    """Zero-rate pages start fresh and stay fresh, including at zero frequency."""
    rate, frequency = np.broadcast_arrays(np.asarray(rate, float), np.asarray(frequency, float))
    positive = (rate > 0) & (frequency > 0)
    result = (rate == 0).astype(float)
    r, f = rate[positive], frequency[positive]
    result[positive] = (f / r) * -np.expm1(-r / f)
    return result


def marginal(rate, frequency):
    if frequency == 0:
        return 1 / rate
    x = rate / frequency
    # Taylor form avoids cancellation when the revisit interval is very short.
    numerator = x*x*(0.5 - x/3 + x*x/8) if x < 1e-4 else -np.expm1(-x) - x*np.exp(-x)
    return numerator / rate


def optimal_frequencies(rates, budget):
    """Solve the stationary continuous budget problem up to numerical tolerance."""
    rates = np.asarray(rates, dtype=float)
    active = rates > 0
    result = np.zeros_like(rates)
    if budget == 0:
        return result
    if not active.any():
        return np.full_like(rates, budget / len(rates))
    positive, inverse, multiplicity = np.unique(
        rates[active], return_inverse=True, return_counts=True
    )

    def at_price(price):
        return np.array([
            0.0 if price >= 1/r else budget if price <= marginal(r, budget)
            else brentq(lambda f: marginal(r, f) - price, 0, budget)
            for r in positive
        ])

    if len(positive) == 1:
        result[active] = budget / multiplicity[0]
    else:
        price = brentq(lambda p: at_price(p) @ multiplicity - budget,
                       0, max(1 / positive), xtol=1e-14)
        result[active] = at_price(price)[inverse]
    return result


def round_frequencies(frequencies, budget, day, balance):
    """Carry target visits minus actual visits forward to the next day."""
    frequencies = np.asarray(frequencies, float)
    counts = np.zeros(len(frequencies), dtype=int)
    balance += frequencies
    order = (np.arange(len(counts)) + day) % len(counts)
    for _ in range(budget):
        page = order[np.argmax(np.round(balance[order], 12))]
        counts[page] += 1
        balance[page] -= 1
    return counts


def annual_schedule(rates_by_day, budget):
    """Allocate one budget across all page-days, using rates known before replay."""
    targets = optimal_frequencies(rates_by_day.ravel(), budget).reshape(rates_by_day.shape)
    if budget:
        targets *= budget / targets.sum()
    cumulative = np.floor(targets.sum(axis=1).cumsum() + 0.5).astype(int)
    daily_budgets = np.diff(np.r_[0, cumulative])
    balance = np.zeros(targets.shape[1])
    visits = []
    for day, (target, daily_budget) in enumerate(zip(targets, daily_budgets)):
        counts = round_frequencies(target, int(daily_budget), day, balance)
        visits.extend(daily_slots(counts, day))
    return visits, daily_budgets


def schedule_daily_rates(rates_by_day, budget):
    """Allocate the same daily budget using a precomputed rate forecast for each day."""
    balance = np.zeros(rates_by_day.shape[1])
    visits = []
    for day, rates in enumerate(rates_by_day):
        target = optimal_frequencies(rates, budget)
        if budget:
            target *= budget / target.sum()
        counts = round_frequencies(target, budget, day, balance)
        visits.extend(daily_slots(counts, day))
    return visits


def daily_slots(counts, day):
    """Map evenly spaced per-page targets in order onto the same global slots."""
    targets = sorted(
        ((j + 0.5) / n, (page - day) % len(counts), page)
        for page, n in enumerate(counts) for j in range(n)
    )
    budget = len(targets)
    return [(day + (k + 0.5) / budget, page) for k, (_, _, page) in enumerate(targets)]
