"""Daily Poisson counts, rates in edits per UTC day."""
import numpy as np
from scipy.special import gammaln, xlogy


def mean_rates(counts, floor):
    return np.maximum(counts.mean(axis=0), floor)


def weekday_rates(counts, weekdays, prior_days, floor):
    """Shrink each weekday toward the article's overall rate with prior_days of exposure."""
    overall = mean_rates(counts, floor)
    rates = [
        (counts[weekdays == day].sum(axis=0) + prior_days * overall)
        / ((weekdays == day).sum() + prior_days)
        for day in range(7)
    ]
    return np.maximum(rates, floor)


def smooth(rate, count, days, half_life, floor):
    weight = -np.expm1(-np.log(2) * days / half_life)
    return np.maximum(rate + weight * (count / days - rate), floor)


def rolling_rates(initial, counts, half_life, floor):
    rate = initial.copy()
    forecasts = []
    for observed in counts:
        forecasts.append(rate)
        rate = smooth(rate, observed, 1, half_life, floor)
    return np.array(forecasts)


def poisson_scores(counts, means):
    counts = np.asarray(counts)
    return xlogy(counts, means) - means - gammaln(counts + 1)
