"""Per-page Poisson regression with common calendar features and forward splits."""
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.estimation import poisson_scores


def features(dates):
    """One row per UTC date. Calendar features are separate from the trend."""
    week = np.eye(7)[dates.dayofweek]
    month_position = np.where(dates.day <= 7, 0, np.where(
        dates.days_in_month - dates.day < 7, 2, 1
    ))
    phase = 2 * np.pi * (dates.dayofyear - 1) / np.where(dates.is_leap_year, 366, 365)
    trend = (dates - dates[0]).days.to_numpy() / 365.25
    return {
        "trend": np.column_stack([np.ones(len(dates)), trend]),
        "weekly": week,
        "within_month": np.eye(3)[month_position],
        "annual_smooth": np.column_stack([np.sin(phase), np.cos(phase)]),
        "annual_blocks": np.eye(4)[dates.quarter - 1],
    }


CANDIDATES = tuple(
    (*weekly, *monthly, *annual)
    for weekly, monthly, annual in product(
        [(), ("weekly",)], [(), ("within_month",)],
        [(), ("annual_smooth",), ("annual_blocks",)],
    )
)


def design(calendar, components):
    return np.column_stack([calendar["trend"], *(calendar[name] for name in components)])


def fit_poisson(x, counts, penalty):
    """Fit a log-link count model with fixed L2 shrinkage outside the intercept."""
    regularization = np.full(x.shape[1], penalty)
    regularization[0] = 0
    initial = np.zeros(x.shape[1])
    initial[0] = np.log(max(counts.mean(), 1e-6))

    def loss(coef):
        log_mean = x @ coef
        mu = np.exp(log_mean)
        value = mu.sum() - log_mean @ counts + 0.5 * (regularization * coef) @ coef
        gradient = x.T @ (mu - counts) + regularization * coef
        return value, gradient

    fitted = minimize(loss, initial, jac=True, method="L-BFGS-B",
                      bounds=[(-20, 20)] * x.shape[1], options={"maxiter": 500, "ftol": 1e-11})
    if not fitted.success:
        raise RuntimeError(f"Poisson fit did not converge: {fitted.message}")
    return fitted.x


def validation_evidence(dates, counts, folds, penalty):
    """Score each candidate at each fixed forecast origin across all pages."""
    calendar = features(dates)
    results = {}
    for components in CANDIDATES:
        x = design(calendar, components)
        scores = []
        for train_index, validation_index in folds:
            train_x, validation_x = x[train_index], x[validation_index]
            train_y, validation_y = counts[train_index], counts[validation_index]
            coefficients = np.column_stack([fit_poisson(train_x, y, penalty) for y in train_y.T])
            score = poisson_scores(validation_y, np.exp(validation_x @ coefficients)).mean(axis=0)
            scores.append(score)
        results[components] = np.array(scores)
    return results


def pick_model(scores, page, min_gain):
    """Require repeatable gains over the baseline and each one-term deletion."""
    supported = [()]
    for components in CANDIDATES[1:]:
        smaller = [(), *(components[:i] + components[i + 1:] for i in range(len(components)))]
        gain = scores[components][:, page] - np.stack([scores[m][:, page] for m in smaller])
        if (gain > 0).all() and (gain.mean(axis=1) >= min_gain).all():
            supported.append(components)
    return max(supported, key=lambda components: scores[components][:, page].mean())


def score_page(calendar, counts, train, test, components, penalty):
    """Refit before the test period and score the calendar forecast and its baseline."""
    x_base = design(calendar, ())
    baseline = fit_poisson(x_base[train], counts[train], penalty)
    baseline_score = poisson_scores(counts[test], np.exp(x_base[test] @ baseline)).mean()
    x = design(calendar, components)
    coef = fit_poisson(x[train], counts[train], penalty) if components else baseline
    score = poisson_scores(counts[test], np.exp(x[test] @ coef)).mean()
    # Measure the seasonal profile across a complete pretest calendar year,
    # holding the trend fixed. Return ratios for individual components as well.
    reference = np.arange(len(counts))[train][-365:]
    offset = 2
    effects = {}
    for name in components:
        feature = calendar[name]
        width = feature.shape[1]
        effects[name] = feature[reference] @ coef[offset:offset + width]
        offset += width
    ratios = {name: float(np.exp(np.ptp(value))) for name, value in effects.items()}
    total_ratio = float(np.exp(np.ptp(sum(effects.values())))) if effects else 1.0
    return baseline_score, score, total_ratio, ratios
