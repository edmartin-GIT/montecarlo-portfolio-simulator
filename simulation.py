"""Monte Carlo portfolio simulation. No web or network code here."""

import numpy as np
import pandas as pd

TRADING_DAYS = 252
PERCENTILES = [5, 10, 25, 50, 75, 90, 95]
SAMPLE_PATHS = 60
CHART_POINTS = 253
MIN_RETURNS = 29


class SimulationError(ValueError):
    """A problem the user can act on."""


def _num(x):
    """JSON has no NaN or infinity."""
    x = float(x)
    return x if np.isfinite(x) else None


def match_weights(holdings, prices):
    """Return prices and weights in the same ticker order, plus tickers without data.

    Weights are matched by name because yfinance returns columns alphabetically.
    Repeated tickers are combined, and weights are rescaled to sum to 1.
    """
    weights = {}
    for ticker, weight in holdings:
        weights[ticker] = weights.get(ticker, 0.0) + weight

    found = [t for t in weights if t in prices.columns and prices[t].notna().any()]
    missing = [t for t in weights if t not in found]
    arr = np.array([weights[t] for t in found], dtype=float)
    if arr.sum() <= 0:
        raise SimulationError(
            f"Yahoo Finance returned no prices for {', '.join(missing) or 'these tickers'}. "
            "Check the symbols. If they are right, wait a minute and try again."
        )
    return prices[found], arr / arr.sum(), missing


def simulate_paths(log_drift, vol, days, simulations, initial, rng):
    """Step all runs forward one day at a time, so memory does not grow with `days`."""
    chart_days = np.unique(np.linspace(0, days, min(days + 1, CHART_POINTS)).round().astype(int))
    keep = set(chart_days.tolist())
    bands = [np.full(len(PERCENTILES), float(initial))]
    samples = [np.full(SAMPLE_PATHS, float(initial))]
    log_growth = np.zeros(simulations)
    for day in range(1, days + 1):
        log_growth += rng.normal(log_drift, vol, simulations)
        if day in keep:
            values = initial * np.exp(log_growth)
            bands.append(np.percentile(values, PERCENTILES))
            samples.append(values[:SAMPLE_PATHS])
    return chart_days, np.array(bands), np.array(samples), initial * np.exp(log_growth)


def _histogram(final, initial, bins=48):
    """Bins with one edge exactly on the starting amount. The end bins hold the tails."""
    low, high = np.percentile(final, [0.1, 99.5])
    width = max((high - low) / bins, initial * 1e-6)
    first = np.floor((low - initial) / width)
    last = np.ceil((high - initial) / width)
    edges = initial + width * np.arange(first, last + 1)
    counts, _ = np.histogram(np.clip(final, edges[0], edges[-1]), edges)
    return {"edges": edges.tolist(), "share": (counts / len(final) * 100).tolist()}


def _scenarios(final, initial):
    ratio = final / initial
    groups = [
        ("Lose more than 50%", ratio < 0.5),
        ("Lose 20% to 50%", (ratio >= 0.5) & (ratio < 0.8)),
        ("Lose up to 20%", (ratio >= 0.8) & (ratio < 1)),
        ("Gain up to 20%", (ratio >= 1) & (ratio < 1.2)),
        ("Gain 20% to 50%", (ratio >= 1.2) & (ratio < 1.5)),
        ("Gain 50% to 100%", (ratio >= 1.5) & (ratio < 2)),
        ("Double or more", ratio >= 2),
    ]
    return [
        {
            "label": label,
            "probability": float(mask.mean() * 100),
            "average": float(final[mask].mean()) if mask.any() else None,
        }
        for label, mask in groups
    ]


def run(prices, holdings, initial, days, simulations, tail_pct, rng=None):
    rng = rng or np.random.default_rng()
    prices, weights, missing = match_weights(holdings, prices)
    returns = prices.pct_change(fill_method=None).dropna()
    if len(returns) < MIN_RETURNS:
        raise SimulationError(
            "These tickers share too little price history. "
            "Remove the newest one or look back further."
        )

    mean = float(returns.mean().to_numpy() @ weights)
    variance = float(weights @ returns.cov().to_numpy() @ weights)
    vol = float(np.sqrt(max(variance, 0.0)))
    # `mean` is a simple return but paths grow by exp(). Without this conversion,
    # growth is overstated by about half the variance every day.
    log_drift = float(np.log1p(mean) - variance / 2)
    chart_days, bands, samples, final = simulate_paths(
        log_drift, vol, days, simulations, initial, rng
    )

    var_value = float(np.percentile(final, tail_pct))
    corr = returns.corr().to_numpy()
    return {
        "missing": missing,
        "history": {
            "start": returns.index[0].strftime("%Y-%m-%d"),
            "end": returns.index[-1].strftime("%Y-%m-%d"),
            "days": len(returns),
        },
        "inputs": {
            "initial": initial, "days": days,
            "simulations": simulations, "tail_pct": tail_pct,
        },
        "assets": [
            {
                "ticker": t,
                "weight": float(w * 100),
                "annual_return": float(returns[t].mean() * TRADING_DAYS * 100),
                "annual_volatility": float(returns[t].std() * np.sqrt(TRADING_DAYS) * 100),
            }
            for t, w in zip(returns.columns, weights)
        ],
        "portfolio": {"daily_return": mean * 100, "daily_volatility": vol * 100},
        "results": {
            "mean": float(final.mean()),
            "median": float(np.median(final)),
            "p5": float(np.percentile(final, 5)),
            "p10": float(np.percentile(final, 10)),
            "p90": float(np.percentile(final, 90)),
            "p95": float(np.percentile(final, 95)),
            "var": var_value,
            "cvar": float(final[final <= var_value].mean()),
            "prob_profit": float((final > initial).mean() * 100),
            "prob_half": float((final < initial * 0.5).mean() * 100),
            "prob_double": float((final > initial * 2).mean() * 100),
        },
        "bands": {
            "days": chart_days.tolist(),
            **{f"p{p}": bands[:, i].tolist() for i, p in enumerate(PERCENTILES)},
        },
        "samples": samples.T.tolist(),
        "histogram": _histogram(final, initial),
        "cumulative": {
            "probability": list(range(1, 100)),
            "value": np.percentile(final, range(1, 100)).tolist(),
        },
        "scenarios": _scenarios(final, initial),
        "correlation": [[_num(x) for x in row] for row in corr],
    }
