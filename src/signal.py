"""Signal standardization and blending.

The blend weight between sentiment and price momentum is fixed before the
backtest. Tuning it on the sample produces a number that looks good in the
results table and does not survive contact with new data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SENTIMENT_WEIGHT = 0.30


def cross_sectional_zscore(scores: pd.Series, trim: float = 0.05) -> pd.Series:
    """Standardize across the cross section with outlier trimming."""
    s = scores.dropna()
    if len(s) < 2:
        return pd.Series(dtype=float)
    t = s.clip(s.quantile(trim), s.quantile(1 - trim))
    sd = t.std(ddof=1)
    return (t - t.mean()) / sd if sd else pd.Series(0.0, index=s.index)


def price_momentum(returns: pd.DataFrame, lookback: int = 6, skip: int = 1) -> pd.Series:
    """Compound trailing return excluding the most recent period."""
    window = returns.iloc[-(lookback + skip): -skip] if skip else returns.tail(lookback)
    return (1.0 + window).prod() - 1.0


def blend(
    momentum_scores: pd.Series,
    sentiment_scores: pd.Series | None,
    sentiment_weight: float = SENTIMENT_WEIGHT,
) -> pd.Series:
    """Combine standardized momentum and sentiment."""
    m = cross_sectional_zscore(momentum_scores)
    if sentiment_scores is None or sentiment_weight <= 0:
        return m
    s = cross_sectional_zscore(sentiment_scores).reindex(m.index).fillna(0.0)
    return (1.0 - sentiment_weight) * m + sentiment_weight * s


def to_weights(scores: pd.Series, top_n: int = 3, bottom_n: int = 0, universe=None) -> pd.Series:
    """Convert a score ranking into portfolio weights."""
    idx = universe if universe is not None else scores.index
    w = pd.Series(0.0, index=idx)
    s = scores.dropna().sort_values(ascending=False)
    if s.empty:
        return w

    n_long = min(top_n, len(s))
    w[s.head(n_long).index] = 1.0 / n_long
    if bottom_n > 0:
        n_short = min(bottom_n, len(s) - n_long)
        if n_short > 0:
            w[s.tail(n_short).index] = -1.0 / n_short
    return w
