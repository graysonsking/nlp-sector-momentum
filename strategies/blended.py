"""Momentum and sentiment blend.

Blend weight is fixed at 0.30 sentiment before running, not fitted. The three
strategies in this repository exist to answer one question: does the blend
beat both of its components, or is it riding one of them?
"""

from __future__ import annotations

import pandas as pd

from src import signal

LOOKBACK = 6
TOP_N = 3
SENTIMENT_WEIGHT = 0.30


def weights_fn(
    returns: pd.DataFrame,
    date: pd.Timestamp,
    sentiment: pd.DataFrame | None = None,
    **kwargs,
) -> pd.Series:
    momentum = signal.price_momentum(returns, lookback=kwargs.get("lookback", LOOKBACK))

    sent = None
    if sentiment is not None:
        history = sentiment.loc[sentiment.index < date]
        if not history.empty:
            sent = history.iloc[-1].reindex(momentum.index)

    blended = signal.blend(
        momentum, sent, sentiment_weight=kwargs.get("sentiment_weight", SENTIMENT_WEIGHT)
    )
    return signal.to_weights(blended, top_n=kwargs.get("top_n", TOP_N), universe=returns.columns)
