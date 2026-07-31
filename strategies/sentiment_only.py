"""Sentiment as a standalone signal.

Run to isolate the sentiment contribution. If this is uninformative on its
own, a positive blended result is coming from the momentum leg.
"""

from __future__ import annotations

import pandas as pd

from src import signal

TOP_N = 3


def weights_fn(
    returns: pd.DataFrame,
    date: pd.Timestamp,
    sentiment: pd.DataFrame | None = None,
    **kwargs,
) -> pd.Series:
    if sentiment is None:
        raise ValueError("sentiment panel required")

    history = sentiment.loc[sentiment.index < date]
    if history.empty:
        return pd.Series(0.0, index=returns.columns)

    latest = history.iloc[-1].reindex(returns.columns)
    return signal.to_weights(latest, top_n=kwargs.get("top_n", TOP_N), universe=returns.columns)
