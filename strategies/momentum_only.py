"""Price momentum baseline.

The control. Any claim that sentiment adds value has to be measured against
this, not against a passive benchmark. A blended strategy that beats buy and
hold but not price momentum alone has demonstrated nothing about sentiment.
"""

from __future__ import annotations

import pandas as pd

from src import signal

LOOKBACK = 6
TOP_N = 3


def weights_fn(returns: pd.DataFrame, date: pd.Timestamp, **kwargs) -> pd.Series:
    scores = signal.price_momentum(returns, lookback=kwargs.get("lookback", LOOKBACK))
    return signal.to_weights(scores, top_n=kwargs.get("top_n", TOP_N), universe=returns.columns)
