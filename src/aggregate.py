"""Roll document level scores up to ticker and sector level."""

from __future__ import annotations

import numpy as np
import pandas as pd

SECTOR_MAP_COLUMNS = ("ticker", "sector")


def recency_weights(published: pd.Series, as_of: pd.Timestamp, half_life_days: float = 30.0) -> pd.Series:
    """Exponential decay by document age.

    Old sentiment is stale sentiment. Half life controls how fast it fades.
    """
    age = (pd.Timestamp(as_of) - pd.to_datetime(published)).dt.days.clip(lower=0)
    return np.power(0.5, age / half_life_days)


def ticker_scores(
    scored: pd.DataFrame,
    as_of: pd.Timestamp,
    window_days: int = 90,
    half_life_days: float = 30.0,
    min_docs: int = 2,
) -> pd.Series:
    """Recency weighted mean net score per ticker as of a date."""
    as_of = pd.Timestamp(as_of)
    window_start = as_of - pd.Timedelta(days=window_days)

    df = scored[(scored["published"] < as_of) & (scored["published"] >= window_start)].copy()
    if df.empty:
        return pd.Series(dtype=float)

    df["w"] = recency_weights(df["published"], as_of, half_life_days)

    def weighted(group):
        if len(group) < min_docs:
            return np.nan
        return np.average(group["net"], weights=group["w"])

    return df.groupby("ticker", group_keys=False).apply(weighted).dropna()


def sector_scores(
    ticker_level: pd.Series,
    sector_map: pd.DataFrame,
    min_tickers: int = 3,
) -> pd.Series:
    """Average ticker scores within each sector.

    Sectors with thin coverage are dropped rather than reported on one or two
    names, since a sector score built from two companies is noise.
    """
    mapped = sector_map.set_index("ticker")["sector"].reindex(ticker_level.index)
    df = pd.DataFrame({"score": ticker_level, "sector": mapped}).dropna()
    counts = df.groupby("sector").size()
    valid = counts[counts >= min_tickers].index
    return df[df["sector"].isin(valid)].groupby("sector")["score"].mean()


def sector_panel(
    scored: pd.DataFrame,
    sector_map: pd.DataFrame,
    dates,
    **kwargs,
) -> pd.DataFrame:
    """Sector sentiment over time. Rows are dates, columns are sectors."""
    rows = {}
    for d in dates:
        t = ticker_scores(scored, d, **kwargs)
        if not t.empty:
            rows[pd.Timestamp(d)] = sector_scores(t, sector_map)
    return pd.DataFrame(rows).T.sort_index()
