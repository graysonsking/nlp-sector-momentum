"""Text collection and caching.

The critical detail is timestamping. Every document must carry the date it
became public, not the date it was retrieved and not the period it describes.
A filing covering Q3 that was accepted in November cannot inform a signal
formed in October. Getting this wrong produces a backtest that looks
extraordinary and is worthless.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class Document:
    """A single piece of financial text.

    published: the timestamp the document became publicly available. For SEC
        filings this is the acceptance datetime, not the period end.
    """

    ticker: str
    published: pd.Timestamp
    source: str
    text: str
    doc_id: str


class TextStore:
    """Parquet backed cache of collected documents."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, documents: list[Document]) -> None:
        df = pd.DataFrame([d.__dict__ for d in documents])
        if self.path.exists():
            df = pd.concat([pd.read_parquet(self.path), df])
            df = df.drop_duplicates(subset="doc_id", keep="last")
        df.to_parquet(self.path, index=False)

    def load(self, start=None, end=None) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=["ticker", "published", "source", "text", "doc_id"])
        df = pd.read_parquet(self.path)
        df["published"] = pd.to_datetime(df["published"])
        if start is not None:
            df = df[df["published"] >= pd.Timestamp(start)]
        if end is not None:
            df = df[df["published"] <= pd.Timestamp(end)]
        return df.sort_values("published")


def available_before(documents: pd.DataFrame, date) -> pd.DataFrame:
    """Documents public strictly before `date`. The look-ahead guard."""
    return documents[documents["published"] < pd.Timestamp(date)]


def fetch(tickers: list[str], start, end) -> list[Document]:
    """Collect documents for the given tickers over a date range.

    Implement against your chosen source. Requirements regardless of source:
      - populate `published` with the public availability timestamp
      - assign a stable `doc_id` so re-runs deduplicate cleanly
      - respect the source's rate limits and terms of use
    """
    raise NotImplementedError("wire this to your text source")
