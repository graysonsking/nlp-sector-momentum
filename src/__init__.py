"""Sector rotation driven by FinBERT sentiment on financial text.

Pipeline: ingest -> score -> aggregate -> signal -> backtest
"""

from . import aggregate, ingest, score, signal

__version__ = "0.1.0"
__all__ = ["ingest", "score", "aggregate", "signal"]
