"""Tests for signal construction and the look-ahead guard."""

import numpy as np
import pandas as pd
import pytest

from src import aggregate, ingest, signal


def test_zscore_has_zero_mean():
    s = pd.Series(np.random.default_rng(0).normal(5, 2, 100))
    z = signal.cross_sectional_zscore(s, trim=0.0)
    assert z.mean() == pytest.approx(0.0, abs=1e-9)
    assert z.std(ddof=1) == pytest.approx(1.0, abs=1e-9)


def test_momentum_skips_recent_period():
    idx = pd.date_range("2020-01-31", periods=10, freq="ME")
    df = pd.DataFrame({"A": [0.0] * 9 + [10.0]}, index=idx)
    # The 1000 percent final month must be excluded by the skip.
    assert signal.price_momentum(df, lookback=6, skip=1)["A"] == pytest.approx(0.0)


def test_blend_reduces_to_momentum_at_zero_weight():
    m = pd.Series([1.0, 2.0, 3.0], index=list("ABC"))
    s = pd.Series([-5.0, 0.0, 5.0], index=list("ABC"))
    assert signal.blend(m, s, 0.0).equals(signal.cross_sectional_zscore(m))


def test_weights_sum_to_one_long_only():
    s = pd.Series([3.0, 2.0, 1.0, 0.0], index=list("ABCD"))
    assert signal.to_weights(s, top_n=2).sum() == pytest.approx(1.0)


def test_long_short_is_dollar_neutral():
    s = pd.Series([4.0, 3.0, 2.0, 1.0], index=list("ABCD"))
    assert signal.to_weights(s, top_n=2, bottom_n=2).sum() == pytest.approx(0.0)


def test_available_before_excludes_same_day():
    docs = pd.DataFrame({
        "published": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        "ticker": ["A", "B", "C"],
    })
    assert len(ingest.available_before(docs, "2024-01-02")) == 1


def test_recency_weight_halves_at_half_life():
    published = pd.Series(pd.to_datetime(["2024-01-01"]))
    w = aggregate.recency_weights(published, pd.Timestamp("2024-01-31"), half_life_days=30)
    assert float(w.iloc[0]) == pytest.approx(0.5, abs=1e-6)
