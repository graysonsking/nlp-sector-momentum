# Methodology

## Question

Price momentum reacts to information only after it moves prices. Filings and news carry directional information at the moment they are published. Does a sentiment signal built from that text add anything on top of price momentum at the sector level, or does it merely restate what momentum already captures?

## Design

Three strategies run through the same harness: momentum alone, sentiment alone, and a fixed blend. The comparison is the point. A blend that beats a passive benchmark proves nothing if it does not also beat its own momentum leg.

## Timestamp Discipline

This is where sentiment backtests usually fail.

Every document carries a `published` timestamp representing the moment it became public. For SEC filings that is the acceptance datetime, not the period covered and not the retrieval date. A filing covering the third quarter that was accepted in November cannot inform a signal formed in October.

The guard is `ingest.available_before`, which filters strictly before the formation date, and `aggregate.ticker_scores`, which applies the same strict inequality. A test asserts that a document published on the formation date itself is excluded.

## Scoring

FinBERT returns probabilities over positive, neutral, and negative. These reduce to a net score as positive minus negative, so neutral dampens magnitude without pushing direction.

Two adjustments before use:

**Winsorization.** FinBERT saturates on short or boilerplate text. Untrimmed, a handful of documents dominate a sector average. Scores are clipped at the 5th and 95th percentiles.

**Coverage minimums.** A ticker needs at least two documents in the window, and a sector needs at least three covered tickers. A sector score built from two companies is noise wearing the costume of a signal.

## Aggregation

Ticker scores are a recency weighted mean over a trailing 90 day window with a 30 day half life. Old sentiment is stale sentiment, but a hard cutoff throws away information at the boundary, so exponential decay is used instead.

Sector scores are the simple mean of covered tickers within the sector. Weighting by market cap was considered and rejected: it would reintroduce the concentration the sector aggregation is meant to average away.

## Blending

Momentum and sentiment are separately standardized across the cross section, then combined at a fixed 0.30 weight on sentiment.

The weight is set before running the backtest. Optimizing it on the sample would produce a number that looks excellent in the results table and describes the sample rather than the phenomenon.

## Limitations

- FinBERT's calibration on the document types used here is an assumption. Its training distribution differs from filing language.
- Text coverage is not uniform. Large caps generate more documents than small caps, and coverage density changes over the sample. Both bias which sectors receive reliable scores.
- Sector aggregation discards within-sector dispersion, which may be where the signal actually lives.
- The strategy holds three sectors. With eleven sectors available, the number of independent bets is small and the statistical power to distinguish the blend from its components is correspondingly limited.
