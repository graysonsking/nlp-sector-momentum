[README.md](https://github.com/user-attachments/files/30569211/README.md)
# NLP Sector Momentum

A sector rotation strategy that builds a cross-sectional signal from FinBERT sentiment scored on financial text, then combines it with price momentum.

## Idea

Price momentum works but it is slow to react to information that has already been disclosed in text. Filings, earnings commentary, and news carry directional information before it fully shows up in returns. This project tests whether a sentiment score aggregated to the sector level adds anything on top of a standard momentum signal.

## Pipeline

```
Text ingestion  ->  FinBERT scoring  ->  Sector aggregation  ->  Signal blend  ->  Weights  ->  Backtest
```

1. **Ingestion.** Pull financial text per ticker over the sample window.
2. **Scoring.** Score each document with FinBERT into positive, neutral, and negative probabilities. Reduce to a single net score.
3. **Aggregation.** Roll ticker scores up to sector level, weighted by document count and recency.
4. **Blend.** Combine the standardized sentiment score with a standardized trailing return score.
5. **Construction.** Long the top sectors, short or underweight the bottom, rebalanced monthly.

## Design Notes

- Documents are timestamped by filing or publication date, not retrieval date. Using retrieval date leaks future information.
- Sentiment scores are winsorized before standardization. FinBERT produces occasional extreme outputs on short or boilerplate text.
- The blend weight between sentiment and price momentum is fixed ex ante rather than optimized in sample.

## Repository Layout

```
nlp-sector-momentum/
|
|-- README.md
|-- LICENSE
|-- .gitignore
|-- requirements.txt
|
|-- src/
|   |-- __init__.py
|   |-- aggregate.py
|   |-- ingest.py
|   |-- score.py
|   `-- signal.py
|
|-- strategies/
|   |-- __init__.py
|   |-- blended.py
|   |-- momentum_only.py
|   `-- sentiment_only.py
|
|-- docs/
|   |-- methodology.md
|   `-- roadmap.md
|
|-- results/
|   `-- .gitkeep
|
|-- tests/
|   |-- __init__.py
|   `-- test_signal.py
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

FinBERT weights download on first run. A GPU is not required but speeds up scoring considerably.

## Usage

```bash
python -m src.ingest --start 2015-01-01 --end 2025-12-31
python -m src.score
python -m src.backtest --top-n 3 --bottom-n 3
```

## Tests

```bash
python -m pytest tests -q
```

7 tests covering the look-ahead guard, recency weighting, and signal construction.

## Results

Populate with your own output.

| Configuration | CAGR | Sharpe | Max Drawdown |
|---|---|---|---|
| Price momentum only | — | — | — |
| Sentiment only | — | — | — |
| Blended | — | — | — |

## Limitations

FinBERT was trained on a specific corpus and its calibration may drift across time periods and document types. Results are sensitive to the text sample, and text availability is not uniform across sectors or across the full window.

## License

MIT

---

*Research code. Not investment advice.*
