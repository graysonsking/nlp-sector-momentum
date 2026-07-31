# Roadmap

## Status

| Component | State |
|---|---|
| Document store and caching | Complete |
| Look-ahead guard | Complete, tested |
| FinBERT scoring | Complete |
| Recency weighted aggregation | Complete, tested |
| Signal standardization and blending | Complete, tested |
| Momentum baseline | Complete |
| Sentiment and blended strategies | Complete |
| Text source connector | Not implemented, see `ingest.fetch` |
| Published results | Not started |

## Next

1. **Implement `ingest.fetch`.** The one deliberately unimplemented function. It must populate `published` with public availability timestamps and assign stable document IDs.
2. **Coverage audit.** Document counts by sector and by year before running any strategy. If coverage is thin in the early sample, the backtest window should start later rather than quietly averaging over noise.
3. **Run the three way comparison.** Publish momentum, sentiment, and blend side by side. Report the blend against its components, not against a passive benchmark.
4. **Blend weight sensitivity.** Report performance across a range of sentiment weights as a robustness exhibit. This is not the same as tuning it, and the distinction should be stated explicitly in the writeup.

## Later

5. **Ticker level rather than sector level.** Sector aggregation may be averaging away the signal. Test the same pipeline on individual names.
6. **Calibration check.** Hand label a sample of documents and measure FinBERT agreement. Without this, model calibration on this corpus is an assumption.
7. **Alternative encoders.** Compare FinBERT against a general purpose model and a domain adapted alternative to see how much the domain specific pretraining contributes.
