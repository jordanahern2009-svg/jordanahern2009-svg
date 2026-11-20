# trench-nanonet

A small neural net that scalps BTC on trench.io's 1000x payout multiplier.

## Trench rules modelled (`tn/trench.py`)

| | |
|---|---|
| Payout | 1000x the underlying move |
| Tick | 0.05% of price = ±50% of stake at 1000x |
| Stop | 2 ticks against (−0.10%) = −100%, stake gone |
| Take profit | 4 ticks (+0.20%) = +200% (configurable) |
| Fees | none on trades (deposit fee only) |
| Hold | up to 300 s, then cash out at market |
| Latency | 1 s from signal to fill (configurable) |
| Break-even win rate | 33.3% with TP 4 / SL 2 |

Prices come from Binance BTCUSDT spot. Trench's own feed may differ; measuring that is step 1 below.

## Run

```bash
pip install -r requirements.txt
python -m tn.data --days 60          # Binance trades -> 1-second bars in data/bars/
python -m tn.walkforward             # logistic baseline, walk-forward, Trench backtest
python -m tn.nanonet --test-days 7   # nanonet on the GPU, same backtest
```

## How to read results

The backtest prints **`edge_vs_random_per_trade_$`** and **`edge_t_stat`**: P&L beyond what random
entries on the same side made on the same days. Raw P&L is not enough on its own: in a falling week,
any model that shorts a lot "makes money".

Gates before real money: `edge_t_stat` above about 3 on test days the model never saw, the same sign
across several separate months, and the trades passing `tokio_ai.check_backtest` with every
configuration tried counted.

## Results so far

### 2026-11-20 baseline (21 days, 2026-10-29 to 2026-11-18, 14 walk-forward test days)

| | |
|---|---|
| Trades | 6,275 at $0.10 |
| Raw P&L | +$30.72 |
| Edge vs random, same side | +$0.0001 per trade, t = 0.06 |

There is **no edge**. BTC fell 22% over the window ($81.4k to $63.1k). Random shorts averaged +7.4% of
stake and the model's shorts +8.4%. Random longs averaged −1.9% and the model's longs −2.4%.

What random entries look like at TP 4 / SL 2 / 5 min:
- TP hit about 11% of the time
- stopped out about 33% of the time
- timed out about 56% of the time

That is roughly a coin flip with no trading fee, so any edge has to come from the model.

## Plan

1. **Trench feed.** Record Trench's live BTC price (DevTools → Network → WS) next to Binance's. Measure
   the gap between their price and Binance's, and how far their price lags. If Trench lags Binance, the
   lag alone may be the edge.
2. **More data.** Download 60–180 days so test days cover both up and down markets.
3. **Nanonet on the RTX 3050 Ti.** It must beat the baseline on `edge_t_stat`, not on raw P&L. Things to
   try:
   - TP/SL/horizon variants
   - order-book features (Binance `bookTicker`, recorded live)
   - only trading in high-activity regimes
4. **Live paper trading.** Run the model against live Binance plus the recorded Trench prices for 2–3
   days, and check the live results match the backtest.
5. **$5 bankroll, $0.10 stakes.** Start with a phone or Discord signal, or Playwright attached to your
   logged-in Chrome. Kill switch at −$2.50 or 8 losses in a row. Log every trade.
