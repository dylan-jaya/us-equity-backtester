# US Equity Backtester

A small, honest backtester for **US equities**: a vectorized engine for US stocks and ETFs
(Python package `qbt`), four example strategies,
validation tools, and an HTML tearsheet for each run. It's built to be read and
learned from, and to make the usual backtest mistakes hard to commit.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
.venv/bin/python run_backtest.py momentum --walk-forward
```

Reports are written to `reports/<strategy>.html`. Open one in a browser.
Price data is downloaded from Yahoo Finance (via `yfinance`) and cached in `data/` for a day.

## Strategies

| Command | Idea |
|---|---|
| `trend` | Hold SPY while its 50-day moving average is above its 200-day average, otherwise cash. `--fast 1 --slow 200` gives the "price above the 200-day average" rule. |
| `momentum` | Each month-end, hold the top 3 SPDR sector ETFs by 12-month return (skipping the latest month). `--top-n`, `--lookback`, `--abs-filter`. |
| `meanrev` | Buy SPY/QQQ after RSI(2) drops below 10 (only in uptrends), sell when it rises above 70. `--entry`, `--exit`, `--no-trend-filter`. |
| `pairs` | Pick the most cointegrated candidate pair *before* `--split`, then trade its spread's z-score. |

Common options: `--start`, `--end`, `--split` (start of the out-of-sample period,
default 2016-01-01), `--cost-bps`, `--slippage-bps`, `--walk-forward`, `--train-years`.

## Results with default settings (data to Nov 2026, after 10 bps costs)

| Strategy | CAGR | Sharpe | Max drawdown | Out-of-sample Sharpe | SPY Sharpe, same period |
|---|---|---|---|---|---|
| Trend 50/200 | 8.3% | 0.67 | −34% | 0.65 | 0.52 |
| Sector momentum | 9.2% | 0.56 | −47% | 0.76 | 0.53 |
| RSI(2) mean reversion | 3.9% | 0.57 | −14% | 0.49 | 0.68 |
| Pairs (KO/PEP) | 0.6% | 0.13 | −41% | **−0.71** | 0.50 |

What the results show: the trend filter mostly buys a smaller drawdown, not higher returns.
Momentum roughly matches SPY over the full period. Mean reversion is in the market only part
of the time, so its returns are low. The pairs trade looked fine before 2016, then
lost money once KO and PEP drifted apart: cointegration in the past is no promise for the future.

## How it works

```
qbt/
  data.py          load_prices(): yfinance download + parquet cache
  engine.py        backtest(prices, weights) -> Result   (the only place trading happens)
  metrics.py       CAGR, Sharpe, Sortino, drawdowns, turnover...
  validation.py    grid_search, sensitivity, walk_forward
  report.py        HTML tearsheet
  strategies/      each exposes generate_weights(prices, **params) -> target weights
run_backtest.py    command line runner
tests/             engine known-answer tests + lookahead detection
```

A strategy only returns **target weights** (dates × tickers). A row of numbers
means "rebalance to these weights at today's close". An all-NaN row means "don't
trade" (positions drift with prices). Anything not invested is cash.

### Guards against the usual backtest mistakes

- **Lookahead bias.** The engine applies weights computed at day *t*'s close from day *t+1* on.
  `tests/test_lookahead.py` changes every price after a date and checks that no
  earlier weight changes. It also confirms that a deliberately cheating strategy gets caught.
- **Free trading.** Every trade pays commission + slippage (5 + 5 bps by default) on the amount traded.
- **Overfitting.** Each report shows in-sample vs. out-of-sample results, a parameter-sensitivity
  heatmap (look for broad plateaus, not single bright cells), and optionally a walk-forward test
  that re-optimizes on the past and trades the next year blind.
- **Survivorship bias.** The universes are ETFs that still exist, which avoids the classic mistake of
  backtesting today's S&P 500 members back into the past. KO/PEP and the other pair
  candidates are still survivors, though.

### Metrics glossary

- **CAGR**: compound annual growth rate.
- **Volatility**: annualized standard deviation of daily returns.
- **Sharpe**: annualized return ÷ volatility (0% risk-free rate). Above ~0.5 is decent for a single strategy; above 1.5 in a backtest is suspicious.
- **Sortino**: like Sharpe, but only counts downside volatility.
- **Max drawdown**: worst peak-to-trough loss. **Longest drawdown**: most trading days spent below a previous high.
- **Calmar**: CAGR ÷ |max drawdown|.
- **Hit rate**: share of active days that were positive.
- **Turnover / year**: how many times a year the portfolio is traded over (1× = one full replacement).
- **Avg exposure**: average share of capital invested.

## Known limitations

- Trades fill at the closing price; real fills happen later, at a slightly different price.
- Cash and short proceeds earn 0%; there are no short-borrow fees.
- Yahoo's adjusted prices assume dividends are reinvested; taxes are ignored.
- The pairs hedge ratio is in log-price terms, so the dollar weights are an approximation.

## Next steps

1. An event-driven engine (bar-by-bar, with an order/fill model) that reuses the same strategies.
2. Paper trading through Alpaca's paper API, running a strategy on live data.

This is a research and learning tool, not investment advice.
