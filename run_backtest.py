"""Run a strategy backtest and write an HTML tearsheet to reports/.

Examples:
    python run_backtest.py trend
    python run_backtest.py trend --fast 1 --slow 200
    python run_backtest.py momentum --top-n 3 --lookback 12 --walk-forward
    python run_backtest.py meanrev --entry 10 --exit 70
    python run_backtest.py pairs --split 2016-01-01
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from qbt import backtest, buy_and_hold, load_prices, metrics
from qbt.report import build_report
from qbt.strategies import mean_reversion, momentum, pairs, trend
from qbt.validation import sensitivity, walk_forward

REPORTS = Path(__file__).resolve().parent / "reports"


def print_summary(label: str, res) -> None:
    s = metrics.summary(res)
    keys = ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Turnover / year"]
    print(f"  {label:<28}" + "  ".join(f"{k}: {metrics.format_metric(k, s[k]):>7}" for k in keys))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("strategy", choices=["trend", "momentum", "meanrev", "pairs"])
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--split", default="2016-01-01", help="start of the out-of-sample period")
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--slippage-bps", type=float, default=5.0)
    ap.add_argument("--walk-forward", action="store_true", help="also run a rolling optimize-then-trade test")
    ap.add_argument("--train-years", type=int, default=5)
    # strategy parameters
    ap.add_argument("--fast", type=int, default=50)
    ap.add_argument("--slow", type=int, default=200)
    ap.add_argument("--lookback", type=int, default=12)
    ap.add_argument("--skip", type=int, default=1)
    ap.add_argument("--top-n", type=int, default=3)
    ap.add_argument("--abs-filter", action="store_true")
    ap.add_argument("--entry", type=float, default=None)
    ap.add_argument("--exit", type=float, default=None)
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--no-trend-filter", action="store_true")
    args = ap.parse_args()

    bt = dict(cost_bps=args.cost_bps, slippage_bps=args.slippage_bps)
    notes: list[str] = []

    if args.strategy == "trend":
        prices = load_prices(["SPY"], args.start, args.end)
        fn, params = trend.generate_weights, dict(fast=args.fast, slow=args.slow)
        grid, fixed = trend.PARAM_GRID, {}
        title = f"SPY trend filter ({args.fast}/{args.slow}-day moving averages)"
        desc = (f"Hold SPY while its {args.fast}-day average is above its {args.slow}-day average; "
                "otherwise hold cash.")
    elif args.strategy == "momentum":
        prices = load_prices(momentum.TICKERS + ["SPY"], args.start, args.end)
        sectors = prices[momentum.TICKERS]
        fn = momentum.generate_weights
        params = dict(lookback=args.lookback, skip=args.skip, top_n=args.top_n, abs_filter=args.abs_filter)
        grid, fixed = momentum.PARAM_GRID, dict(skip=args.skip, abs_filter=args.abs_filter)
        title = f"Sector momentum rotation (top {args.top_n}, {args.lookback}-{args.skip} month)"
        desc = (f"Each month-end, hold the {args.top_n} SPDR sector ETFs with the best return over the past "
                f"{args.lookback} months, skipping the latest {args.skip}, in equal weight"
                + (", only if that return is positive." if args.abs_filter else "."))
        notes.append("XLRE starts in Oct 2015 and XLC in Jun 2018; before that, the universe has 9 sectors.")
        prices_for_strategy = sectors
    elif args.strategy == "meanrev":
        prices = load_prices(mean_reversion.TICKERS, args.start, args.end)
        entry = args.entry if args.entry is not None else 10.0
        exit_ = args.exit if args.exit is not None else 70.0
        fn = mean_reversion.generate_weights
        params = dict(entry=entry, exit=exit_, trend_filter=not args.no_trend_filter)
        grid, fixed = mean_reversion.PARAM_GRID, dict(trend_filter=not args.no_trend_filter)
        title = f"RSI(2) mean reversion on SPY and QQQ (enter < {entry:g}, exit > {exit_:g})"
        desc = (f"Buy SPY or QQQ (half of capital each) after RSI(2) falls below {entry:g}"
                + ("" if args.no_trend_filter else " while price is above its 200-day average")
                + f"; sell when RSI(2) rises above {exit_:g}.")
    else:  # pairs
        all_prices = load_prices(pairs.TICKERS + ["SPY"], args.start, args.end)
        train = all_prices.loc[: pd.Timestamp(args.split) - pd.Timedelta(days=1)]
        ranked = pairs.find_pairs(train)
        print("Cointegration test on the training period (lower p-value = stronger):")
        print(ranked.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        best = ranked.iloc[0]
        a, b, beta = best["a"], best["b"], float(best["beta"])
        prices = all_prices[[a, b, "SPY"]].dropna()
        entry = args.entry if args.entry is not None else 2.0
        exit_ = args.exit if args.exit is not None else 0.5
        fn = lambda p, **kw: pairs.generate_weights(p, a=a, b=b, beta=beta, **kw)  # noqa: E731
        params = dict(window=args.window, entry=entry, exit=exit_)
        grid, fixed = pairs.PARAM_GRID, dict(exit=exit_)
        title = f"Pairs trade: {a} vs {b}"
        desc = (f"{a}/{b} was the most cointegrated candidate pair before {args.split} "
                f"(p = {best['pvalue']:.3f}, hedge ratio {beta:.2f}, both fitted on that period only). "
                f"Open when the spread's {args.window}-day z-score passes ±{entry:g}; close inside ±{exit_:g}.")
        notes.append("The pair and hedge ratio were chosen using only pre-split data, so the in-sample "
                     "period is optimistic by construction. Judge the out-of-sample period.")
        notes.append("Short legs pay no borrow fee and earn no interest in this simple model.")

    if args.strategy != "momentum":
        prices_for_strategy = prices.drop(columns=["SPY"]) if args.strategy == "pairs" else prices

    weights = fn(prices_for_strategy, **params)
    result = backtest(prices_for_strategy, weights, name="Strategy", **bt)
    # Skip the warm-up period before the strategy could first trade.
    first_trade = result.turnover[result.turnover > 0].index
    if len(first_trade):
        result = result.slice(first_trade[0], None)
    bench = buy_and_hold(prices.loc[result.returns.index[0]:], "SPY", **bt)

    sens = sensitivity(prices_for_strategy, fn, grid, None, pd.Timestamp(args.split) - pd.Timedelta(days=1),
                       fixed=fixed, **bt)
    wf = None
    if args.walk_forward:
        wf = walk_forward(prices_for_strategy, fn, grid, train_years=args.train_years, fixed=fixed, **bt)

    print(f"\n{title}")
    print_summary("Strategy (full period)", result)
    print_summary("Strategy (in-sample)", result.slice(None, pd.Timestamp(args.split) - pd.Timedelta(days=1)))
    print_summary("Strategy (out-of-sample)", result.slice(args.split, None))
    print_summary("SPY buy & hold", bench)
    if wf:
        print_summary("Walk-forward (OOS)", wf[0])
        print(wf[1].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    out = build_report(result, bench, title, desc, REPORTS / f"{args.strategy}.html",
                       split_date=args.split, walk_forward=wf, sensitivity=sens, notes=notes)
    print(f"\nReport: {out}")


if __name__ == "__main__":
    main()
