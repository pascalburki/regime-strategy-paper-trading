# regime-strategy-paper-trading

A regime-timing project built around a Hidden Markov Model (HMM) on SPY, traded on an Alpaca paper account, so no real money is involved. Version 2 ran live from August to December 2026 and is now archived. V7, a stronger design, is finished in research and runs as a dry run against a new $100,000 paper account; it is not trading yet. This is a personal research and learning project, not financial advice.

## Status at a glance

| | Version 2 (archived) | V7 (dry run, not trading yet) |
|---|---|---|
| Runs | Ran every weekday on the old paper account, 2026-08-24 to 2026-12-02; switched off | Dry run against the new $100k paper account (`run_v7.py`); no schedule yet |
| Assets | SPY, QQQ, GLD, TLT, XOM, equal weight, rest in T-bills | Same five, weighted by 1 / volatility, rest in T-bills |
| How much it holds | 1.0x or 0x, set by the HMM regime | 9% volatility target, 0x to 2x, HMM brake and re-entry |
| Backtest | 2015-now, about the same Sharpe as buy and hold | 2007-now, Sharpe 1.14 vs 0.61 for SPY, max drawdown -13% vs -55% |

## V7: the research strategy (not live yet)

V7 sets the portfolio's size from a volatility target instead of fixed exposure levels, and uses the HMM only as a brake. It is built with the `qlab` package and tested from 2007 to now with next-open execution, 5 bps trading costs and borrowing at the T-bill rate + 2.25% (about Alpaca's 6.25% margin rate).

### How it works

1. **Direction.** SPY, QQQ, GLD, TLT and XOM, each weighted by 1 / its 63-day volatility, refreshed at each month-end. Calmer assets get more weight. XOM is capped at 5% of the portfolio.
2. **Bond rule.** TLT is held only while its 63-day correlation with SPY is below -0.25, so only when it clearly hedges stocks.
3. **Size.** Exposure = 9% target volatility / the mix's 63-day volatility, with a hard cap of 2x (the overnight limit of a normal margin account). Money not invested sits in T-bills (BIL); above 1x the account borrows.
4. **HMM brake.** A 3-state Gaussian HMM on SPY's daily return and 20-day volatility, refit every month on past data only. When its probability of the stress state is above 50%, the target is halved until the probability falls below 4%.
5. **HMM re-entry.** When the HMM's volatility forecast is below SPY's 63-day volatility, the volatility estimate is scaled down by that ratio, so exposure comes back sooner after a crisis.

Signals use the close of day t; orders fill at the open of day t+1.

### Results, 2007 to now

| | CAGR | Sharpe (rf = 0) | Max drawdown | Calmar | Worst year |
|---|---|---|---|---|---|
| V7 | 12.1% | 1.14 | -13.0% | 0.94 | -5.9% |
| V7, settings re-chosen each year from past data only (walk-forward) | 11.6% | 1.09 | -13.0% | 0.89 | -5.9% |
| SPY buy and hold | 10.6% | 0.61 | -55.2% | 0.19 | -36.8% |

| | V7 | SPY |
|---|---|---|
| 2007-2019: CAGR / Sharpe / max drawdown | 11.2% / 1.11 / -13.0% | 8.6% / 0.52 / -55.2% |
| 2020-now: CAGR / Sharpe / max drawdown | 13.9% / 1.20 / -12.2% | 14.4% / 0.77 / -33.7% |
| Realized volatility | 10.5% | 19.6% |
| Alpha a year (t-stat) / beta to SPY | 6.9% (3.8) / 0.35 | 0 / 1 |
| Average holdings | SPY 31%, QQQ 25%, GLD 28%, TLT 19%, XOM 5%, borrowing 8% net | |

### What I checked

- **Look-ahead bias.** Every signal (HMM, volatility, weights, bond rule, re-entry, brake) was recomputed with all data after day T blanked out, on 26 test days including September 2008 and March 2020. The results were identical. Changing a target on day t changes no return before day t+1. Trading one day later costs about 0.07 Sharpe; peeking one day ahead would add about 0.09 (`research/lookahead_audit.py`).
- **Walk-forward.** Each January, the settings are chosen again from past data only. The result is the honest estimate, because the default settings were picked while looking at the whole history.
- **Stability.** Around the default, 84% of 116 nearby settings are within 0.05 Sharpe and 90% are within 2 points of the drawdown, across every parameter including the target and the cap.
- **Monte Carlo.** Over 5,000 simulated 10-year periods (21-day blocks of 2007-now), the median $100k becomes about $317k (SPY $278k). A drawdown worse than -20% happens in about 10% of paths (SPY 96%). No path lost money over 10 years.
- **Exposure cap and worst cases.** 1.5x, 1.75x and 2x give the same Sharpe and historical drawdown; 2x earns about 0.3% a year more. History never put V7 near its cap right before a crash, because it cuts exposure as soon as volatility rises. The cap matters for a sudden crash with no warning.

### Risks and weak spots

- **A sudden overnight crash at peak exposure.** On the riskiest day in the backtest, a 1987-style night (SPY -20%) would cost V7 about 31% at the 2x cap, more than SPY's 20%. A margin call would need a one-night fall of about 33% in everything V7 holds. V7 is near its cap on about 8% of days.
- **The bond rule's gain depends on its 63-day window.** With 42 or 126 days, most of the extra Calmar disappears.
- **The five assets were chosen with hindsight.** QQQ and GLD were two of the best assets of the period. Adding other assets (international stocks, other bonds, commodities) lowered the Sharpe in every test.
- **Borrowing cost.** V7 borrows on about 57% of days. A paper account may not charge margin interest, so paper results would look about 0.7% a year better than real trading.

### What I tried that did not help

Each was tested with a walk-forward and a bootstrap against V7. The scripts were removed to keep the repo small; they are in the git history (commit `43c72b3`).

- More assets (EFA, EEM, IEF, SHY, DBC, TIP, LQD), trend filters, cross-asset momentum, risk-parity and minimum-variance weights.
- Other timing signals on top of or instead of the HMM: VIX term structure, VIX level, the volatility risk premium, credit spreads, SPY's 200-day average. All worse than the HMM brake alone.
- Cutting exposure when the whole five-asset mix falls (a drawdown brake on the mix, or a 3- or 6-month trend check). After June-December 2026, when stocks and gold fell together, these were tested: they lower Sharpe and Calmar and don't reduce the worst drawdown. The only reliable way to lose less in such periods is a lower volatility target (7% instead of 9%: max drawdown -9.8% instead of -13.0%, 9.9% a year instead of 12.1%) (`research/protection_test.py`).
- A boost after the brake switches off, moving gold and bond weight into SPY in uptrends, and dropping TLT completely. Dropping TLT won after 2020 but lost before 2020, and a year-by-year choice from past data never picked it.

### Running it

```
python run_v7.py --equity 100000   # simulate a $100k account, no Alpaca needed
python run_v7.py                   # with the keys in .env: plans orders against the real paper account
```

It prints the HMM state, the brake, the target portfolio and the orders for the next open, and sends nothing. Before planning orders it checks that the data is from the latest session, that the HMM is current, and that no weight is negative or above its cap. Sending orders needs both `--live` and the environment variable `V7_ALLOW_LIVE=yes`, and it is not in any scheduled workflow. In live mode it records one row per day in `logs/v7_daily.csv` (equity, signals, targets, holdings) and every filled order in `logs/v7_trades.csv`.

Live safety guards: it stops if it already traded on the same signals (double start, holiday), if orders from a previous run are still open, if the planned trades exceed 100% of the account in one day (a sign of a data or position error), or if a file named `HALT` exists in the project folder (a manual kill switch). If buys need more buying power than the account has before the queued sells fill (about 1.4 days a year, mostly month-end rebalances near 2x), the buys are scaled down and the next run completes them. A failed order does not stop the others; it is logged and the run exits with an error. Orders are sent after the close as day market orders, which Alpaca queues for the next open.

`python research/v7_report.py` builds `results/V7_report.html`, one page with everything: how V7 works, Sharpe, Calmar, drawdowns, CAGR and NAV, the 6% vs 9% target, the walk-forward, stability maps for every parameter, the Monte Carlo and crash test, average holdings and exposure, what happens at 2x when stocks move, t-tests, Z-scores, alpha and beta. It takes about 3 minutes. `python research/report_strategies.py` rebuilds only the V7 and V6 dashboard images.

## Version 2 (archived)

Version 2's code, logs and workflows are in `archive/v2/`. It traded the old paper account, which no longer exists.

A Gaussian HMM is fit on SPY's daily returns and its 20-day rolling volatility. It sorts each trading day into one of three regimes:

| Regime | Target exposure |
|---|---|
| Calm | 1.0x |
| Moderate | 1.0x |
| Stress | 0x |

That one SPY signal sets the exposure for an equal-weight portfolio of SPY, QQQ, GLD, TLT and XOM. The model is refit every month using past data only. Money that is not invested is held in T-bills (BIL). TLT is held only while its 63-day correlation with SPY is negative; otherwise its share goes to BIL.

Version 2 went live on Nov 17, 2026, with three changes tested first:

- **No leverage.** Calm exposure lowered from 1.15x to 1.0x. Leverage added only about +0.1% a year while lowering the Sharpe ratio.
- **Bonds only when they protect.** A k-means study found that since 2021 stocks and bonds have mostly moved together, so TLT stopped hedging.
- **T-bills instead of cash** when the strategy is out of the market.

| 2015 to now, with costs | CAGR | Sharpe | Worst drawdown |
|---|---|---|---|
| Buy and hold, 5 ETFs | 11.2% | 0.960 | -22.2% |
| Version 1 (1.0x) | 10.6% | 0.987 | -15.6% |
| Version 2 | 10.9% | 1.030 | -14.1% |

The bond rule improved the Sharpe ratio in all three test periods. A block bootstrap (5,000 paths) shows a gain above zero in 81.7% of paths: encouraging, but not statistically significant.

Two extra rules can lower the exposure:

- **Trend filter.** If the regime is calm but SPY is below its 50-day average, exposure is capped at 1.0x.
- **Drawdown circuit breaker.** If the account is down more than 1% over the last 5 trading days, exposure is capped at 1.0x.

### Safety features

I added each of these after something actually went wrong while running it.

- **DRY_RUN mode.** Every run could be previewed without sending orders. V7 keeps this: it is a dry run unless explicitly switched to live.
- **No overlapping runs.** A manual run can never run at the same time as the scheduled one. I added this after a manual test overlapped with the scheduled run and bought SPY twice in one day.
- **Duplicate order check.** Before sending an order, it checks whether there is already an open order for that symbol.
- **Rebalancing band (3%).** A position is only traded if it has moved more than 3% away from its target.
- **No stop loss (removed 2026-11-30).** The 8% per-position stop loss sold positions after a drop and the strategy bought them back the next day. In November 2026 it did this to QQQ, GLD and SPY, which cost more than it saved.

### Live results

From 2026-08-24 to 2026-11-30 (68 trading days) the version 2 account lost 7.3%, the 5-ETF buy-and-hold shadow 4.4% and SPY 3.8%. Most of the gap came from holding 1.15-1.2x through the October-November decline and from the stop loss selling and buying back positions. Over the same days the V7 backtest lost 5.2%, so three months says little about any of them.

### Evidence for the live strategy: what the backtest shows and what it doesn't

These numbers come from the version 1 and 2 evaluation scripts (`audit_execution_lag.py`, `evaluate_honest.py`), which are in the git history. Both use the five assets with equal weights, rebalanced daily, from January 2015 on. Each row removes one way a backtest can look better than live trading:

- **A, published:** each month is decoded all at once, and the signal is applied to the same day's return.
- **B:** A, plus a one-day delay before trading (live orders go in after the close).
- **C, live replica:** day t is decoded only from this month's data up to day t, starting over every month, plus the delay. This is what the live script does.
- **D, full-history decode:** day t is decoded from all data up to day t with the fitted model.

| | Total return | CAGR | Sharpe | Max drawdown |
|---|---|---|---|---|
| Buy and hold 1.0x | +265% | 11.7% | 1.00 | -22.2% |
| Buy and hold, same leverage (1.07x) | +299% | 12.5% | 1.00 | -23.7% |
| Regime only, A published | +331% | 13.3% | 1.18 | -15.6% |
| Regime only, B (with delay) | +309% | 12.8% | 1.14 | -15.6% |
| Regime only, C live replica | +267% | 11.7% | 1.03 | -15.6% |
| Regime only, D full-history decode | +281% | 12.1% | 1.05 | -15.6% |
| Regime + trend filter, C live replica | +253% | 11.4% | 1.01 | -15.6% |
| Regime only, D, with costs and financing (5 bps, 4% a year) | +261% | 11.6% | 1.01 | -15.6% |

- **Every honest step lowers the result.** From A to C, the Sharpe ratio goes from 1.18 to 1.14 to 1.03. The published labels and the live labels differ on 7.5% of days, mostly early in the month.
- **Even so, the live strategy is about the same as buy and hold on return and Sharpe.** What holds up is a smaller worst drawdown (-15.6% against -22.2%), and that depends on a few episodes. This is why I built V7.
- **The trend filter does not help.** Its apparent gain came from comparing the price to a moving average that already included the same day's move.
- **The HMM's state labels can swap between monthly refits.** Relabelling them by volatility made the 2015-19 results worse. This is a stability warning, not a proven bug. V7 avoids it by using the stress probability of the highest-volatility state instead of the label.

## How I evaluate

- **Out-of-sample first.** Walk-forward selection (settings chosen each January from past data only) is the number I trust. In-sample numbers are shown next to it.
- **The benchmark is SPY buy and hold**, with Sharpe ratios at rf = 0 for both.
- **What I optimize for:** Sharpe ratio, maximum drawdown and Calmar ratio. Return comes second.
- **Every finding gets a block bootstrap** (5,000 paths, 21-day blocks) before I believe it, and I report results even when they are disappointing.
- The only real out-of-sample evidence is the live paper account since 2026-08-24.

## Costs and financing in the backtests

The backtests work in percentages. Each holding is a share of the portfolio, each day's result is a percentage return, and the equity curve is those returns compounded. This is exact for ETFs bought in any dollar amount (Alpaca allows fractional shares).

- **Trading costs: 5 bps of the value traded,** covering commission, spread and slippage. There is no separate model for each, and no market impact.
- **Uninvested money earns BIL's total return.** Before BIL existed (May 2007), `qlab` uses the 13-week T-bill yield (`^IRX`) from the day before.
- **Borrowing above 1.0x costs the T-bill rate + 2.25% a year in V7** (about Alpaca's current 6.25%). The version 1 and 2 evaluations used a flat 4% a year.
- **Execution.** `qlab` decides at the close of day t and trades at the open of day t+1, so the overnight gap is included. The version 1 and 2 evaluations traded at the close.
- **Not modelled:** taxes, whole-share rounding and per-order fees.

## Repository layout

| Path | What it is |
|---|---|
| `run_v7.py` | V7 order planner. Dry run by default, not scheduled |
| `dashboard.py` + `dashboard_chart.py` | Streamlit dashboard built on TradingView's Lightweight Charts: candles for the strategy and SPX on two synced charts (15m, 30m, 1h, 2h, D, W, M, Y), zoom and scroll, % change mode to compare them, buy/sell markers, exposure bars, stats for the visible range, and tables of every trade and monthly / yearly returns. Views: V7 live, V7 backtest, archived version 2 |
| `logs/` | V7's live records: `v7_daily.csv` and `v7_trades.csv` (created by the first live run) |
| `dashboard_data/` | The V7 backtest exported for the dashboard (`research/export_dashboard_data.py`) |
| `qlab/` | Research package: `data` (price store and cache), `signals` (HMM, bond rule, volatility), `engine` (next-open backtest), `portfolio` (weights, caps, exposure), `strategies` (V7 and V6, walk-forward) |
| `research/` | `v7_report.py` (the full V7 report), `report_strategies.py` (V7 and V6 dashboard images), `export_dashboard_data.py`, `lookahead_audit.py`, `data_store.py` (price store CLI) |
| `tools/` | Alpaca diagnostics: `check_account.py`, `check_open_orders.py`, `cancel_stuck_order.py <order id>` |
| `archive/v2/` | Version 2: code, logs, the old dashboard and its three GitHub workflows (no longer active) |

`data/` (the price cache) and `results/` (charts and tables) are created locally and not committed.

## Setup

```
pip install -r requirements-v7.txt
```

Alpaca keys go in a `.env` file in the project folder (it is git-ignored, so it is never committed), pointing at a paper trading account, never a live one:

```
ALPACA_V7_KEY=...
ALPACA_V7_SECRET=...
```

For a scheduled run on GitHub, the same two names go in the repository's Actions secrets. `requirements.txt` is the light list for the dashboard (any recent Python, used by Streamlit Community Cloud). `requirements-v7.txt` pins exact versions for running V7 and the research (Python 3.11), so the HMM fits the same way everywhere: `pip install -r requirements-v7.txt`.

```
python3 tools/check_account.py                     # equity, buying power, positions
python3 run_v7.py                                  # V7 dry run against the paper account
python3 run_v7.py --equity 100000                  # V7 dry run without Alpaca
streamlit run dashboard.py                         # the dashboard, locally
python3 research/export_dashboard_data.py          # refresh the backtest shown on the dashboard
python3 research/v7_report.py                      # full V7 report -> results/V7_report.html
python3 research/data_store.py status              # what the local price store holds
```

## Known issues and what's still open

- **V7 is not trading yet.** The new $100,000 paper account is connected and the dry run passes all checks. Going live needs a scheduled workflow (after the US close, trading at the next open) and the two keys as GitHub secrets.
- **Paper accounts may not charge margin interest.** V7 borrows on about 57% of days, so paper results may look about 0.7% a year better than real trading.
- **XOM's 5% cap is a share of the whole account**, so at low exposure it is a larger part of what V7 holds. The backtest does the same, so results are consistent.
- I still haven't built a regime signal for TLT that takes interest rates into account.

## How I worked

I chose the project, the questions and what to test, ran the code and checked the results. I used an AI tutor (Claude) to help me learn the methods and to debug the code.
