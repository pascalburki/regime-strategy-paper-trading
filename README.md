# regime-strategy-paper-trading

This is a regime-timing strategy based on a Hidden Markov Model (HMM). It runs every weekday on a real Alpaca paper trading account, so no real money is involved. It is a personal research and learning project, not financial advice.

## What it does

A Gaussian HMM is fit on SPY's daily returns and its 20-day rolling volatility. It sorts each trading day into one of three regimes:

| Regime | Target exposure |
|---|---|
| Calm | 1.0x |
| Moderate | 1.0x |
| Stress | 0x |

That one SPY signal sets the exposure for an equal-weight portfolio of five assets: SPY, QQQ, GLD, TLT and XOM. The model is refit every month using past data only. Money that is not invested is held in T-bills (BIL).

**Bonds only when they protect.** TLT is held only while its 63-day correlation with SPY is negative, meaning bonds are moving against stocks and act as a hedge. Otherwise its share goes to BIL.

## Version 2 (Nov 17, 2026)

Three changes, each tested before going live (`evaluate_honest.py`, `research/backtest_bonds_bil.py`):

- **No leverage.** Calm exposure lowered from 1.15x to 1.0x. Leverage added only about +0.1% a year while lowering the Sharpe ratio.
- **Bonds only when they protect.** A k-means study found that since 2021 stocks and bonds have mostly moved together, so TLT stopped hedging.
- **T-bills instead of cash** when the strategy is out of the market.

| 2015 to now, with costs | CAGR | Sharpe | Worst drawdown |
|---|---|---|---|
| Buy and hold, 5 ETFs | 11.2% | 0.960 | -22.2% |
| Version 1 (1.0x) | 10.6% | 0.987 | -15.6% |
| Version 2 | 10.9% | 1.030 | -14.1% |

The bond rule improved the Sharpe ratio in all three test periods. A block bootstrap (5,000 paths) shows a gain above zero in 81.7% of paths: encouraging, but not statistically significant. Live results are compared from Nov 17, 2026. Logging was also fixed that day: the strategy log now uses the trading date, double runs are blocked, and each position's value is saved in `positions_log.csv`.

Two extra rules can lower the exposure:

- **Trend filter.** "Calm" only means low volatility, not that prices are going up. If the regime is calm but SPY is below its 50-day average, exposure is capped at 1.0x.
- **Drawdown circuit breaker.** If the account is down more than 1% over the last 5 trading days, exposure is capped at 1.0x.

## Why 5 assets, and why TLT stays in

I ran the backtest with all five assets and again without TLT. On its own, TLT hurt the total return (a contribution of -0.033), mostly because of the 2020-2023 bond bear market. That was a rate-driven move, and a signal based on SPY volatility has no way to see it coming. But TLT also made the worst drawdown much smaller: -0.265 with it, -0.359 without it. I kept TLT on purpose for that protection, not because I missed the drag.

## Evidence: what the backtest shows and what it doesn't

There are two sources. `audit_execution_lag.py` works offline from the saved backtest CSV. `evaluate_honest.py` uses fresh adjusted prices up to 2026-10-02, so its numbers are slightly different from the CSV. Both use the five assets with equal weights, rebalanced daily, from January 2015 on. Each row below removes one way a backtest can look better than live trading:

- **A, published:** each month is decoded all at once, and the signal is applied to the same day's return.
- **B:** A, plus a one-day delay before trading (live orders go in after the close).
- **C, live replica:** day t is decoded only from this month's data up to day t, starting over every month, plus the delay. This is what `get_current_regime()` does live.
- **D, full-history decode:** day t is decoded from all data up to day t with the fitted model. It still only uses the past, and it matches how the model was trained.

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

What this shows:

- **Every honest step lowers the result.** From A to C, the total return goes from +331% to +309% to +267%, and the Sharpe ratio from 1.18 to 1.14 to 1.03. The decoding step costs more than the delay. The published labels and the live labels are different on 7.5% of days, mostly early in the month (20.1% of the first 7 days, 3.9% of the rest).
- **The start-of-month problem is real, and decoding the full history fixes part of it.** The fitting method pushes the starting probabilities to exactly one state (the median is 1.0 across 142 refits). So decoding each month from its first day forces the month to start in one state, whatever the market is doing. Decoding the full history (D) gets some of the loss back: +267% becomes +281%, and the Sharpe ratio goes from 1.03 to 1.05. D is equal to or better than C in every period.
- **Even so, the strategy is about the same as buy and hold on return and Sharpe.** D: +281% against +265%, Sharpe 1.05 against 1.00. With costs and financing: +261% against +265%, and 1.01 against 1.00. By period (Sharpe of D against buy and hold): 2015-19 0.87 vs 0.91, 2020-22 0.64 vs 0.63, 2023-26 1.70 vs 1.68. Differences this small are within the noise of 11 years of data. Even the earlier comparison, which looked better, had a bootstrap range of -0.10 to +0.41 for the Sharpe gain. What does hold up is a smaller worst drawdown (-15.6% against -22.2%). It comes from 2020-22 (-15.6% vs -22.2%) and 2023-26 (-8.2% vs -10.1%), not from 2015-19 (-12.7% vs -11.9%). Only 67 of 2,944 days in the backtest are at 0x exposure, so that benefit depends on a few episodes.
- **The trend filter does not help.** In the delay test, its Sharpe difference against the regime-only version has a bootstrap range of -0.04 to -0.00. In the live replica it scores lower (1.01 vs 1.03). The gain it seemed to have came from timing: the filter compared the price to a moving average that already included that same day's move.
- **Relabelling the states by volatility makes the results worse.** In 28 of 142 monthly refits, the states came out in a different volatility order than the exposure rules expect (0 = calm, 2 = stress). Relabelling them by volatility lowered the full-sample Sharpe from 1.05 to 0.93, and all of the damage is in 2015-19 (0.87 to 0.53). From 2020 on, the results are the same. So the swaps mean that what each state stands for can change between refits. That is a stability warning, not a proven bug. I haven't looked into why the original labels do better in 2015-19. One idea I haven't tested is that state 2 sometimes picks up groups of down days instead of pure volatility.

## How I evaluate

I split the data by time and use the same blocks for every comparison: TRAIN 2015-2019, VALID 2020-2022, TEST 2023 to now.

To be honest about it: I chose the rules (3 regimes, the exposure levels, the 5 assets, the trend filter) while looking at the whole sample. So TEST is "later data that I don't tune on anymore", not a clean holdout. The only real out-of-sample evidence is the live paper account since 2026-08-24.

My rule for any new signal: design and tune it on TRAIN and VALID only, score it once on TEST and live, and report what it did even if the result is disappointing.

## Costs and financing in the backtests

The backtests work in percentages, not dollars. Each holding is a share of the portfolio, each day's result is a percentage return, and the equity curve is those returns compounded. This is exact for ETFs bought in any dollar amount (Alpaca allows fractional shares), but not for futures (see the last point).

- **Trading costs: 5 bps of the value traded.** Every buy or sell, including BIL, costs 0.05% of the amount traded, taken off that day's return. This one number has to cover commission, spread and slippage. There is no separate model for any of them, and no market impact.
- **Uninvested money earns the T-bill rate.** It is held in BIL and earns BIL's total return. Before BIL existed (May 2007), the research scripts use the 13-week T-bill yield (`^IRX`) from the day before, divided by 252.
- **Borrowing above 1.0x costs the T-bill rate + 1.5% a year** (`research/backtest_v4.py` to `backtest_v6.py`). When positions add up to more than the portfolio, the cash share goes negative and is charged that rate every day. The debt grows with the unpaid interest until the next rebalance. `evaluate_honest.py` uses an older, simpler model: a flat 4% a year on exposure above 1.0x.
- **The benchmark has no costs.** Equal-weight buy and hold is the daily average of the five ETFs' returns, the same as the live shadow tracker. In reality it would have some rebalancing cost, so this slightly flatters the benchmark.
- **Sharpe ratios are measured differently in older and newer scripts.** `research/backtest_v3.py` and later use returns above the T-bill rate. `evaluate_honest.py` and `research/backtest_bonds_bil.py` use plain returns, which makes strategies that hold a lot of BIL look a little better.
- **Timing:** signals use the close of day t and trade at that close, earning from day t+1. Real orders go in after the close and fill the next morning, so prices can gap in between.
- **Not modelled:** taxes, whole-share or whole-contract rounding, per-contract fees, margin, and futures rolls. Futures would need a dollar-based engine that tracks contracts, multipliers, margin and rolls.

## V7: the research strategy (not live yet)

V7 replaces the fixed exposure levels with a volatility target and uses the HMM only as a brake. It is built with the `qlab` package (data store, signals, engine, portfolio) and tested on 2007 to now with next-open execution, 5 bps costs and borrowing at the T-bill rate + 2.25% (about Alpaca's 6.25% margin rate).

1. **Direction:** SPY, QQQ, GLD, TLT and XOM weighted by 1 / 63-day volatility, refreshed at each month-end. XOM is capped at 5% of the portfolio.
2. **Bond rule:** TLT is held only while its 63-day correlation with SPY is below -0.25.
3. **Size:** exposure = 9% target volatility / the mix's 63-day volatility, with a hard cap of 1.5x. The rest sits in T-bills (BIL).
4. **HMM brake:** when the HMM's probability of the stress state is above 50%, the target is halved until it falls below 4%.
5. **HMM re-entry:** when the HMM's volatility forecast is below SPY's 63-day volatility, the volatility estimate is scaled down by that ratio, so exposure comes back sooner after a crisis.

| 2007 to now | CAGR | Sharpe (rf = 0) | Max drawdown | Calmar |
|---|---|---|---|---|
| V7 | 11.8% | 1.14 | -13.3% | 0.89 |
| V7, settings re-chosen each year from past data only | 11.6% | 1.12 | -13.4% | 0.87 |
| SPY buy and hold | 10.5% | 0.61 | -55.2% | 0.19 |

- **Checks:** a look-ahead audit (signals recomputed with all later data removed are identical), a parameter stability map, a block-bootstrap Monte Carlo, and alpha of 6.6% a year (t = 3.8) at a beta of 0.35. The settings were chosen while looking at the whole history, so the walk-forward line is the honest estimate.
- **Weak spot:** most of the bond rule's gain depends on its 63-day window.
- **Dry run:** `python run_v7.py --equity 100000` prints the signals, the target portfolio and the orders for the next open. It sends nothing. Sending orders needs both `--live` and `V7_ALLOW_LIVE=yes`, and it is not in any scheduled workflow yet.

## Files

| File | What it does |
|---|---|
| `run_strategy_multi_asset.py` | The live strategy. Sends real orders to the Alpaca paper account |
| `run_v7.py` | V7 order planner. Dry run by default, not scheduled |
| `qlab/` | Research package: data store and cache, signals (HMM, bond rule, volatility), backtest engine, portfolio and strategies |
| `research/` | V7 reports: dashboards, look-ahead audit, stability map, Monte Carlo, exposure cap, live review. Older experiments are in `research/archive/` |
| `run_shadow_4asset.py` | Tracker that simulates the same strategy without TLT. No real trades. Its settings are out of date (see Known issues) |
| `run_shadow_buyhold.py` | Tracker that simulates plain buy and hold on the same 5 assets. No real trades |
| `audit_execution_lag.py` | Offline audit: published vs one-day-delay results, same-leverage baseline, bootstrap |
| `evaluate_honest.py` | Full re-evaluation: delay, live-replica and full-history decoding, relabelling, baselines, costs, time blocks (`--synthetic` for a quick test) |
| `rebuild_shadow_buyhold_log.py` | One-time repair of `shadow_buyhold_log.csv` from real trading-day returns |
| `backtest_directional_filter.py` | The original backtest, kept so it can be reproduced (see Evidence for its limits) |
| `dashboard.py` | Streamlit dashboard that reads the logs and draws the equity curves |
| `check_open_orders.py` / `check_account.py` / `cancel_stuck_order.py` | Diagnostics |
| `strategy_log.csv` / `shadow_4asset_log.csv` / `shadow_buyhold_log.csv` | Daily logs, saved automatically by the scheduled workflows |

## Dashboard

`dashboard.py` runs for free on Streamlit Community Cloud and is connected to this repo, so it updates every time I push to main. It shows the current regime, the target exposure, the account value, the equity curves, a regime history table and a drawdown chart. The dollar values on the chart start from different amounts, so compare the percentage returns.

## Safety features

I added each of these after something actually went wrong while running it.

- **DRY_RUN mode.** `DRY_RUN=true python3 run_strategy_multi_asset.py` shows every action without sending any orders. I always test here first.
- **No overlapping runs.** A manual run can never run at the same time as the scheduled one. I added this after a manual test overlapped with the scheduled run and bought SPY twice in one day.
- **Duplicate order check.** Before sending an order, it checks whether there is already an open order for that symbol.
- **Rebalancing band (3%).** A position is only traded if it has moved more than 3% away from its target, to avoid tiny trades.
- **No stop loss (removed 2026-11-30).** The 8% per-position stop loss sold positions after a drop and the strategy bought them back the next day. In November 2026 it did this to QQQ, GLD and SPY, which cost more than it saved.

## Setup

```
pip install -r requirements.txt
```

You need `ALPACA_KEY` and `ALPACA_SECRET` as environment variables, pointing at an Alpaca paper trading account. Never a live account.

## Running it

```
# Preview only, no real orders
DRY_RUN=true python3 run_strategy_multi_asset.py

# The real thing (sends real paper orders)
python3 run_strategy_multi_asset.py

# Shadow trackers (never touch Alpaca, safe to run any time)
python3 run_shadow_4asset.py
python3 run_shadow_buyhold.py

# Evaluation
python3 audit_execution_lag.py
python3 evaluate_honest.py
```

In production, all three run automatically on weekdays through GitHub Actions (`.github/workflows/`) and save their own log updates.

## Known issues and what's still open

- **Logging bug in the shadow trackers (fixed 2026-10-03).** Both trackers added a row every time they ran and applied the latest return again, so weekends, holidays and repeat runs got counted extra in the benchmark curves. For example, on 2026-09-07 (Labor Day) Friday's -0.51% was counted again. Now they log one row per real trading day. Rows from before the fix are unreliable. Run `rebuild_shadow_buyhold_log.py` to repair the buy-and-hold log. `shadow_4asset_log.csv` is not repaired and should be treated as invalid.
- **The 4-asset shadow tracker is out of date.** It still uses 1.2x in calm regimes and has none of the live strategy's trend filter, circuit breaker or band, so it is no longer a fair comparison. I need to update it or remove it.
- **The live comparison is too short to mean anything.** From 2026-08-24 to 2026-11-30 (68 trading days) the live account lost 7.3%, the 5-ETF buy-and-hold shadow 4.4% and SPY 3.8%. Most of the gap came from holding 1.15-1.2x through the October-November decline and from the stop loss selling and buying back positions. Over the same days the V7 backtest lost 5.2%, so three months says little about any of them (`research/live_review.py`).
- **Backtest limits:** costs are one flat 5 bps per trade with no separate slippage or spread model, and the benchmark has no costs (see Costs and financing). Close-to-close timing stands in for next-morning fills. In the live strategy, one signal asset (SPY) drives all five.
- **The live strategy still decodes month by month (C).** Full-history decoding (D) was equal or better in every period and removes a known problem, but I haven't changed the live code yet. If I change it, I'll record the date, because it ends the clean out-of-sample record of the current version. Paper account only.
- I still haven't built a regime signal for TLT that takes interest rates into account.
- **The live strategy lowers risk, but it does not create alpha.** V7 (below) is the research answer to this; it is not live yet.

## How I worked

I chose the project, the questions and what to test, ran the code and checked the results. I used an AI tutor (Claude) to help me learn the methods and to debug the code.
