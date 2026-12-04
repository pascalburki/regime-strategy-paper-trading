# Regime-aware volatility targeting

A systematic multi-asset strategy that sizes its risk with a volatility target and uses Hidden Markov Models (HMMs) on the S&P 500 to step back when markets turn stressed. It is backtested from 2007 to today, validated on years never used in the research (2000–2006), and trades automatically every weekday on an Alpaca **paper** account (no real money).

**[Live dashboard](https://regime-strategy-paper-trading-fzwpl6qglsrh4k9jtbd4iq.streamlit.app)** · **[Paper (PDF)](docs/paper/v7_paper.pdf)** · **[Validation report (PDF)](docs/validation/v7_validation.pdf)**

This is a personal research and learning project, not financial advice.

## Results at a glance

Trading at the next day's open, 5 bps trading costs, borrowing at the T-bill rate + 2.25%. Sharpe ratios use a zero risk-free rate.

| 2008–now | CAGR | Sharpe | Max drawdown | Calmar | Worst year | $100k became |
|---|---|---|---|---|---|---|
| **Walk-forward path** (every setting re-chosen each January from past data only) | 10.8% | 1.03 | −17.4% | 0.62 | −12.1% | $691k |
| **V7 as traded** (ensemble of 216 settings, none chosen from results) | 11.0% | 1.06 | −14.5% | 0.76 | −9.3% | $717k |
| V7-F (one setting, chosen with hindsight) | 12.1% | 1.14 | −13.0% | 0.93 | −5.9% | $862k |
| S&P 500 (SPY) | 10.9% | 0.62 | −51.9% | 0.21 | −36.8% | $711k |

- **The honest numbers are the first two rows.** V7-F's backtest looked better because its settings were picked while looking at the whole history; that hindsight was worth about 0.1 Sharpe and 2–4 points of drawdown.
- **Similar return to the S&P 500 with a third of the drawdown.** In 2008, with settings chosen before 2008, the walk-forward lost 7.6% while the S&P 500 lost 37%.
- **On years never studied (Dec 2000–2006)** V7 earned 8.3% a year with Sharpe 0.88 and a −17.7% max drawdown; the S&P 500 earned 2.9% with Sharpe 0.25 and −42%.
- **Alpha of 6.9% a year** against the S&P 500 (t-stat 4.0, rf = 0) at a beta of 0.35.

## How V7 works

Every evening after the US close, V7 decides tomorrow's portfolio; the orders fill at the next open.

1. **What to hold.** SPY, QQQ, GLD, TLT and XOM, each weighted by 1 / its volatility and refreshed monthly, so calmer assets get more weight. XOM is capped.
2. **Bonds only when they hedge.** A bond rule holds TLT only while its 63-day correlation with SPY is below a threshold.
3. **How much to hold.** Exposure = 9% target volatility ÷ the mix's 63-day volatility, between 0x and a hard cap of 2x. Money not invested sits in T-bills; above 1x the account borrows.
4. **HMM stress brake.** A 3-state Gaussian HMM on SPY's daily returns and volatility, refit every month on past data only. When the probability of stress rises above a threshold, the target is halved until it falls below 4%.
5. **HMM re-entry.** When the HMM expects lower volatility than the past 63 days show, exposure comes back sooner after a crisis.
6. **Ensemble.** Rules 1, 2 and 4 have settings with no single right value. V7 computes its portfolio under **all 216 combinations** (weight window 63 or 126 days; XOM cap 0, 5 or 10%; bond rule off, 0, −0.25 or −0.5; brake on above 30, 50 or 70%; HMM window 10, 20 or 40 days) and trades their **average**. Nothing is chosen from results. When the settings agree, V7 acts fully; when they disagree, it acts partly. "Bond rule off" means that version always holds TLT, whatever the correlation.

## What is hindsight and what is not

| Choice | Verdict | Evidence |
|---|---|---|
| 63-day volatility window, 4% brake exit | **Not hindsight** | A process using only past data chose them in every year |
| Brake level, weight window, HMM window | Mild | Past data drifted between values; V7 now averages all of them |
| Bond-rule threshold (−0.25), XOM 5% cap | **Hindsight** | Past data mostly preferred no bond rule and no XOM; V7 now averages several values instead |
| 9% volatility target, 2x cap | A risk choice, not fitted | Higher targets add return and drawdown in proportion |
| **The asset list** | **Partly hindsight** | QQQ was the worst asset of 2001–06; a 2007 investor would not have picked it. But V7's rules on SPY + TLT alone reach the same Sharpe (1.14, 2008–now) |
| **The design** (vol targeting + HMM brake) | **Cannot be fully removed** | It was built while studying 2007–2026; the 2000–06 holdout and the live paper record are its only fully independent tests |

## How I tested it

- **Look-ahead audit.** Every portfolio was recomputed with all later data removed (and every HMM refit on data up to that day) on dates including September 2008, March 2020 and November 2026: identical results.
- **Strict walk-forward.** Each January from 2008, all 1,296 setting combinations were re-scored on data from 2004 to the year before, and the best traded that year (the first row of the table above).
- **Monthly re-fit.** The same, re-chosen every month from December 2000. On identical years the ensemble matched its Sharpe with a smaller drawdown (2002–now: 1.10 and −14.6% vs 1.08 and −17.4%).
- **Holdout.** December 2000–2006, years none of the research used (gold futures before GLD existed, long-bond returns rebuilt from the 30-year yield before TLT).
- **Asset-list tests.** Other lists, a 2007 investor's past winners, and each slot (bonds, metals, energy) filled with alternatives.
- **Statistics and Monte Carlo.** Sharpe higher than the S&P 500's with p = 0.007 (2007–now); in 5,000 simulated ten-year periods a drawdown worse than −20% occurs in about 13% of paths (S&P 500: 96%).

## What did not work

Each idea was tested with a walk-forward or a holdout and dropped because it did not improve the risk-adjusted result: more assets and other weighting schemes (including principal-component risk parity); other timing signals (VIX, credit spreads, trend, the 200-day average); momentum rotation and momentum tilts; short-term dip buying and intraday trading; shorting assets in downtrends; per-asset brakes; other hedges (metals, currencies, defensive stocks, the dollar: it only helped in the dollar's strong years); picking the best setting from past data instead of averaging them; refitting more often.

## Risks and limitations

- **Slow bear markets.** V7 loses most when markets decline steadily without volatility spikes (2001, 2022): the brake rarely switches on.
- **Sudden crashes.** V7 reacts at the next open; at peak exposure (2x) a 1987-style overnight crash would cost roughly 30%.
- **More return costs more drawdown.** Each extra 1% of volatility target adds about 0.5% a year and 1.5–2 points of drawdown.
- **Paper vs real.** The paper account may not charge margin interest, and fills can differ from real fills. Real money would start small and at a 1x cap.

## Live paper trading

V7 trades a $100,000 Alpaca paper account through a GitHub Actions workflow every weekday after the US close (main run 21:45 UTC, backups at 23:30 and 01:30 UTC that stop by themselves if the day is already traded). Each run logs the day's signals and holdings to `logs/v7_daily.csv` and every fill to `logs/v7_trades.csv`; the dashboard reads both.

Safety checks before any order: fresh data and up-to-date HMMs, weights within their caps, no duplicate run on the same signals, no orders left open, a one-day turnover limit, buys scaled to the available buying power, and a `HALT` file as a manual kill switch.

A **shadow log** (`run_v8_shadow.py`) records, without trading, what V7-F (fixed settings), V7 at a 1x cap and several research variants would hold each day, so they can be compared with the live account.

## Project history

- **Version 1–2 (Aug–Dec 2026, live on paper):** the HMM's regime label switched an equal-weight portfolio between 1x and 0x. It matched buy-and-hold on return and Sharpe and only reduced drawdowns, and lost 7.3% in three months live. Archived in `archive/v2/`.
- **V7 (December 2026):** rebuilt around a research package (`qlab/`): data store, signals, a next-open backtest engine and portfolio construction.
- **V7 ensemble (4 December 2026):** after the hindsight validation, V7 trades the average of 216 settings instead of one setting chosen with hindsight.

## Repository

| Path | Contents |
|---|---|
| `run_v7.py` | Daily order planner: dry run by default, live with `--live` |
| `run_v8_shadow.py` | Daily shadow log (no orders) |
| `qlab/` | Research package: data store, signals (HMM, bond rule, volatility), backtest engine, portfolio, strategies (`vol_target.py` holds V7 and its ensemble) |
| `research/` | Paper builder, full report, look-ahead audit, dashboard data export |
| `dashboard.py`, `dashboard_chart.py` | Streamlit dashboard with TradingView Lightweight Charts |
| `docs/paper/` | The paper (LaTeX source, figures, tables) |
| `docs/validation/` | The validation report |
| `docs/V7_report.pdf` | The earlier full report (V7-F) |
| `logs/` | Live trading and shadow logs |
| `archive/v2/` | Previous strategy, its logs and workflows |
| `tools/` | Alpaca account and order checks |

```
pip install -r requirements-v7.txt                # exact versions (Python 3.11)
python run_v7.py --equity 100000                  # dry run without a broker
python research/paper_assets.py                   # rebuild the paper's figures and tables
streamlit run dashboard.py                        # dashboard locally
```

Alpaca paper keys go in a git-ignored `.env` file (`ALPACA_V7_KEY`, `ALPACA_V7_SECRET`) and, for the scheduled run, in the repository's Actions secrets.

## How I worked

I chose the project, the research questions and what to test, followed every analysis, and made the decisions about the strategy. AI (Claude) helped with the code and the write-up.
