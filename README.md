# Regime-aware volatility targeting

A systematic multi-asset strategy that sizes its risk with a volatility target and uses Hidden Markov Models (HMMs) on the S&P 500 to step back when markets turn stressed. It is backtested from 2007 to today and validated on years never used in the research (2000–2006).

**[Dashboard](https://regime-strategy-paper-trading-fzwpl6qglsrh4k9jtbd4iq.streamlit.app)** · **[Paper (PDF)](docs/paper/v7_paper.pdf)** · **[Validation report (PDF)](docs/validation/v7_validation.pdf)**

This is a personal research and learning project, not financial advice.

## Two versions: V7.1 and V7.2

- **V7.1** uses one fixed setting (HMM brake on above 50%, bond rule at −0.25, XOM capped at 5%, 63-day weights, 20-day HMM window), chosen while looking at the whole history, so its backtest contains hindsight.
- **V7.2** keeps exactly the same rules and assets, but holds the **average portfolio of 216 settings**, so no setting is chosen from results. V7.2 is the current version; V7.1 is kept for comparison.

## Results at a glance

Trading at the next day's open, 5 bps trading costs, borrowing at the T-bill rate + 2.25%. Sharpe ratios use a zero risk-free rate.

| 2008–now | CAGR | Sharpe | Max drawdown | Calmar | Worst year | $100k became |
|---|---|---|---|---|---|---|
| **Walk-forward path** (every setting re-chosen each January from past data only) | 10.8% | 1.03 | −17.4% | 0.62 | −12.1% | $691k |
| **V7.2** (average of 216 settings, none chosen from results) | 11.0% | 1.06 | −14.5% | 0.76 | −9.3% | $717k |
| V7.1 (one setting, chosen with hindsight) | 12.1% | 1.14 | −13.0% | 0.93 | −5.9% | $862k |
| S&P 500 (SPY) | 10.9% | 0.62 | −51.9% | 0.21 | −36.8% | $711k |

- **The honest numbers are the first two rows.** V7.1's backtest looks better because its settings were picked while looking at the whole history; that hindsight was worth about 0.1 Sharpe and 2–4 points of drawdown.
- **Similar return to the S&P 500 with a third of the drawdown.** In 2008, with settings chosen before 2008, the walk-forward lost 7.6% while the S&P 500 lost 37%.
- **On years never studied (Dec 2000–2006)** V7.2 earned 8.3% a year with Sharpe 0.88 and a −17.7% max drawdown; the S&P 500 earned 2.9% with Sharpe 0.25 and −42%.
- **Alpha of 6.9% a year** against the S&P 500 (2007–now, t-stat 3.95, rf = 0) at a beta of 0.35.

## How V7.2 works

Every evening after the US close, V7.2 computes tomorrow's portfolio; trades happen at the next open.

1. **What to hold.** SPY, QQQ, GLD, TLT and XOM, each weighted by 1 / its volatility and refreshed monthly, so calmer assets get more weight. XOM is capped.
2. **Bonds only when they hedge.** A bond rule holds TLT only while its 63-day correlation with SPY is below a threshold.
3. **How much to hold.** Exposure = 9% target volatility ÷ the mix's 63-day volatility, between 0x and a hard cap of 2x. Money not invested sits in T-bills; above 1x the account borrows.
4. **HMM stress brake.** A 3-state Gaussian HMM on SPY's daily returns and volatility, refit every month on past data only. When the probability of stress rises above a threshold, the target is halved until it falls below 4%.
5. **HMM re-entry.** When the HMM expects lower volatility than the past 63 days show, exposure comes back sooner after a crisis.
6. **Ensemble.** Rules 1, 2 and 4 have settings with no single right value. V7.2 computes its portfolio under **all 216 combinations** (weight window 63 or 126 days; XOM cap 0, 5 or 10%; bond rule off, 0, −0.25 or −0.5; brake on above 30, 50 or 70%; HMM window 10, 20 or 40 days) and holds their **average**. Nothing is chosen from results. When the settings agree, V7.2 acts fully; when they disagree, it acts partly. "Bond rule off" means that version always holds TLT, whatever the correlation.

## What is hindsight and what is not

| Choice | Verdict | Evidence |
|---|---|---|
| 63-day volatility window, 4% brake exit | **Not hindsight** | A process using only past data chose them in every year |
| Brake level, weight window, HMM window | Mild | Past data drifted between values; V7.2 averages all of them |
| Bond-rule threshold (−0.25), XOM 5% cap | **Hindsight** (in V7.1) | Past data mostly preferred no bond rule and no XOM; V7.2 averages several values instead |
| 9% volatility target, 2x cap | A risk choice, not fitted | Higher targets add return and drawdown in proportion |
| **The asset list** | **Partly hindsight** | QQQ was the worst asset of 2001–06; a 2007 investor would not have picked it. But V7.1's rules on SPY + TLT alone reach the same Sharpe (1.14, 2008–now) |
| **The design** (vol targeting + HMM brake) | **Cannot be fully removed** | It was built while studying 2007–2026; the 2000–06 holdout is its only fully independent test |

## How I tested it

- **Look-ahead audit.** Every portfolio was recomputed with all later data removed (and every HMM refit on data up to that day) on dates including September 2008, March 2020 and November 2026: identical results.
- **Strict walk-forward.** Each January from 2008, all 1,296 setting combinations were re-scored on data from 2004 to the year before, and the best traded that year (the first row of the table above).
- **Monthly re-fit.** The same, re-chosen every month from December 2000. On identical years V7.2 matched its Sharpe with a smaller drawdown (2002–now: 1.10 and −14.6% vs 1.08 and −17.4%).
- **Holdout.** December 2000–2006, years none of the research used (gold futures before GLD existed, long-bond returns rebuilt from the 30-year yield before TLT).
- **Asset-list tests.** Other lists, a 2007 investor's past winners, and each slot (bonds, metals, energy) filled with alternatives.
- **Statistics and Monte Carlo.** Sharpe higher than the S&P 500's with p = 0.007 (2007–now); in 5,000 simulated ten-year periods a drawdown worse than −20% occurs in about 13% of paths (S&P 500: 96%).

## What did not work

Each idea was tested and dropped because it did not improve the risk-adjusted result: more assets and other weighting schemes; other timing signals (VIX, credit spreads, trend, the 200-day average); intraday trading and stops; whole-portfolio stop rules; picking the best setting from past data instead of averaging them; refitting more often.

## Risks and limitations

- **Slow bear markets.** The strategy loses most when markets decline steadily without volatility spikes (2001, 2022): the brake rarely switches on.
- **Sudden crashes.** It reacts at the next open; at peak exposure (2x) a 1987-style overnight crash would cost roughly 30%.
- **More return costs more drawdown.** Each extra 1% of volatility target adds about 0.5–1% a year and 1.5–2 points of drawdown (paper, Table 12).
- **Model assumptions.** Results depend on the assumed trading costs (5 bps) and borrowing rate (T-bill + 2.25%).

## Project history

- **Version 1–2 (Aug–Dec 2026):** the HMM's regime label switched an equal-weight portfolio between 1x and 0x. It matched buy-and-hold on return and Sharpe and only reduced drawdowns. Archived in `archive/v2/`.
- **V7.1 (December 2026):** rebuilt around a research package (`qlab/`): data store, signals, a next-open backtest engine and portfolio construction; one fixed setting.
- **V7.2 (4 December 2026):** after the hindsight validation, the average of 216 settings replaces the one setting chosen with hindsight.

## Repository

| Path | Contents |
|---|---|
| `run_v7.py` | Daily run: computes the day's V7.2 target portfolio (dry run by default) |
| `qlab/` | Research package: data store, signals (HMM, bond rule, volatility), backtest engine, portfolio, strategies (`vol_target.py` holds V7.1 and the V7.2 ensemble) |
| `research/` | Paper builder, full report, look-ahead audit, dashboard data export |
| `dashboard.py`, `dashboard_chart.py` | Streamlit dashboard with TradingView Lightweight Charts |
| `docs/paper/` | The paper (LaTeX source, figures, tables) |
| `docs/validation/` | The validation report |
| `docs/V7_report.pdf` | The earlier full report (V7.1) |
| `archive/v2/` | Previous strategy |

```
pip install -r requirements-v7.txt                # exact versions (Python 3.11)
python run_v7.py --equity 100000                  # dry run without a broker
python research/paper_assets.py                   # rebuild the paper's figures and tables
streamlit run dashboard.py                        # dashboard locally
```

## How I worked

I chose the project, the research questions and what to test, followed every analysis, and made the decisions about the strategy. AI (Claude) helped with the code and the write-up.
