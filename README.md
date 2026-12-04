# Regime-aware volatility targeting

A systematic multi-asset strategy that sizes its risk with a volatility target and uses a Hidden Markov Model (HMM) on the S&P 500 to step back when markets turn stressed. It is backtested from 2007 to today and trades automatically every weekday on an Alpaca **paper** account (no real money).

**[Live dashboard](https://regime-strategy-paper-trading-fzwpl6qglsrh4k9jtbd4iq.streamlit.app)** · **[Paper (PDF, 6 pages)](docs/paper/v7_paper.pdf)** · **[Full report (PDF)](docs/V7_report.pdf)**

On the dashboard, the comparison chart puts the same $100k into V7, the S&P 500 and each asset at the left edge of whatever period you look at, so you can see directly which did better.

This is a personal research and learning project, not financial advice.

## Results at a glance

Backtest 2007–2026, trading at the next day's open, with 5 bps trading costs and borrowing at the T-bill rate + 2.25%. Sharpe ratios use a zero risk-free rate.

| | CAGR | Sharpe | Max drawdown | Calmar | Worst year | $100k became |
|---|---|---|---|---|---|---|
| **V7** | 12.1% | 1.14 | −13.0% | 0.94 | −5.9% | $966k |
| V7, settings re-chosen each year from past data only | 11.6% | 1.09 | −13.0% | 0.89 | −5.9% | $879k |
| S&P 500 (SPY) | 10.6% | 0.61 | −55.2% | 0.19 | −36.8% | $732k |

- **Smoother, not just higher.** V7 fell 6% in 2008 while the S&P 500 fell 37%, and its realized volatility is about half the market's (10.5% vs 19.6%).
- **Alpha of 7.9% a year** against the S&P 500 (t-stat 4.4, rf = 0) at a beta of 0.35.
- **Not a sure thing.** June–December 2026 was one of its weakest six-month stretches (−7.9%, about 1 in 70), when stocks and gold fell together.

## How V7 works

Every evening after the US close, V7 decides tomorrow's portfolio; the orders fill at the next open.

1. **What to hold.** SPY, QQQ, GLD, TLT and XOM, each weighted by 1 / its 63-day volatility and refreshed monthly, so calmer assets get more weight. XOM is capped at 5%.
2. **Bonds only when they hedge.** TLT is held only while its 63-day correlation with SPY is below −0.25.
3. **How much to hold.** Exposure = 9% target volatility ÷ the mix's recent volatility, between 0x and a hard cap of 2x. Money not invested sits in T-bills; above 1x the account borrows.
4. **HMM stress brake.** A 3-state Gaussian HMM on SPY's daily returns and volatility, refit every month on past data only. When the probability of the stress state rises above 50%, the target is halved until it falls back below 4%.
5. **HMM re-entry.** When the HMM expects lower volatility than the past 63 days show, the strategy adds exposure back sooner after a crisis.

## How I tested it

- **Look-ahead audit.** Every signal was recomputed with all later data removed, on 26 dates including September 2008 and March 2020. The results were identical, and a target set at day t's close only affects returns from day t+1.
- **Walk-forward.** The settings were re-chosen each January from past data only. This is the honest estimate, because the default settings were picked while looking at the whole history.
- **Stability.** 84% of 116 nearby settings land within 0.05 Sharpe of the chosen one; no result depends on one lucky parameter.
- **Statistics.** Sharpe Z-score 4.9; Sharpe higher than the S&P 500's with p = 0.003; a deflated Sharpe that accounts for about 500 tried settings.
- **Monte Carlo.** In 5,000 simulated 10-year periods the median $100k becomes about $317k (S&P 500: $278k); a drawdown worse than −20% occurs in about 10% of paths (S&P 500: 96%).
- **Stress tests.** A sudden 1987-style crash on the riskiest day of the backtest, exposure caps from 1x to 2x, and the "everything falls together" scenario of 2026.

## What did not work

Every idea below was tested with a walk-forward and a bootstrap, and dropped because it lowered the risk-adjusted result:

- More assets (international stocks, other bonds, commodities, TIPS, credit) and other weighting schemes.
- Other timing signals instead of or on top of the HMM: VIX term structure, VIX level, volatility risk premium, credit spreads, the 200-day average.
- Intraday trading and intraday stop-losses (stocks tend to rebound by the close after a large intraday drop).
- Cutting exposure when the whole portfolio falls, a boost after the brake switches off, and dropping bonds entirely.

The one dependable way to lose less in bad periods is to take less risk: a 7% target gives a −9.8% max drawdown at 9.9% a year.

## Risks and limitations

- **Sudden crashes.** V7 reacts at the next open. At peak exposure a 1987-style overnight crash would cost about 31%, more than the market itself.
- **Hindsight in the asset list.** QQQ and gold were two of the best assets of the period.
- **The bond rule** gets most of its benefit from its 63-day window.
- **Paper vs real.** The paper account may not charge margin interest, and fills can differ from real fills.

## Live paper trading

V7 trades a $100,000 Alpaca paper account through a GitHub Actions workflow every weekday after the US close. Each run logs the day's signals and holdings to `logs/v7_daily.csv` and every fill to `logs/v7_trades.csv`; the dashboard reads both.

Safety checks before any order: fresh data from the latest closed session, weights within their caps, no duplicate run on the same signals, no orders left open, a one-day turnover limit, buys scaled to the available buying power, and a `HALT` file as a manual kill switch.

## Project history

- **Version 1–2 (Aug–Dec 2026, live on paper):** the HMM's regime label switched an equal-weight portfolio between 1x and 0x. Careful re-testing showed it matched buy-and-hold on return and Sharpe and only reduced drawdowns, and live trading lost 7.3% in three months. It is archived in `archive/v2/`.
- **V7 (December 2026):** rebuilt around a research package (`qlab/`) with a reusable data store, signals, a next-open backtest engine and portfolio construction, and taken live after the checks above.

## Repository

| Path | Contents |
|---|---|
| `run_v7.py` | Daily order planner: dry run by default, live with `--live` |
| `qlab/` | Research package: data store, signals (HMM, bond rule, volatility), backtest engine, portfolio and strategies |
| `research/` | Full report (`v7_report.py`), look-ahead audit, protection tests, dashboard data export |
| `dashboard.py`, `dashboard_chart.py` | Streamlit dashboard with TradingView Lightweight Charts |
| `docs/paper/` | The 6-page paper (LaTeX source, figures, tables; rebuilt by `research/paper_assets.py`) |
| `docs/V7_report.pdf` | The full report |
| `logs/` | Live trading logs |
| `archive/v2/` | Previous strategy, its logs and workflows |
| `tools/` | Alpaca account and order checks |

```
pip install -r requirements-v7.txt                # exact versions (Python 3.11)
python run_v7.py --equity 100000                  # dry run without a broker
python research/v7_report.py                      # rebuild the full report
streamlit run dashboard.py                        # dashboard locally
```

Alpaca paper keys go in a git-ignored `.env` file (`ALPACA_V7_KEY`, `ALPACA_V7_SECRET`) and, for the scheduled run, in the repository's Actions secrets.

## How I worked

I chose the project, the research questions and what to test, followed every analysis, and made the decisions about the strategy. AI (Claude) helped with the code and the write-up.
