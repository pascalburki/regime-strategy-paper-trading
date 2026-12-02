import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics
from qlab.strategies import hmm_vol_bands as strat

warnings.filterwarnings("ignore")

PERIODS = [("FULL 2007-now", ("2007-02-01", None)), ("2007-2020", ("2007-02-01", "2020-12-31")),
           ("2021-now", ("2021-01-01", None))]
YEARS = ["2008", "2009", "2011", "2018", "2020", "2022", "2025"]
COLORS = {"SPY": "#2f6fdb", "QQQ": "#7a5af8", "GLD": "#c99a06", "TLT": "#1f9e89", "XOM": "#e4572e"}
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"


def row(r, rf0, res=None, period=None):
    x = analytics.window(r, period)
    s = analytics.stats(x, rf0.reindex(x.index))
    out = {"Sharpe (rf=0)": s["Sharpe rf=0"], "CAGR": s["CAGR"], "Vol": x.std() * np.sqrt(252), "MaxDD": s["MaxDD"],
           "Calmar": s["Calmar"]}
    if res is not None:
        out["Avg exposure"] = analytics.window(res.exposure, period).mean()
        out["Turnover/yr"] = analytics.window(res.turnover, period).mean() * 252
    return out


def main():
    pd.options.display.width = 220
    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    res = strat.run(cfg, market, hmm)
    old = strat.run(cfg.but(cut_exit=cfg.cut_line), market, hmm)
    spx = market.ret["SPY"].reindex(res.returns.index)
    rf0 = pd.Series(0.0, index=res.returns.index)

    print(f"Rule G (default): HMM 20d vol forecast; 1.5x when {cfg.buy_line:.0%}-{cfg.cut_line:.0%} for {cfg.persist}d; "
          f"0.5x above {cfg.cut_line:.0%} until below {cfg.cut_exit:.0%}; execution {cfg.execution}")
    print("Benchmark: SPX = SPY buy & hold 100% (dividends reinvested). Sharpe with rf = 0.\n")
    for pname, period in PERIODS:
        t = pd.DataFrame({"Rule G": row(res.returns, rf0, res, period),
                          "Rule G before (leave cut at 30%)": row(old.returns, rf0, old, period),
                          "SPX buy & hold": row(spx, rf0, None, period)}).T
        print(f"--- {pname} ---")
        print(t.to_string(float_format=lambda x: f"{x:.3f}"))
        print()
    yr = pd.DataFrame({y: {"Rule G": (1 + analytics.window(res.returns, (f"{y}-01-01", f"{y}-12-31"))).prod() - 1,
                           "SPX": (1 + analytics.window(spx, (f"{y}-01-01", f"{y}-12-31"))).prod() - 1} for y in YEARS})
    print("Calendar-year returns:")
    print(yr.to_string(float_format=lambda x: f"{x:+.1%}"))
    print("\nBlock bootstrap, Sharpe (rf=0) of Rule G minus SPX:")
    for pname, period in PERIODS:
        b = analytics.compare(res.returns, spx, rf0, period)
        print(f"  {pname}: {b['diff']:+.3f} (95% range {b['lo']:+.3f} to {b['hi']:+.3f}), Rule G ahead in {b['ahead']:.0%} of paths")

    w = res.holdings[list(cfg.assets)]
    print("\nAverage holdings (share of equity): " + ", ".join(f"{a} {w[a].mean():.1%}" for a in cfg.assets)
          + f", gross {w.sum(axis=1).mean():.2f}x")
    plot(market, res, spx, cfg)


def plot(market, res, spx, cfg):
    idx = res.holdings.index
    spy = market.close["SPY"].reindex(idx)
    W = res.holdings[list(cfg.assets)]
    gross = W.sum(axis=1)
    eq = pd.DataFrame({"Rule G": (1 + res.returns).cumprod(), "SPX buy & hold": (1 + spx).cumprod()})

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 11), sharex=True,
                                        gridspec_kw={"height_ratios": [1.4, 1.1, 0.9], "hspace": 0.12})
    ax1.plot(spy.index, spy.values, color=INK, lw=1.1)
    lo, hi = spy.min() * 0.95, spy.max() * 1.05
    ax1.set_yscale("log")
    ax1.fill_between(idx, lo, hi, where=gross > 1.2, color="#2da44e", alpha=0.18, lw=0, step="post", label="1.5x (buy)")
    ax1.fill_between(idx, lo, hi, where=gross < 0.75, color="#cf222e", alpha=0.15, lw=0, step="post", label="0.5x (cut)")
    ax1.set_ylim(lo, hi)
    ax1.set_title("SPX (SPY) with Rule G exposure", loc="left", color=INK, fontsize=12)
    ax1.legend(frameon=False, loc="upper left", fontsize=9)

    ax2.stackplot(idx, *[W[a].clip(lower=0).values for a in cfg.assets], colors=[COLORS[a] for a in cfg.assets],
                  labels=list(cfg.assets), alpha=0.85, linewidth=0)
    ax2.plot(idx, gross.values, color=INK, lw=0.9, label="gross exposure")
    ax2.axhline(1.0, color=MUTED, lw=0.8, ls="--")
    ax2.set_ylim(0, 1.6)
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax2.set_title("Portfolio holdings, share of equity (above 100% = borrowed; gap below = BIL / cash)", loc="left",
                  color=INK, fontsize=11)
    ax2.legend(frameon=False, loc="upper left", ncol=6, fontsize=9)

    ax3.plot(eq.index, eq["Rule G"], color="#2f6fdb", lw=1.3, label="Rule G")
    ax3.plot(eq.index, eq["SPX buy & hold"], color=MUTED, lw=1.1, label="SPX buy & hold")
    ax3.set_yscale("log")
    ax3.set_title("Growth of $1 (log scale)", loc="left", color=INK, fontsize=11)
    ax3.legend(frameon=False, loc="upper left", fontsize=9)
    for ax in (ax1, ax2, ax3):
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    ax3.xaxis.set_major_locator(mdates.YearLocator(2))
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    out = os.path.join(ROOT, "results", "rule_g_exposure.png")
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
