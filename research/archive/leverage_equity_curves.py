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
from qlab import analytics, engine
from qlab.data import load_market
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")
TARGETS = [0.06, 0.08, 0.10, 0.12, 0.14, 0.16]
COLS = {0.06: "#1a7f37", 0.08: "#4fa95b", 0.10: "#2f6fdb", 0.12: "#8250df", 0.14: "#e4572e", 0.16: "#cf222e"}
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"


def stats(r, per=(None, None)):
    x = analytics.window(r, per)
    s = analytics.stats(x, x * 0)
    return s["CAGR"], s["Sharpe rf=0"], s["MaxDD"], s["Calmar"]


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.axvline(pd.Timestamp("2020-01-01"), color=INK, lw=0.7, ls=":")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def main():
    cfg = vt.Config()
    market = load_market(cfg.assets, cfg.cash, start=cfg.data_start, borrow_spread=0.0225, refresh=False)
    _, hmm = vt.load(cfg, refresh=False)
    runs = {}
    for t in TARGETS:
        c = cfg.but(target_vol=t, max_exposure=2.0 if t > 0.06 else cfg.max_exposure)
        runs[t] = engine.run(vt.build_targets(c, market, hmm), market, c.execution, c.band_pct / len(c.assets), c.cost_bps)
    idx = runs[0.06].returns.index
    spx = market.ret["SPY"].reindex(idx)
    sc, ss, sd, scal = stats(spx)

    fig = plt.figure(figsize=(16, 22))
    gs = fig.add_gridspec(6, 2, height_ratios=[2.4, 1.0, 1.25, 1.25, 1.25, 0.05], hspace=0.32, wspace=0.12)
    a = fig.add_subplot(gs[0, :])
    for t in TARGETS:
        cg, sh, dd, cal = stats(runs[t].returns)
        c = 100000 * (1 + runs[t].returns).cumprod()
        a.plot(c.index, c, color=COLS[t], lw=1.4, label=f"V7 {t:.0%} target: CAGR {cg:.1%} (after 2020 {stats(runs[t].returns, ('2020-01-01', None))[0]:.1%}), Sharpe {sh:.2f}, max DD {dd:.0%}, Calmar {cal:.2f}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
        a.annotate(f"{t:.0%}", (c.index[-1], c.iloc[-1]), textcoords="offset points", xytext=(6, -3), fontsize=9, color=COLS[t])
    c = 100000 * (1 + spx).cumprod()
    a.plot(c.index, c, color=MUTED, lw=1.6, label=f"SPX: CAGR {sc:.1%} (after 2020 {stats(spx, ('2020-01-01', None))[0]:.1%}), Sharpe {ss:.2f}, max DD {sd:.0%}, Calmar {scal:.2f}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
    a.annotate("SPX", (c.index[-1], c.iloc[-1]), textcoords="offset points", xytext=(6, -3), fontsize=9, color=MUTED)
    a.set_yscale("log")
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a.legend(frameon=False, fontsize=9, loc="upper left")
    a.set_title("V7 equity curves by vol target (exposure capped at 2x, borrowing at T-bill + 2.25% ≈ Alpaca 6.25%), Sharpe rf = 0", loc="left", color=INK, fontsize=12.5)
    a.xaxis.set_major_locator(mdates.YearLocator(1))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    style(a)

    a = fig.add_subplot(gs[1, :])
    for t in TARGETS:
        c = (1 + runs[t].returns).cumprod()
        a.plot(c.index, c / c.cummax() - 1, color=COLS[t], lw=0.8)
    c = (1 + spx).cumprod()
    a.plot(c.index, c / c.cummax() - 1, color=MUTED, lw=0.9)
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.set_title("Drawdown from previous peak (all targets and SPX)", loc="left", color=INK, fontsize=11)
    a.xaxis.set_major_locator(mdates.YearLocator(1))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    style(a)

    for i, t in enumerate(TARGETS):
        a = fig.add_subplot(gs[2 + i // 2, i % 2])
        r = runs[t].returns
        cg, sh, dd, cal = stats(r)
        c = 100000 * (1 + r).cumprod()
        s = 100000 * (1 + spx).cumprod()
        a.plot(s.index, s, color=MUTED, lw=1.0, label="SPX")
        a.plot(c.index, c, color=COLS[t], lw=1.3, label=f"V7 {t:.0%}")
        a.fill_between(c.index, c, s, where=(c >= s).to_numpy(), color=COLS[t], alpha=0.12, lw=0)
        a.fill_between(c.index, c, s, where=(c < s).to_numpy(), color=MUTED, alpha=0.12, lw=0)
        a.set_yscale("log")
        a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
        e = runs[t].holdings.drop(columns="CASH").sum(axis=1).mean()
        a.set_title(f"{t:.0%} target: CAGR {cg:.1%} vs SPX {sc:.1%}\nmax DD {dd:.0%} vs {sd:.0%} | Sharpe {sh:.2f} | avg exposure {e:.2f}x",
                    loc="left", color=INK, fontsize=9.5)
        a.legend(frameon=False, fontsize=8.5, loc="upper left")
        a.xaxis.set_major_locator(mdates.YearLocator(3))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        style(a)
    out = os.path.join(ROOT, "results", "leverage_equity_curves.png")
    fig.savefig(out, dpi=105, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
