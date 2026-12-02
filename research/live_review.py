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
from qlab.strategies import catalog
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"


def main():
    pd.options.display.width = 220
    log = pd.read_csv(os.path.join(ROOT, "strategy_log.csv"), parse_dates=["date"])
    live = log.groupby("date").last()
    eq = live["equity"]
    start, end = eq.index[0], eq.index[-1]
    bh = pd.read_csv(os.path.join(ROOT, "shadow_buyhold_log.csv"), parse_dates=["date"]).groupby("date").last()["equity"]
    s4 = pd.read_csv(os.path.join(ROOT, "shadow_4asset_log.csv"), parse_dates=["date"]).groupby("date").last()["equity"]

    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=False)
    v7 = vt.run(cfg, market, hmm)
    v6 = catalog.run("V6", market, hmm)
    days = market.index[(market.index > start) & (market.index <= end)]
    curves = {
        "Live paper account": eq / eq.iloc[0],
        "Shadow buy & hold (5 ETFs)": bh / 100000,
        "Shadow 4-asset": s4 / 100000,
        "SPX (SPY total return)": (1 + market.ret["SPY"].reindex(days)).cumprod(),
        "V7 backtest, same days": (1 + v7.returns.reindex(days)).cumprod(),
        "V6 backtest, same days": (1 + v6.returns.reindex(days)).cumprod(),
    }
    print(f"=== Live period {start.date()} to {end.date()} ({len(days)} trading days) ===")
    rows = {}
    for n, c in curves.items():
        c = c.dropna()
        r = c.pct_change().dropna()
        rows[n] = {"total return": c.iloc[-1] / (c.iloc[0] if n.startswith("Live") else 1.0) - 1,
                   "max drawdown": (c / c.cummax() - 1).min(), "daily vol (ann.)": r.std() * np.sqrt(252)}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:+.2%}"))

    print("\nLive regime labels vs the research HMM (p_stress) over the live period:")
    h = hmm.reindex(days).ffill()
    lab = live["regime"].reindex(days).ffill()
    tab = pd.DataFrame({"live regime": lab, "live target": live["target_exposure"].reindex(days).ffill(),
                        "research p_stress": h["p_stress"], "research HMM vol": h["fvol"],
                        "V7 exposure": v7.holdings.drop(columns="CASH").sum(axis=1).reindex(days), "SPY day": market.ret["SPY"].reindex(days)})
    print(tab["live regime"].value_counts().to_string())
    print(tab.resample("W").last().to_string(float_format=lambda v: f"{v:.2f}"))

    pos = pd.read_csv(os.path.join(ROOT, "positions_log.csv"), parse_dates=["date"]).set_index("date")
    w = pos.drop(columns="equity").div(pos["equity"], axis=0)
    print("\nLive weights from positions_log (share of equity):")
    print(w.to_string(float_format=lambda v: f"{v:.0%}"))

    print("\nWhat cost the live account most: day-by-day gap to the 5-ETF shadow buy & hold")
    lr = eq.pct_change()
    br = bh.reindex(eq.index).pct_change()
    gap = (lr - br).dropna()
    print(gap.sort_values().head(8).to_string(float_format=lambda v: f"{v:+.2%}"))
    print(f"Cumulative gap: {(1 + lr.dropna()).prod() / (1 + br.dropna()).prod() - 1:+.2%}")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.1})
    cols = {"Live paper account": "#cf222e", "Shadow buy & hold (5 ETFs)": "#bf8700", "Shadow 4-asset": "#8250df",
            "SPX (SPY total return)": MUTED, "V7 backtest, same days": "#1a7f37", "V6 backtest, same days": "#2f6fdb"}
    for n, c in curves.items():
        c = c.dropna()
        if not n.startswith("Live") and not n.startswith("Shadow"):
            c = pd.concat([pd.Series([1.0], index=[start]), c])
        a1.plot(c.index, (c / c.iloc[0] - 1), color=cols[n], lw=1.6 if n.startswith(("Live", "V7")) else 1.1, label=f"{n}: {rows[n]['total return']:+.1%}")
    a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a1.axhline(0, color=INK, lw=0.7)
    a1.axvline(pd.Timestamp("2026-11-17"), color=INK, lw=0.7, ls=":")
    a1.legend(frameon=False, fontsize=9, loc="lower left")
    a1.set_title("Live paper trading vs benchmarks and what V7 / V6 would have done (dotted line = live v2 on Nov 17)", loc="left", color=INK, fontsize=11)
    a2.plot(days, h["p_stress"], color="#cf222e", lw=1.0, label="research HMM P(stress)")
    a2.plot(days, tab["V7 exposure"], color="#1a7f37", lw=1.0, label="V7 exposure (x)")
    a2.step(days, tab["live target"], where="post", color=INK, lw=1.0, label="live target exposure (x)")
    a2.legend(frameon=False, fontsize=9, loc="upper left")
    for ax in (a1, a2):
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    out = os.path.join(ROOT, "results", "live_review.png")
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor="white")
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
