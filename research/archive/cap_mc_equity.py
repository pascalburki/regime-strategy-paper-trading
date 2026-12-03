import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")
N, BLOCK, SHOW = 5000, 21, 150
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
COLS = {"V7, cap 1.5x": "#1a7f37", "V7, cap 2.0x": "#e4572e", "SPX": "#6e7781"}


def main():
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    rets = {"V7, cap 1.5x": vt.run(cfg, market, hmm).returns, "V7, cap 2.0x": vt.run(cfg.but(max_exposure=2.0), market, hmm).returns}
    rets["SPX"] = market.ret["SPY"].reindex(rets["V7, cap 1.5x"].index)
    X = pd.concat(rets, axis=1).dropna().to_numpy().T
    rng = np.random.default_rng(11)

    fig, axes = plt.subplots(3, 3, figsize=(18, 15), gridspec_kw={"height_ratios": [1, 1, 0.8], "hspace": 0.32, "wspace": 0.12})
    summary = {}
    for row, years in enumerate((5, 10)):
        H = years * 252
        starts = rng.integers(0, X.shape[1] - BLOCK, (N, int(np.ceil(H / BLOCK))))
        ix = (starts[:, :, None] + np.arange(BLOCK)).reshape(N, -1)[:, :H]
        curves = {n: 100000 * np.cumprod(1 + X[i][ix], axis=1) for i, n in enumerate(rets)}
        ymax = max(np.percentile(c[:, -1], 97) for c in curves.values())
        ymin = min(np.percentile(c.min(axis=1), 1) for c in curves.values())
        t = np.arange(1, H + 1) / 252
        pick = rng.choice(N, SHOW, replace=False)
        for col, (n, c) in enumerate(curves.items()):
            a = axes[row, col]
            for k in pick:
                a.plot(t, c[k], color=COLS[n], lw=0.35, alpha=0.18)
            p5, p25, p50, p75, p95 = np.percentile(c, [5, 25, 50, 75, 95], axis=0)
            a.fill_between(t, p5, p95, color=COLS[n], alpha=0.10, lw=0)
            a.fill_between(t, p25, p75, color=COLS[n], alpha=0.20, lw=0)
            a.plot(t, p50, color=INK, lw=1.6, label=f"median ${p50[-1] / 1000:,.0f}k")
            a.plot(t, p5, color=INK, lw=0.9, ls="--", label=f"5th pct ${p5[-1] / 1000:,.0f}k")
            a.plot(t, p95, color=INK, lw=0.9, ls=":", label=f"95th pct ${p95[-1] / 1000:,.0f}k")
            a.axhline(100000, color=INK, lw=0.6)
            a.set_ylim(ymin, ymax)
            dd = (c / np.maximum.accumulate(c, axis=1) - 1).min(axis=1)
            a.set_title(f"{n}, {years} years: {SHOW} of {N} paths\nloss {(c[:, -1] < 100000).mean():.1%} of paths | median worst DD {np.median(dd):.0%} | worst 1% DD {np.percentile(dd, 1):.0%}",
                        loc="left", color=INK, fontsize=10)
            a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
            a.set_xlabel("years", color=MUTED, fontsize=9)
            a.legend(frameon=False, fontsize=8.5, loc="upper left")
            summary[(years, n)] = {"median": p50[-1], "5th pct": p5[-1], "95th pct": p95[-1], "P(loss)": (c[:, -1] < 100000).mean(),
                                   "median worst DD": np.median(dd), "worst 1% DD": np.percentile(dd, 1)}
        if row == 1:
            a = axes[2, 0]
            for n, c in curves.items():
                p5, p50, p95 = np.percentile(c, [5, 50, 95], axis=0)
                a.plot(t, p50, color=COLS[n], lw=1.8, label=f"{n} median")
                a.fill_between(t, p5, p95, color=COLS[n], alpha=0.08, lw=0)
            a.axhline(100000, color=INK, lw=0.6)
            a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
            a.legend(frameon=False, fontsize=9, loc="upper left")
            a.set_title("10 years: medians and 5-95% bands overlaid", loc="left", color=INK, fontsize=10)
            a.set_xlabel("years", color=MUTED, fontsize=9)
            a = axes[2, 1]
            for n, c in curves.items():
                a.hist(c[:, -1], bins=80, range=(0, 900000), alpha=0.45, color=COLS[n], label=n)
            a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
            a.legend(frameon=False, fontsize=9)
            a.set_title("$100k after 10 years: distribution", loc="left", color=INK, fontsize=10)
            a = axes[2, 2]
            for n, c in curves.items():
                dd = (c / np.maximum.accumulate(c, axis=1) - 1).min(axis=1)
                a.hist(dd, bins=80, range=(-0.7, 0), alpha=0.45, color=COLS[n], label=n)
            a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            a.legend(frameon=False, fontsize=9, loc="upper left")
            a.set_title("Worst drawdown within 10 years: distribution", loc="left", color=INK, fontsize=10)
    for a in axes.ravel():
        a.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(colors=MUTED, labelsize=8.5)
    fig.suptitle("Monte Carlo equity curves: $100k, 21-day blocks reshuffled from 2007-now (same blocks for all three)", x=0.01, ha="left", fontsize=13, color=INK)
    out = os.path.join(ROOT, "results", "cap_mc_equity.png")
    fig.savefig(out, dpi=105, bbox_inches="tight", facecolor="white")
    print(pd.DataFrame(summary).T.to_string(float_format=lambda v: f"{v:,.0f}" if abs(v) > 2 else f"{v:.1%}"))
    print(f"Chart: {out}")


if __name__ == "__main__":
    main()
