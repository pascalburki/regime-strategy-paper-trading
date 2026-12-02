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
from qlab import analytics
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")
N, BLOCK = 5000, 21
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
COLS = {"V7 9%": "#e4572e", "V7 8.5%": "#bf8700", "SPX": MUTED}


def paths(n_obs, length, rng):
    starts = rng.integers(0, n_obs - BLOCK, (N, int(np.ceil(length / BLOCK))))
    return (starts[:, :, None] + np.arange(BLOCK)).reshape(N, -1)[:, :length]


def summarize(x):
    curve = np.cumprod(1 + x, axis=1)
    dd = (curve / np.maximum.accumulate(curve, axis=1) - 1).min(axis=1)
    yrs = x.shape[1] / 252
    cagr = curve[:, -1] ** (1 / yrs) - 1
    sh = x.mean(axis=1) / x.std(axis=1) * np.sqrt(252)
    return curve, cagr, sh, dd, cagr / np.abs(dd)


def main():
    pd.options.display.width = 240
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=False)
    r9 = vt.run(cfg, market, hmm).returns
    r85 = vt.run(cfg.but(target_vol=0.085), market, hmm).returns
    df = pd.concat({"V7 9%": r9, "V7 8.5%": r85, "SPX": market.ret["SPY"].reindex(r9.index)}, axis=1).dropna()
    X = df.to_numpy().T
    rng = np.random.default_rng(7)
    out = {}
    for horizon, label in [(5 * 252, "5 years"), (10 * 252, "10 years"), (X.shape[1], f"full length ({X.shape[1] / 252:.0f} years)")]:
        ix = paths(X.shape[1], horizon, rng)
        res = {k: summarize(X[i][ix]) for i, k in enumerate(df.columns)}
        out[label] = res
        rows = {}
        for k, (curve, cagr, sh, dd, cal) in res.items():
            tot = curve[:, -1] - 1
            rows[k] = {"CAGR p5": np.percentile(cagr, 5), "CAGR median": np.median(cagr), "CAGR p95": np.percentile(cagr, 95),
                       "Sharpe p5": np.percentile(sh, 5), "Sharpe median": np.median(sh),
                       "MaxDD median": np.median(dd), "MaxDD p5 (bad)": np.percentile(dd, 5), "MaxDD p1": np.percentile(dd, 1),
                       "Calmar median": np.median(cal), "P(loss)": (tot < 0).mean(), "P(DD<-10%)": (dd < -0.10).mean(), "P(DD<-15%)": (dd < -0.15).mean(),
                       "P(DD<-20%)": (dd < -0.20).mean(), "P(DD<-30%)": (dd < -0.30).mean(),
                       "P(beat SPX return)": (curve[:, -1] > res["SPX"][0][:, -1]).mean() if k != "SPX" else np.nan,
                       "P(beat SPX Sharpe)": (sh > res["SPX"][2]).mean() if k != "SPX" else np.nan,
                       "P(smaller DD than SPX)": (dd > res["SPX"][3]).mean() if k != "SPX" else np.nan}
        print(f"=== Monte Carlo, {N} paths of {label} (21-day blocks from 2007-now, same days for all three) ===")
        print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))
        print(f"  9% ends above 8.5% in {(res['V7 9%'][0][:, -1] > res['V7 8.5%'][0][:, -1]).mean():.0%} of paths; "
              f"9% has the deeper drawdown in {(res['V7 9%'][3] < res['V7 8.5%'][3]).mean():.0%}\n")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), gridspec_kw={"hspace": 0.3, "wspace": 0.18})
    for col, label in enumerate(["5 years", "10 years"]):
        ax = axes[0, col]
        for k in df.columns:
            curve = out[label][k][0] * 100000
            t = np.arange(curve.shape[1]) / 252
            p5, p25, p50, p75, p95 = np.percentile(curve, [5, 25, 50, 75, 95], axis=0)
            ax.fill_between(t, p5, p95, color=COLS[k], alpha=0.10, lw=0)
            ax.fill_between(t, p25, p75, color=COLS[k], alpha=0.22, lw=0)
            ax.plot(t, p50, color=COLS[k], lw=1.6, label=f"{k}: median \\${p50[-1] / 1000:,.0f}k, 5th pct \\${p5[-1] / 1000:,.0f}k, 95th \\${p95[-1] / 1000:,.0f}k")
        ax.axhline(100000, color=INK, lw=0.7)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
        ax.set_xlabel("years", color=MUTED, fontsize=9)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.set_title(f"$100k over {label}: median, 25-75% and 5-95% bands", loc="left", color=INK, fontsize=10.5)
    ax = axes[0, 2]
    for k in df.columns:
        ax.hist(out["5 years"][k][1], bins=70, alpha=0.5, color=COLS[k], label=k, range=(-0.15, 0.4))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("Yearly return (CAGR) over 5 years", loc="left", color=INK, fontsize=10.5)
    for col, label in enumerate(["5 years", "10 years"]):
        ax = axes[1, col]
        for k in df.columns:
            ax.hist(out[label][k][3], bins=70, alpha=0.5, color=COLS[k], label=k, range=(-0.7, 0))
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        ax.set_title(f"Worst drawdown over {label}", loc="left", color=INK, fontsize=10.5)
    ax = axes[1, 2]
    full = [k for k in out if k.startswith("full")][0]
    for k in df.columns:
        ax.hist(out[full][k][2], bins=70, alpha=0.5, color=COLS[k], label=k)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title(f"Sharpe (rf = 0) over a {full.split('(')[1].rstrip(')')} history", loc="left", color=INK, fontsize=10.5)
    for ax in axes.ravel():
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8.5)
    p = os.path.join(ROOT, "results", "monte_carlo_9_vs_8_5.png")
    fig.savefig(p, dpi=115, bbox_inches="tight", facecolor="white")
    print(f"Chart: {p}")


if __name__ == "__main__":
    main()
