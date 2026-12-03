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
from qlab.portfolio.scaling import realized_vol
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")
N, BLOCK, H = 5000, 21, 5 * 252
SHOCK = {"SPY": 1.0, "QQQ": 1.25, "XOM": 1.0, "GLD": 0.0, "TLT": -0.15}
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
COLS = {"cap 1.5x": "#1a7f37", "cap 2.0x": "#e4572e"}


def drawdowns(r, top=6):
    c = (1 + r).cumprod()
    dd = c / c.cummax() - 1
    out, used = [], pd.Series(False, index=r.index)
    for _ in range(top):
        trough = dd.where(~used).idxmin()
        peak = c.loc[:trough].idxmax()
        rec = c.loc[trough:][c.loc[trough:] >= c.loc[peak]]
        end = rec.index[0] if len(rec) else r.index[-1]
        out.append((peak, trough, dd.loc[trough]))
        used.loc[peak:end] = True
    return out


def max_dd(x):
    c = np.cumprod(1 + x, axis=-1)
    return (c / np.maximum.accumulate(c, axis=-1) - 1).min(axis=-1)


def main():
    pd.options.display.width = 220
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    caps = {"cap 1.5x": cfg, "cap 2.0x": cfg.but(max_exposure=2.0)}
    res = {n: vt.run(c, market, hmm) for n, c in caps.items()}
    idx = res["cap 1.5x"].returns.index
    expo = {n: r.holdings.reindex(idx).drop(columns="CASH").sum(axis=1) for n, r in res.items()}
    mixvol = realized_vol(vt.direction(cfg, market, hmm), market.ret, cfg.vol_lookback).reindex(idx)

    print("=== 1. Why the historical drawdown is the same: exposure when each big drawdown started ===")
    print(f"The cap only binds when the mix's volatility is below {cfg.target_vol / 2.0:.1%} (2x cap) or {cfg.target_vol / 1.5:.1%} (1.5x cap); "
          f"that happens on {(mixvol < cfg.target_vol / 1.5).mean():.0%} of days.")
    rows = []
    for peak, trough, depth in drawdowns(res["cap 2.0x"].returns):
        r15 = res["cap 1.5x"].returns.loc[peak:trough]
        rows.append({"peak": peak.date(), "trough": trough.date(), "DD cap 2.0x": depth, "DD cap 1.5x (same dates)": (1 + r15).prod() - 1,
                     "exposure at peak, 2.0x": expo["cap 2.0x"].loc[peak], "exposure at peak, 1.5x": expo["cap 1.5x"].loc[peak],
                     "max exposure during fall, 2.0x": expo["cap 2.0x"].loc[peak:trough].max(), "mix vol at peak": mixvol.loc[peak]})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}" if abs(v) > 0.3 else f"{v:.1%}"))
    both = pd.DataFrame(expo)
    print("\nExposure on the worst 1% of SPY days:",
          both[market.ret["SPY"].reindex(idx) <= market.ret["SPY"].reindex(idx).quantile(0.01)].mean().round(2).to_dict(),
          "| on all days:", both.mean().round(2).to_dict())

    rng = np.random.default_rng(11)
    X = np.vstack([res[n].returns.to_numpy() for n in caps])
    starts = rng.integers(0, X.shape[1] - BLOCK, (N, int(np.ceil(H / BLOCK))))
    ix = (starts[:, :, None] + np.arange(BLOCK)).reshape(N, -1)[:, :H]
    boot = {}
    for i, n in enumerate(caps):
        p = X[i][ix]
        boot[n] = (np.prod(1 + p, axis=1) - 1, max_dd(p))
    print("\n=== 2. Standard Monte Carlo: 5000 reshuffled 5-year periods of V7's own daily returns ===")
    print(pd.DataFrame({n: {"median 5y return": np.median(t), "median worst DD": np.median(d), "P(DD worse -15%)": (d < -0.15).mean(),
                            "P(DD worse -20%)": (d < -0.20).mean(), "1-in-100 worst DD": np.percentile(d, 1)} for n, (t, d) in boot.items()}).to_string(float_format=lambda v: f"{v:.1%}"))
    print("  (limitation: each reshuffled day keeps the exposure V7 actually had that day, so a crash can never land on a 2x day)")

    print("\n=== 3. Crash-injection Monte Carlo: one sudden overnight crash on a random day, V7 cannot react before the open ===")
    print("  Crash size: SPY drop drawn uniformly from -5% to -20%; QQQ 1.25x that, XOM 1x, GLD 0, TLT +0.15x (a rally)")
    rng = np.random.default_rng(5)
    days = rng.integers(252, len(idx) - 1, N)
    size = rng.uniform(0.05, 0.20, N)
    inj = {}
    for n in caps:
        h = res[n].holdings.reindex(idx)
        hit = -np.sum([h[a].to_numpy()[days] * SHOCK[a] for a in SHOCK], axis=0) * size
        base = res[n].returns.to_numpy()
        dds = np.empty(N)
        for k in range(N):
            r = base.copy()
            r[days[k]] = (1 + r[days[k]]) * (1 + hit[k]) - 1
            dds[k] = max_dd(r)
        inj[n] = (hit, dds, expo[n].to_numpy()[days])
    rows = {}
    for n, (hit, dds, e) in inj.items():
        rows[n] = {"median one-day loss": np.median(hit), "worst 5% one-day loss": np.percentile(hit, 5), "worst one-day loss": hit.min(),
                   "max DD 2007-now, median": np.median(dds), "max DD, worst 5%": np.percentile(dds, 5), "max DD, worst 1%": np.percentile(dds, 1),
                   "P(max DD worse -20%)": (dds < -0.20).mean(), "P(max DD worse -25%)": (dds < -0.25).mean(), "P(max DD worse -30%)": (dds < -0.30).mean()}
    print(pd.DataFrame(rows).to_string(float_format=lambda v: f"{v:.1%}"))
    worse = inj["cap 2.0x"][0] < inj["cap 1.5x"][0] - 1e-9
    print(f"  The 2.0x cap loses more on the crash day in {worse.mean():.0%} of draws (the days when V7 wanted more than 1.5x); "
          f"on those days the extra loss averages {np.mean(inj['cap 1.5x'][0][worse] - inj['cap 2.0x'][0][worse]):.1%}.")

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), gridspec_kw={"hspace": 0.3, "wspace": 0.15})
    a = axes[0, 0]
    for n in caps:
        a.hist(boot[n][1], bins=70, alpha=0.5, color=COLS[n], label=n, range=(-0.35, 0))
    a.set_title("Standard Monte Carlo: worst drawdown over 5 years", loc="left", color=INK, fontsize=10.5)
    a = axes[0, 1]
    for n in caps:
        a.hist(boot[n][0], bins=70, alpha=0.5, color=COLS[n], label=n, range=(-0.2, 2.0))
    a.set_title("Standard Monte Carlo: total return over 5 years", loc="left", color=INK, fontsize=10.5)
    a = axes[1, 0]
    for n in caps:
        a.hist(inj[n][0], bins=70, alpha=0.5, color=COLS[n], label=n, range=(-0.40, 0))
    a.set_title("Crash injection: loss on the crash day", loc="left", color=INK, fontsize=10.5)
    a = axes[1, 1]
    for n in caps:
        a.hist(inj[n][1], bins=70, alpha=0.5, color=COLS[n], label=n, range=(-0.45, -0.1))
    a.set_title("Crash injection: worst drawdown 2007-now including the crash", loc="left", color=INK, fontsize=10.5)
    for a in axes.ravel():
        a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        a.legend(frameon=False, fontsize=9)
        a.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(colors=MUTED, labelsize=8.5)
    out = os.path.join(ROOT, "results", "cap_monte_carlo.png")
    fig.savefig(out, dpi=115, bbox_inches="tight", facecolor="white")
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
