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
CAP = 2.0
PERIODS = [("FULL", ("2007-02-01", None)), ("2007-2019", ("2007-02-01", "2019-12-31")), ("2020-now", ("2020-01-01", None))]
BLOCK, N_MC, HORIZON = 21, 5000, 5 * 252
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
COLS = {0.06: "#1a7f37", 0.08: "#4fa95b", 0.10: "#2f6fdb", 0.12: "#8250df", 0.14: "#e4572e", 0.16: "#cf222e"}


def mc(x, rng):
    per = int(np.ceil(HORIZON / BLOCK))
    starts = rng.integers(0, len(x) - BLOCK, (N_MC, per))
    paths = x[(starts[:, :, None] + np.arange(BLOCK)).reshape(N_MC, -1)[:, :HORIZON]]
    curve = np.cumprod(1 + paths, axis=1)
    dd = (curve / np.maximum.accumulate(curve, axis=1) - 1).min(axis=1)
    return curve[:, -1] - 1, dd


def main():
    pd.options.display.width = 260
    cfg = vt.Config()
    markets = {"T-bill +1.5% (cheap broker)": load_market(cfg.assets, cfg.cash, start=cfg.data_start, borrow_spread=0.015, refresh=False),
               "T-bill +2.25% (about Alpaca's 6.25% today)": load_market(cfg.assets, cfg.cash, start=cfg.data_start, borrow_spread=0.0225, refresh=False)}
    _, hmm = vt.load(cfg, refresh=False)
    rows, runs = {}, {}
    for label, mk in markets.items():
        for t in TARGETS:
            c = cfg.but(target_vol=t, max_exposure=CAP if t > 0.06 else cfg.max_exposure)
            res = engine.run(vt.build_targets(c, mk, hmm), mk, c.execution, c.band_pct / len(c.assets), c.cost_bps)
            runs[(label, t)] = res
            r = res.returns
            row = {}
            for p, per in PERIODS:
                x = analytics.window(r, per)
                s = analytics.stats(x, x * 0)
                row |= {f"CAGR {p}": s["CAGR"], f"Sharpe {p}": s["Sharpe rf=0"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"]}
            for y in ("2008", "2020", "2022"):
                row[y] = (1 + analytics.window(r, (y, y))).prod() - 1
            yearly = (1 + r).groupby(r.index.year).prod() - 1
            e = res.holdings.drop(columns="CASH").sum(axis=1)
            borrow = res.contrib["CASH"].where(res.holdings["CASH"].shift(1).reindex(res.contrib.index) < 0, 0.0)
            row |= {"Vol": r.std() * np.sqrt(252), "worst year": yearly.min(), "avg exposure": e.mean(), "days borrowing": (e > 1.0).mean(),
                    "borrow cost/yr": borrow.mean() * 252, "$100k ->": 100000 * (1 + r).prod()}
            rows[(label, f"{t:.0%}")] = row
    spx = market_spx = markets["T-bill +1.5% (cheap broker)"].ret["SPY"].reindex(runs[(list(markets)[0], 0.06)].returns.index)
    row = {}
    for p, per in PERIODS:
        x = analytics.window(spx, per)
        s = analytics.stats(x, x * 0)
        row |= {f"CAGR {p}": s["CAGR"], f"Sharpe {p}": s["Sharpe rf=0"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"]}
    for y in ("2008", "2020", "2022"):
        row[y] = (1 + analytics.window(spx, (y, y))).prod() - 1
    row |= {"Vol": spx.std() * np.sqrt(252), "worst year": ((1 + spx).groupby(spx.index.year).prod() - 1).min(), "$100k ->": 100000 * (1 + spx).prod()}
    rows[("SPX", "")] = row
    t = pd.DataFrame(rows).T
    show = ["CAGR FULL", "CAGR 2020-now", "Sharpe FULL", "Sharpe 2020-now", "MaxDD FULL", "MaxDD 2020-now", "Calmar FULL", "Vol", "worst year",
            "2008", "2020", "2022", "avg exposure", "days borrowing", "borrow cost/yr", "$100k ->"]
    print(f"=== V7 (bond rule -0.25) at higher vol targets, exposure capped at {CAP:.0f}x; Sharpe rf = 0 ===")
    print(t[show].to_string(float_format=lambda v: f"{v:,.3f}"))

    print(f"\n=== Forward Monte Carlo: {N_MC} simulated 5-year paths (21-day blocks from 2009-now), Alpaca-like borrowing ===")
    rng = np.random.default_rng(11)
    lab = list(markets)[1]
    rows = {}
    xs = {f"V7 {tv:.0%}": analytics.window(runs[(lab, tv)].returns, ("2009-01-01", None)).to_numpy() for tv in TARGETS}
    xs["SPX"] = analytics.window(spx, ("2009-01-01", None)).to_numpy()
    n = min(len(v) for v in xs.values())
    per = int(np.ceil(HORIZON / BLOCK))
    starts = rng.integers(0, n - BLOCK, (N_MC, per))
    idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(N_MC, -1)[:, :HORIZON]
    sims = {}
    for k, x in xs.items():
        paths = x[:n][idx]
        curve = np.cumprod(1 + paths, axis=1)
        sims[k] = (curve[:, -1] - 1, (curve / np.maximum.accumulate(curve, axis=1) - 1).min(axis=1))
    for k, (tot, dd) in sims.items():
        rows[k] = {"5y return p5": np.percentile(tot, 5), "5y median": np.median(tot), "5y p95": np.percentile(tot, 95), "P(5y loss)": (tot < 0).mean(),
                   "P(DD worse -10%)": (dd < -0.10).mean(), "P(DD worse -20%)": (dd < -0.20).mean(), "P(DD worse -30%)": (dd < -0.30).mean(),
                   "worst DD p1": np.percentile(dd, 1), "P(beat SPX over 5y)": (tot > sims["SPX"][0]).mean() if k != "SPX" else np.nan}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.2f}"))

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), gridspec_kw={"height_ratios": [2, 1], "hspace": 0.18, "wspace": 0.15})
    a1, a3 = axes[0, 0], axes[0, 1]
    a2 = axes[1, 0]
    a4 = axes[1, 1]
    for tv in TARGETS:
        r = runs[(lab, tv)].returns
        c = 100000 * (1 + r).cumprod()
        a1.plot(c.index, c, color=COLS[tv], lw=1.2, label=f"V7 {tv:.0%} target: CAGR {t.loc[(lab, f'{tv:.0%}'), 'CAGR FULL']:.1%}, max DD {t.loc[(lab, f'{tv:.0%}'), 'MaxDD FULL']:.0%}")
        a2.plot(c.index, c / c.cummax() - 1, color=COLS[tv], lw=0.8)
    c = 100000 * (1 + spx).cumprod()
    a1.plot(c.index, c, color=MUTED, lw=1.2, label=f"SPX: CAGR {t.loc[('SPX', ''), 'CAGR FULL']:.1%}, max DD {t.loc[('SPX', ''), 'MaxDD FULL']:.0%}")
    a2.plot(c.index, c / c.cummax() - 1, color=MUTED, lw=0.8)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.legend(frameon=False, fontsize=8.5, loc="upper left")
    a1.set_title(f"V7 equity by vol target (cap {CAP:.0f}x, borrowing at T-bill +2.25%)", loc="left", color=INK, fontsize=11)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.set_title("Drawdown from previous peak", loc="left", color=INK, fontsize=11)
    a2.xaxis.set_major_locator(mdates.YearLocator(3))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a1.xaxis.set_major_locator(mdates.YearLocator(3))
    a1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for tv in TARGETS:
        rr = t.loc[(lab, f"{tv:.0%}")]
        a3.scatter(-rr["MaxDD FULL"], rr["CAGR FULL"], s=70, color=COLS[tv], zorder=3)
        a3.annotate(f"{tv:.0%}", (-rr["MaxDD FULL"], rr["CAGR FULL"]), textcoords="offset points", xytext=(6, -10), fontsize=9, color=INK)
    rr = t.loc[("SPX", "")]
    a3.scatter(-rr["MaxDD FULL"], rr["CAGR FULL"], s=70, color=MUTED, zorder=3)
    a3.annotate("SPX", (-rr["MaxDD FULL"], rr["CAGR FULL"]), textcoords="offset points", xytext=(6, -10), fontsize=9, color=INK)
    a3.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a3.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a3.set_xlabel("worst drawdown 2007-now", color=MUTED, fontsize=9)
    a3.set_ylabel("CAGR 2007-now", color=MUTED, fontsize=9)
    a3.set_title("Return vs worst drawdown", loc="left", color=INK, fontsize=11)
    keys = [f"V7 {tv:.0%}" for tv in TARGETS] + ["SPX"]
    for i, k in enumerate(keys):
        dd = sims[k][1]
        a4.boxplot(dd, positions=[i], widths=0.6, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": COLS.get(TARGETS[i], MUTED) if i < len(TARGETS) else MUTED, "alpha": 0.6}, medianprops={"color": INK})
    a4.set_xticks(range(len(keys)), [k.replace("V7 ", "") for k in keys], fontsize=9)
    a4.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a4.set_title("Simulated worst drawdown over the next 5 years", loc="left", color=INK, fontsize=11)
    for ax in (a1, a2, a3, a4):
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8.5)
    out = os.path.join(ROOT, "results", "leverage_options.png")
    fig.savefig(out, dpi=115, bbox_inches="tight", facecolor="white")
    t.to_csv(os.path.join(ROOT, "results", "leverage_options.csv"))
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
