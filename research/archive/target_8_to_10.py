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
TARGETS = [0.06, 0.08, 0.085, 0.09, 0.095, 0.10]
COLS = {0.06: "#1a7f37", 0.08: "#4fa95b", 0.085: "#bf8700", 0.09: "#e4572e", 0.095: "#8250df", 0.10: "#2f6fdb"}
PERIODS = [("FULL", ("2007-02-01", None)), ("2007-2019", ("2007-02-01", "2019-12-31")), ("2020-now", ("2020-01-01", None))]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
N_MC, BLOCK, H = 5000, 21, 5 * 252


def main():
    pd.options.display.width = 260
    cfg = vt.Config()
    market = load_market(cfg.assets, cfg.cash, start=cfg.data_start, borrow_spread=0.0225, refresh=False)
    _, hmm = vt.load(cfg, refresh=False)
    runs = {}
    for t in TARGETS:
        c = cfg.but(target_vol=t, max_exposure=2.0 if t > 0.06 else cfg.max_exposure)
        runs[t] = engine.run(vt.build_targets(c, market, hmm), market, c.execution, c.band_pct / len(c.assets), c.cost_bps)
    idx = runs[0.06].returns.index
    spx = market.ret["SPY"].reindex(idx)
    series = {f"{t:.1%}": runs[t].returns for t in TARGETS} | {"SPX": spx}
    rows = {}
    spx_y = (1 + spx).groupby(idx.year).prod() - 1
    for n, r in series.items():
        row = {}
        for p, per in PERIODS:
            x = analytics.window(r, per)
            s = analytics.stats(x, x * 0)
            row |= {f"CAGR {p}": s["CAGR"], f"Sharpe {p}": s["Sharpe rf=0"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"]}
        y = (1 + r).groupby(r.index.year).prod() - 1
        row |= {"Vol": r.std() * np.sqrt(252), "worst year": y.min(), "2008": y.loc[2008], "2020": y.loc[2020], "2022": y.loc[2022],
                "years ahead of SPX": int((y > spx_y).sum()), "$100k ->": 100000 * (1 + r).prod()}
        if n != "SPX":
            res = runs[float(n.strip("%")) / 100]
            e = res.holdings.drop(columns="CASH").sum(axis=1)
            borrow = res.contrib["CASH"].where(res.holdings["CASH"].shift(1).reindex(res.contrib.index) < 0, 0.0)
            row |= {"avg exposure": e.mean(), "max exposure": e.max(), "days borrowing": (e > 1.0).mean(), "borrow cost/yr": -borrow.mean() * 252}
        rows[n] = row
    t = pd.DataFrame(rows).T
    print(f"=== V7 between 8% and 10% (cap 2x, borrowing T-bill + 2.25%); Sharpe rf = 0; {len(spx_y)} calendar years ===")
    print(t.T.to_string(float_format=lambda v: f"{v:,.3f}"))

    rng = np.random.default_rng(11)
    xs = {n: analytics.window(r, ("2009-01-01", None)).to_numpy() for n, r in series.items()}
    n = min(len(v) for v in xs.values())
    starts = rng.integers(0, n - BLOCK, (N_MC, int(np.ceil(H / BLOCK))))
    ix = (starts[:, :, None] + np.arange(BLOCK)).reshape(N_MC, -1)[:, :H]
    sims = {}
    for k, x in xs.items():
        curve = np.cumprod(1 + x[:n][ix], axis=1)
        sims[k] = (curve[:, -1] - 1, (curve / np.maximum.accumulate(curve, axis=1) - 1).min(axis=1))
    rows = {}
    for k, (tot, dd) in sims.items():
        rows[k] = {"5y median": np.median(tot), "5y p5": np.percentile(tot, 5), "P(5y loss)": (tot < 0).mean(), "P(DD < -10%)": (dd < -0.10).mean(),
                   "P(DD < -15%)": (dd < -0.15).mean(), "P(DD < -20%)": (dd < -0.20).mean(), "worst DD p1": np.percentile(dd, 1),
                   "P(beat SPX 5y)": (tot > sims["SPX"][0]).mean() if k != "SPX" else np.nan}
    print("\n=== Forward Monte Carlo, 5000 simulated 5-year paths (21-day blocks, 2009-now) ===")
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.2f}"))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.1})
    for tv in TARGETS:
        r = runs[tv].returns
        c = 100000 * (1 + r).cumprod()
        rr = t.loc[f"{tv:.1%}"]
        a1.plot(c.index, c, color=COLS[tv], lw=1.6 if tv in (0.085, 0.09) else 1.1,
                label=f"V7 {tv:.1%}: CAGR {rr['CAGR FULL']:.1%} (after 2020 {rr['CAGR 2020-now']:.1%}), Sharpe {rr['Sharpe FULL']:.2f}, max DD {rr['MaxDD FULL']:.1%}, Calmar {rr['Calmar FULL']:.2f}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
        a1.annotate(f"{tv:.1%}", (c.index[-1], c.iloc[-1]), textcoords="offset points", xytext=(6, -3), fontsize=9, color=COLS[tv])
        a2.plot(c.index, c / c.cummax() - 1, color=COLS[tv], lw=1.0 if tv in (0.085, 0.09) else 0.7)
    c = 100000 * (1 + spx).cumprod()
    rr = t.loc["SPX"]
    a1.plot(c.index, c, color=MUTED, lw=1.5, label=f"SPX: CAGR {rr['CAGR FULL']:.1%} (after 2020 {rr['CAGR 2020-now']:.1%}), Sharpe {rr['Sharpe FULL']:.2f}, max DD {rr['MaxDD FULL']:.1%}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
    a1.annotate("SPX", (c.index[-1], c.iloc[-1]), textcoords="offset points", xytext=(6, -3), fontsize=9, color=MUTED)
    a2.plot(c.index, c / c.cummax() - 1, color=MUTED, lw=0.8)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.legend(frameon=False, fontsize=8.8, loc="upper left")
    a1.set_title("V7 at 6%, 8%, 8.5%, 9%, 9.5%, 10% vol target vs SPX (cap 2x, borrowing ≈ Alpaca 6.25%; Sharpe rf = 0)", loc="left", color=INK, fontsize=12)
    a2.set_ylim(-0.3, 0.01)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.set_title("Drawdown from previous peak (SPX cut off below -30%)", loc="left", color=INK, fontsize=11)
    for ax in (a1, a2):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.axvline(pd.Timestamp("2020-01-01"), color=INK, lw=0.7, ls=":")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    a2.xaxis.set_major_locator(mdates.YearLocator(1))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    out = os.path.join(ROOT, "results", "target_8_to_10.png")
    fig.savefig(out, dpi=115, bbox_inches="tight", facecolor="white")
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
