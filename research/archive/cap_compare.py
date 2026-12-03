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
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")
PERIODS = [("2007-now", ("2007-02-01", None)), ("2007-2019", ("2007-02-01", "2019-12-31")), ("2020-now", ("2020-01-01", None))]
GAP = {"SPY": -0.20, "QQQ": -0.25, "XOM": -0.20, "GLD": 0.0, "TLT": 0.03}
N, BLOCK, H = 5000, 21, 5 * 252
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
COLS = {"V7 9%, cap 1.5x": "#1a7f37", "V7 9%, cap 2.0x": "#e4572e", "SPX": MUTED}


def dd(r):
    c = (1 + r).cumprod()
    return (c / c.cummax() - 1).min()


def main():
    pd.options.display.width = 220
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    rf = market.cash
    runs = {"V7 9%, cap 1.5x": cfg, "V7 9%, cap 2.0x": cfg.but(max_exposure=2.0)}
    res = {n: vt.run(c, market, hmm) for n, c in runs.items()}
    wf = {n: vt.run_walkforward(c, market, hmm)[0].returns for n, c in runs.items()}
    idx = res["V7 9%, cap 1.5x"].returns.index
    rets = {n: r.returns for n, r in res.items()} | {"SPX": market.ret["SPY"].reindex(idx)}

    rows = {}
    for n, r in rets.items():
        row = {}
        for p, per in PERIODS:
            x = analytics.window(r, per)
            s = analytics.stats(x, x * 0)
            row |= {f"CAGR {p}": s["CAGR"], f"Sharpe {p}": s["Sharpe rf=0"], f"Vol {p}": x.std() * np.sqrt(252), f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"]}
        x = analytics.window(r, PERIODS[0][1])
        ab = analytics.alpha_beta(x, market.ret["SPY"], rf)
        y = (1 + x).groupby(x.index.year).prod() - 1
        row |= {"Sharpe over T-bills": analytics.sharpe(x - rf.reindex(x.index).fillna(0.0)), "alpha/yr": ab["alpha/yr"], "alpha t": ab["alpha t"],
                "beta": ab["beta"], "best year": y.max(), "worst year": y.min(), "worst day": x.min(),
                "worst month": (1 + x).groupby(x.index.to_period("M")).prod().min() - 1, "$100k ->": 100000 * (1 + x).prod()}
        if n in res:
            h = res[n].holdings.reindex(idx)
            e = h.drop(columns="CASH").sum(axis=1)
            borrow = res[n].contrib["CASH"].where(res[n].holdings["CASH"].shift(1).reindex(res[n].contrib.index) < 0, 0.0)
            crash = sum(h[a] * g for a, g in GAP.items())
            w = analytics.stats(wf[n], wf[n] * 0)
            row |= {"avg exposure": e.mean(), "max exposure": e.max(), "days at cap": (e >= runs[n].max_exposure - 0.02).mean(),
                    "days borrowing": (e > 1.0).mean(), "interest paid/yr": -borrow.mean() * 252, "turnover/yr": res[n].turnover.mean() * 252,
                    "1987-style gap: worst-case loss": crash.min(), "1987-style gap: typical loss": crash.median(),
                    "walk-forward Sharpe": w["Sharpe rf=0"], "walk-forward MaxDD": w["MaxDD"], "walk-forward Calmar": w["Calmar"], "walk-forward CAGR": w["CAGR"]}
        rows[n] = row
    t = pd.DataFrame(rows)
    pct = [i for i in t.index if not i.startswith(("Sharpe", "Calmar", "alpha t", "beta", "$100k", "avg exp", "max exp", "turnover", "walk-forward Sharpe", "walk-forward Calmar"))]
    fmt = t.copy().astype(object)
    for i in t.index:
        for c in t.columns:
            v = t.loc[i, c]
            fmt.loc[i, c] = "" if pd.isna(v) else (f"{v:.1%}" if i in pct else (f"${v:,.0f}" if i.startswith("$") else f"{v:.2f}"))
    print("=== V7 at 9% target: hard cap 1.5x vs 2.0x (next-open execution, 5 bps costs, borrowing at T-bill + 2.25%) ===")
    print(fmt.to_string())

    rng = np.random.default_rng(11)
    X = pd.concat(rets, axis=1).dropna().to_numpy().T
    starts = rng.integers(0, X.shape[1] - BLOCK, (N, int(np.ceil(H / BLOCK))))
    ix = (starts[:, :, None] + np.arange(BLOCK)).reshape(N, -1)[:, :H]
    mc = {}
    for i, n in enumerate(rets):
        curve = np.cumprod(1 + X[i][ix], axis=1)
        d = (curve / np.maximum.accumulate(curve, axis=1) - 1).min(axis=1)
        mc[n] = {"5y return median": np.median(curve[:, -1] - 1), "5y return 5th pct": np.percentile(curve[:, -1] - 1, 5),
                 "P(5y loss)": (curve[:, -1] < 1).mean(), "P(DD worse -10%)": (d < -0.10).mean(), "P(DD worse -15%)": (d < -0.15).mean(),
                 "P(DD worse -20%)": (d < -0.20).mean(), "P(DD worse -25%)": (d < -0.25).mean(), "median worst DD": np.median(d), "1-in-100 worst DD": np.percentile(d, 1)}
    print("\n=== Monte Carlo: 5000 simulated 5-year periods (21-day blocks from 2007-now, same days for all) ===")
    print(pd.DataFrame(mc).to_string(float_format=lambda v: f"{v:.1%}"))

    yr = {}
    for n, r in rets.items():
        g = r.groupby(r.index.year)
        yr[(n, "return")] = g.apply(lambda x: (1 + x).prod() - 1)
        yr[(n, "max DD")] = g.apply(dd)
    print("\n=== By year: return and max drawdown within the year ===")
    print(pd.DataFrame(yr).to_string(float_format=lambda v: f"{v:.1%}"))

    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(14, 12), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1], "hspace": 0.12})
    for n, r in rets.items():
        c = 100000 * (1 + r).cumprod()
        a1.plot(c.index, c, color=COLS[n], lw=1.4, label=f"{n}: CAGR {rows[n]['CAGR 2007-now']:.1%}, Sharpe {rows[n]['Sharpe 2007-now']:.2f}, max DD {rows[n]['MaxDD 2007-now']:.1%}, "
                f"Calmar {rows[n]['Calmar 2007-now']:.2f}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
        a2.plot(c.index, c / c.cummax() - 1, color=COLS[n], lw=0.9)
        if n in res:
            a3.plot(idx, res[n].holdings.reindex(idx).drop(columns="CASH").sum(axis=1), color=COLS[n], lw=0.8, label=f"{n} exposure")
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    a1.set_title("V7 at 9% target: cap 1.5x vs 2.0x vs SPX (Sharpe rf = 0)", loc="left", color=INK, fontsize=12)
    a2.set_ylim(-0.35, 0.01)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.set_title("Drawdown from previous peak (SPX cut off below -35%)", loc="left", color=INK, fontsize=11)
    a3.axhline(1.5, color="#1a7f37", lw=0.7, ls=":")
    a3.axhline(2.0, color="#e4572e", lw=0.7, ls=":")
    a3.legend(frameon=False, fontsize=9, loc="upper left")
    a3.set_title("Exposure (x); dotted lines = the two caps", loc="left", color=INK, fontsize=11)
    for ax in (a1, a2, a3):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.axvline(pd.Timestamp("2020-01-01"), color=INK, lw=0.7, ls=":")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    a3.xaxis.set_major_locator(mdates.YearLocator(2))
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    out = os.path.join(ROOT, "results", "cap_1_5_vs_2_0.png")
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor="white")
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
