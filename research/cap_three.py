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
CAPS = [1.5, 1.75, 2.0]
PERIODS = [("2007-now", ("2007-02-01", None)), ("2007-2019", ("2007-02-01", "2019-12-31")), ("2020-now", ("2020-01-01", None))]
SHOCK = {"SPY": 1.0, "QQQ": 1.25, "XOM": 1.0, "GLD": 0.0, "TLT": -0.15}
N, BLOCK, SHOW = 5000, 21, 150
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
COLS = {"cap 1.5x": "#1a7f37", "cap 1.75x": "#2f6fdb", "cap 2x": "#e4572e", "SPX": MUTED}


def max_dd(x):
    c = np.cumprod(1 + x, axis=-1)
    return (c / np.maximum.accumulate(c, axis=-1) - 1).min(axis=-1)


def main():
    pd.options.display.width = 220
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    rf = market.cash
    cfgs = {f"cap {c:g}x": cfg.but(max_exposure=c) for c in CAPS}
    res = {n: vt.run(c, market, hmm) for n, c in cfgs.items()}
    wf = {n: vt.run_walkforward(c, market, hmm)[0].returns for n, c in cfgs.items()}
    idx = res["cap 1.5x"].returns.index
    rets = {n: r.returns for n, r in res.items()} | {"SPX": market.ret["SPY"].reindex(idx)}

    rows = {}
    for n, r in rets.items():
        row = {}
        for p, per in PERIODS:
            x = analytics.window(r, per)
            s = analytics.stats(x, x * 0)
            row |= {f"CAGR {p}": s["CAGR"], f"Sharpe {p}": s["Sharpe rf=0"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"]}
        x = analytics.window(r, PERIODS[0][1])
        ab = analytics.alpha_beta(x, market.ret["SPY"], rf)
        y = (1 + x).groupby(x.index.year).prod() - 1
        row |= {"Vol": x.std() * np.sqrt(252), "alpha/yr": ab["alpha/yr"], "beta": ab["beta"], "best year": y.max(), "worst year": y.min(),
                "worst day": x.min(), "$100k ->": 100000 * (1 + x).prod()}
        if n in res:
            h = res[n].holdings.reindex(idx)
            e = h.drop(columns="CASH").sum(axis=1)
            borrow = res[n].contrib["CASH"].where(res[n].holdings["CASH"].shift(1).reindex(res[n].contrib.index) < 0, 0.0)
            w = analytics.stats(wf[n], wf[n] * 0)
            row |= {"avg exposure": e.mean(), "days at cap": (e >= cfgs[n].max_exposure - 0.02).mean(), "interest paid/yr": -borrow.mean() * 252,
                    "turnover/yr": res[n].turnover.mean() * 252, "1987-style gap: worst-case loss": sum(h[a] * g for a, g in
                    {"SPY": -0.20, "QQQ": -0.25, "XOM": -0.20, "GLD": 0.0, "TLT": 0.03}.items()).min(),
                    "walk-forward Sharpe": w["Sharpe rf=0"], "walk-forward MaxDD": w["MaxDD"], "walk-forward Calmar": w["Calmar"], "walk-forward CAGR": w["CAGR"]}
        rows[n] = row
    t = pd.DataFrame(rows)
    num = ("Sharpe", "Calmar", "beta", "avg exposure", "turnover", "walk-forward Sharpe", "walk-forward Calmar")
    fmt = t.copy().astype(object)
    for i in t.index:
        for c in t.columns:
            v = t.loc[i, c]
            fmt.loc[i, c] = "" if pd.isna(v) else (f"${v:,.0f}" if i.startswith("$") else (f"{v:.2f}" if i.startswith(num) else f"{v:.1%}"))
    print("=== V7 at 9% target with hard caps 1.5x / 1.75x / 2.0x ===")
    print(fmt.to_string())

    yr = pd.DataFrame({n: r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1) for n, r in rets.items()})
    diff = yr[[n for n in rets if n != "SPX"]]
    print("\nYears where the caps differ by more than 0.3%:")
    print(yr[(diff.max(axis=1) - diff.min(axis=1)) > 0.003].to_string(float_format=lambda v: f"{v:.1%}"))

    rng = np.random.default_rng(11)
    X = pd.concat(rets, axis=1).dropna().to_numpy().T
    mc, curves10 = {}, {}
    for years in (5, 10):
        H = years * 252
        starts = rng.integers(0, X.shape[1] - BLOCK, (N, int(np.ceil(H / BLOCK))))
        ix = (starts[:, :, None] + np.arange(BLOCK)).reshape(N, -1)[:, :H]
        for i, n in enumerate(rets):
            c = 100000 * np.cumprod(1 + X[i][ix], axis=1)
            d = (c / np.maximum.accumulate(c, axis=1) - 1).min(axis=1)
            mc[(f"{years}y", n)] = {"median $": c[:, -1].mean() * 0 + np.median(c[:, -1]), "5th pct $": np.percentile(c[:, -1], 5),
                                   "95th pct $": np.percentile(c[:, -1], 95), "P(loss)": (c[:, -1] < 100000).mean(), "typical worst DD": np.median(d),
                                   "P(DD worse -20%)": (d < -0.20).mean(), "1-in-100 worst DD": np.percentile(d, 1)}
            if years == 10:
                curves10[n] = c
    print("\n=== Standard Monte Carlo (5000 reshuffled periods, same blocks for all) ===")
    print(pd.DataFrame(mc).T.to_string(float_format=lambda v: f"{v:,.0f}" if abs(v) > 2 else f"{v:.1%}"))

    rng = np.random.default_rng(5)
    days = rng.integers(252, len(idx) - 1, N)
    size = rng.uniform(0.05, 0.20, N)
    inj = {}
    for n in cfgs:
        h = res[n].holdings.reindex(idx)
        hit = -np.sum([h[a].to_numpy()[days] * SHOCK[a] for a in SHOCK], axis=0) * size
        base = res[n].returns.to_numpy()
        dds = np.empty(N)
        for k in range(N):
            r = base.copy()
            r[days[k]] = (1 + r[days[k]]) * (1 + hit[k]) - 1
            dds[k] = max_dd(r)
        inj[n] = {"crash-day loss, typical": np.median(hit), "crash-day loss, worst 5%": np.percentile(hit, 5), "crash-day loss, worst": hit.min(),
                  "max DD incl. crash, typical": np.median(dds), "max DD, worst 1 in 20": np.percentile(dds, 5), "max DD, worst 1 in 100": np.percentile(dds, 1),
                  "P(max DD worse -20%)": (dds < -0.20).mean(), "P(max DD worse -25%)": (dds < -0.25).mean()}
    print("\n=== Crash-injection Monte Carlo (one sudden overnight crash on a random day; SPY -5% to -20%) ===")
    print(pd.DataFrame(inj).to_string(float_format=lambda v: f"{v:.1%}"))

    fig, axes = plt.subplots(2, 4, figsize=(22, 10), gridspec_kw={"hspace": 0.3, "wspace": 0.12})
    t10 = np.arange(1, 10 * 252 + 1) / 252
    ymax = max(np.percentile(c[:, -1], 97) for c in curves10.values())
    pick = np.random.default_rng(3).choice(N, SHOW, replace=False)
    for col, (n, c) in enumerate(curves10.items()):
        a = axes[0, col]
        for k in pick:
            a.plot(t10, c[k], color=COLS[n], lw=0.35, alpha=0.18)
        p5, p25, p50, p75, p95 = np.percentile(c, [5, 25, 50, 75, 95], axis=0)
        a.fill_between(t10, p5, p95, color=COLS[n], alpha=0.10, lw=0)
        a.fill_between(t10, p25, p75, color=COLS[n], alpha=0.20, lw=0)
        a.plot(t10, p50, color=INK, lw=1.6, label=f"median ${p50[-1] / 1000:,.0f}k")
        a.plot(t10, p5, color=INK, lw=0.9, ls="--", label=f"5th pct ${p5[-1] / 1000:,.0f}k")
        a.plot(t10, p95, color=INK, lw=0.9, ls=":", label=f"95th pct ${p95[-1] / 1000:,.0f}k")
        a.axhline(100000, color=INK, lw=0.6)
        a.set_ylim(50000, ymax)
        a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
        d = mc[("10y", n)]
        a.set_title(f"{'V7 ' if n != 'SPX' else ''}{n}, 10 years ({SHOW} of {N} paths)\ntypical worst DD {d['typical worst DD']:.0%}, 1-in-100 {d['1-in-100 worst DD']:.0%}",
                    loc="left", color=INK, fontsize=10)
        a.legend(frameon=False, fontsize=8.5, loc="upper left")
        a.set_xlabel("years", color=MUTED, fontsize=9)
    a = axes[1, 0]
    for n, c in curves10.items():
        a.plot(t10, np.median(c, axis=0), color=COLS[n], lw=1.8, label=n)
    a.axhline(100000, color=INK, lw=0.6)
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a.legend(frameon=False, fontsize=9)
    a.set_title("10-year medians overlaid", loc="left", color=INK, fontsize=10)
    a = axes[1, 1]
    for n, c in curves10.items():
        if n != "SPX":
            a.hist(c[:, -1], bins=80, range=(100000, 700000), alpha=0.4, color=COLS[n], label=n)
    a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a.legend(frameon=False, fontsize=9)
    a.set_title("$100k after 10 years (V7 caps)", loc="left", color=INK, fontsize=10)
    a = axes[1, 2]
    for n, c in curves10.items():
        if n != "SPX":
            a.hist((c / np.maximum.accumulate(c, axis=1) - 1).min(axis=1), bins=80, range=(-0.35, -0.05), alpha=0.4, color=COLS[n], label=n)
    a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.legend(frameon=False, fontsize=9, loc="upper left")
    a.set_title("Worst drawdown within 10 years (V7 caps)", loc="left", color=INK, fontsize=10)
    a = axes[1, 3]
    x = np.arange(len(cfgs))
    a.bar(x - 0.2, [-inj[n]["crash-day loss, worst"] for n in cfgs], 0.4, color="#cf222e", alpha=0.7, label="worst crash-day loss")
    a.bar(x + 0.2, [-inj[n]["max DD, worst 1 in 100"] for n in cfgs], 0.4, color=MUTED, alpha=0.7, label="1-in-100 max drawdown incl. crash")
    for i, n in enumerate(cfgs):
        a.text(i - 0.2, -inj[n]["crash-day loss, worst"] + 0.005, f"{inj[n]['crash-day loss, worst']:.0%}", ha="center", fontsize=8.5)
        a.text(i + 0.2, -inj[n]["max DD, worst 1 in 100"] + 0.005, f"{inj[n]['max DD, worst 1 in 100']:.0%}", ha="center", fontsize=8.5)
    a.set_xticks(x, list(cfgs))
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.set_ylim(0, 0.40)
    a.legend(frameon=False, fontsize=8.5, loc="upper left")
    a.set_title("Crash injection: tail losses", loc="left", color=INK, fontsize=10)
    for a in axes.ravel():
        a.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(colors=MUTED, labelsize=8.5)
    fig.suptitle("V7 at 9% target: caps 1.5x / 1.75x / 2.0x vs SPX, Monte Carlo ($100k, 21-day blocks from 2007-now)", x=0.01, ha="left", fontsize=13, color=INK)
    out = os.path.join(ROOT, "results", "cap_three.png")
    fig.savefig(out, dpi=100, bbox_inches="tight", facecolor="white")
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
