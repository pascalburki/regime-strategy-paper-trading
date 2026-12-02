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
from qlab.strategies import catalog
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")

PERIODS = [("FULL", ("2007-02-01", None)), ("2007-2019", ("2007-02-01", "2019-12-31")),
           ("2020-now", ("2020-01-01", None)), ("OOS 2009-now", ("2009-01-01", None))]
SMOOTH_GRID = {"target_vol": [0.06, 0.08, 0.10], "vol_lookback": [20, 63], "weight_lookback": [63, 126], "smooth_floor": [0.25, 0.5, 0.75]}
SIGNALS = ["vix_term", "vix_level", "vrp", "credit", "spy_trend"]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"


def row_for(r, market, res=None):
    rf, spx = market.cash, market.ret["SPY"]
    row = {}
    for p, per in PERIODS:
        x = analytics.window(r, per)
        st = analytics.stats(x, x * 0)
        row |= {f"Sharpe {p}": st["Sharpe rf=0"], f"MaxDD {p}": st["MaxDD"], f"Calmar {p}": st["Calmar"]}
    x = analytics.window(r, PERIODS[0][1])
    st = analytics.stats(x, x * 0)
    ab = analytics.alpha_beta(x, spx, rf)
    row |= {"CAGR": st["CAGR"], "Sharpe xs T-bill": analytics.sharpe(x - rf.reindex(x.index).fillna(0.0)),
            "alpha/yr": ab["alpha/yr"], "alpha t": ab["alpha t"], "beta": ab["beta"]}
    if res is not None:
        row |= {"avg exposure": res.exposure.mean(), "turnover/yr": res.turnover.mean() * 252}
    return row


def boot(a, b):
    return " | ".join(f"{p}: {analytics.compare(a, b, a * 0, per)['diff']:+.3f} ({analytics.compare(a, b, a * 0, per)['ahead']:.0%})" for p, per in PERIODS[1:])


def main():
    pd.options.display.width = 280
    fmt = lambda v: f"{v:.3f}"
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=False)
    v7 = catalog.STRATEGIES["V6"][1]
    v6 = v7.but(smooth_floor=0.5)

    def run(c):
        return engine.run(vt.build_targets(c, market, hmm), market, c.execution, c.band_pct / len(c.assets), c.cost_bps)

    print("=== 1. Ranking: best (binary brake + re-entry) vs v7 vs v6, fixed and walk-forward ===")
    rows, runs = {}, {}
    entries = {"best (fixed)": cfg, "v7 smooth floor 0.25 (fixed)": v7, "v6 smooth floor 0.5 (fixed)": v6,
               "v7 + re-entry (fixed)": v7.but(reentry=True), "v6 + re-entry (fixed)": v6.but(reentry=True)}
    for n, c in entries.items():
        runs[n] = run(c)
    runs["best (walk-forward)"] = vt.run_walkforward(cfg, market, hmm)[0]
    runs["v7/v6 family (walk-forward, floor chosen yearly)"] = vt.run_walkforward(v7, market, hmm, grid=SMOOTH_GRID)[0]
    runs["v7/v6 + re-entry (walk-forward)"] = vt.run_walkforward(v7.but(reentry=True), market, hmm, grid=SMOOTH_GRID)[0]
    for n, res in runs.items():
        rows[n] = row_for(res.returns, market, res)
    spx = market.ret["SPY"].reindex(runs["best (fixed)"].returns.index)
    rows["SPX"] = row_for(spx, market)
    print(pd.DataFrame(rows).T.to_string(float_format=fmt))
    print("\nBootstrap, Sharpe difference vs best (share of 5000 paths ahead):")
    for n in ["v7 smooth floor 0.25 (fixed)", "v6 smooth floor 0.5 (fixed)", "v7 + re-entry (fixed)"]:
        print(f"  {n:45s} {boot(runs[n].returns, runs['best (fixed)'].returns)}")
    print(f"  {'v7/v6 family WF vs best WF':45s} {boot(runs['v7/v6 family (walk-forward, floor chosen yearly)'].returns, runs['best (walk-forward)'].returns)}")

    print("\n=== 2. Equity timing signals as an extra brake (target halved while the signal is on), fixed a-priori thresholds ===")
    print("  vix_term: VIX / VIX3M above 1.0 (on) until below 0.9 | vix_level: VIX above 30 until below 20 | vrp: SPY 21d realized vol above VIX until 3 pts below")
    print("  credit: HYG/IEF down 3% over 63d until back to 0 | spy_trend: SPY below its 200d average until back above")
    rows, truns = {}, {}
    for base_name, base_cfg in [("best", cfg), ("v7", v7)]:
        truns[f"{base_name}"] = run(base_cfg)
        rows[f"{base_name}"] = row_for(truns[base_name].returns, market, truns[base_name])
        for s in SIGNALS:
            n = f"{base_name} + {s}"
            truns[n] = run(base_cfg.but(timing=(s,)))
            rows[n] = row_for(truns[n].returns, market, truns[n])
        n = f"{base_name} + credit + vrp"
        truns[n] = run(base_cfg.but(timing=("credit", "vrp")))
        rows[n] = row_for(truns[n].returns, market, truns[n])
    for s in SIGNALS:
        n = f"no HMM brake, {s} as the only brake (re-entry kept)"
        truns[n] = run(cfg.but(brake=False, timing=(s,)))
        rows[n] = row_for(truns[n].returns, market, truns[n])
    t = pd.DataFrame(rows).T
    for m in ("Sharpe FULL", "MaxDD FULL", "Calmar FULL", "Sharpe 2020-now", "alpha/yr"):
        ref = t[m].copy()
        ref[:] = [t.loc["v7", m] if i.startswith("v7") else t.loc["best", m] for i in t.index]
        t[f"chg {m}"] = t[m] - ref
    print(t.to_string(float_format=fmt))

    print("\nBootstrap, Sharpe difference vs its own base (share of 5000 paths ahead):")
    for n in truns:
        if n in ("best", "v7"):
            continue
        ref = truns["v7"] if n.startswith("v7") else truns["best"]
        print(f"  {n:55s} {boot(truns[n].returns, ref.returns)}")

    cand = t.drop(["best", "v7"])
    cand = cand[cand.index.str.startswith("best")]
    top = list(cand.sort_values("Calmar FULL", ascending=False).index[:2])
    print(f"\n=== 3. Walk-forward of the top 2 timing additions to best: {top} ===")
    rows = {"best (walk-forward)": row_for(runs["best (walk-forward)"].returns, market, runs["best (walk-forward)"])}
    wf = {"best (walk-forward)": runs["best (walk-forward)"]}
    for n in top:
        s = tuple(n.replace("best + ", "").split(" + "))
        wf[n] = vt.run_walkforward(cfg.but(timing=s), market, hmm)[0]
        rows[f"{n} (walk-forward)"] = row_for(wf[n].returns, market, wf[n])
        print(f"  {n} WF vs best WF: {boot(wf[n].returns, runs['best (walk-forward)'].returns)}")
    print(pd.DataFrame(rows).T.to_string(float_format=fmt))

    fig, axes = plt.subplots(1, 3, figsize=(18, 0.36 * len(t) + 1.5), sharey=True)
    labels = list(t.index)
    for ax, m in zip(axes, ["chg Sharpe FULL", "chg MaxDD FULL", "chg Calmar FULL"]):
        v = t[m].to_numpy()
        ax.barh(range(len(v)), v, color=["#1a7f37" if x > 1e-9 else ("#cf222e" if x < -1e-9 else MUTED) for x in v], height=0.65)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(v)), labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_title(m.replace("chg ", "Change in ").replace(" FULL", "") + " vs its base" + (" (positive = smaller DD)" if "MaxDD" in m else ""), loc="left", fontsize=10, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "equity_timing_changes.png"), dpi=115, facecolor="white")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.1})
    show = [("best (fixed)", runs["best (fixed)"].returns, "#1a7f37", "-"), ("best (walk-forward)", runs["best (walk-forward)"].returns, "#1a7f37", ":"),
            ("v7 (fixed)", runs["v7 smooth floor 0.25 (fixed)"].returns, "#8250df", "-"), ("v6 (fixed)", runs["v6 smooth floor 0.5 (fixed)"].returns, "#2f6fdb", "-"),
            ("v7/v6 family (walk-forward)", runs["v7/v6 family (walk-forward, floor chosen yearly)"].returns, "#8250df", ":"), ("SPX", spx, MUTED, "-")]
    for n, r, col, ls in show:
        c = 100000 * (1 + r).cumprod()
        st = analytics.stats(r, r * 0)
        a1.plot(c.index, c, color=col, ls=ls, lw=1.3 if ls == "-" else 1.6,
                label=f"{n}: Sharpe {st['Sharpe rf=0']:.2f}, max DD {st['MaxDD']:.0%}, Calmar {st['Calmar']:.2f}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
        a2.plot(c.index, c / c.cummax() - 1, color=col, ls=ls, lw=0.8)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.legend(frameon=False, fontsize=8.5, loc="upper left")
    a1.set_title("best vs v7 vs v6 (Sharpe rf = 0, next open, costs and borrowing)", loc="left", color=INK, fontsize=12)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.set_title("Drawdown from previous peak", loc="left", color=INK, fontsize=11)
    for ax in (a1, a2):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.axvline(pd.Timestamp("2020-01-01"), color=INK, lw=0.8, ls=":")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    a2.xaxis.set_major_locator(mdates.YearLocator(2))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(os.path.join(ROOT, "results", "best_v7_v6.png"), dpi=120, bbox_inches="tight", facecolor="white")
    t.to_csv(os.path.join(ROOT, "results", "equity_timing.csv"))
    print("\nCharts: results/equity_timing_changes.png, results/best_v7_v6.png")


if __name__ == "__main__":
    main()
