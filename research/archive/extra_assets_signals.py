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
from qlab import analytics, engine, signals
from qlab.data import load_market
from qlab.strategies import catalog
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")

BASE = ("SPY", "QQQ", "GLD", "TLT", "XOM")
NEW = ("EFA", "EEM", "IEF", "SHY", "DBC", "TIP", "LQD")
ALL = BASE + NEW
PERIODS = [("FULL", ("2007-02-01", None)), ("2007-2019", ("2007-02-01", "2019-12-31")),
           ("2020-now", ("2020-01-01", None)), ("OOS 2009-now", ("2009-01-01", None))]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"


def row_for(r, market, res=None):
    rf, spx = market.cash, market.ret["SPY"]
    row = {}
    for p, per in PERIODS[:3]:
        x = analytics.window(r, per)
        st = analytics.stats(x, x * 0)
        row |= {f"Sharpe {p}": st["Sharpe rf=0"], f"MaxDD {p}": st["MaxDD"], f"Calmar {p}": st["Calmar"]}
    x = analytics.window(r, PERIODS[0][1])
    st = analytics.stats(x, x * 0)
    ab = analytics.alpha_beta(x, spx, rf)
    row |= {"CAGR": st["CAGR"], "Vol": x.std() * np.sqrt(252), "Sharpe xs T-bill": analytics.sharpe(x - rf.reindex(x.index).fillna(0.0)),
            "alpha/yr": ab["alpha/yr"], "alpha t": ab["alpha t"], "beta": ab["beta"], "corr SPX": ab["corr"],
            "up capture": ab["up capture"], "down capture": ab["down capture"]}
    if res is not None:
        row |= {"avg exposure": res.exposure.mean(), "turnover/yr": res.turnover.mean() * 252}
    return row


def main():
    pd.options.display.width = 280
    fmt = lambda v: f"{v:.3f}"
    cfg = vt.Config()
    market = load_market(ALL, cfg.cash, start=cfg.data_start, borrow_spread=cfg.borrow_spread, refresh=os.environ.get("DATA_OFFLINE") != "1")
    hmm = signals.hmm_spy.compute(cfg.hmm_params, refresh=False)
    spx = market.ret["SPY"]

    def run(c):
        return engine.run(vt.build_targets(c, market, hmm), market, c.execution, c.band_pct / len(c.assets), c.cost_bps)

    print("=== 0. Alpha and beta of the kept strategies vs SPX (daily returns over T-bills, 2007-now) ===")
    rows = {}
    for name, (module, c, desc) in catalog.STRATEGIES.items():
        res = module.run(c, market, hmm)
        rows[name] = row_for(res.returns, market, res)
    rows["SPX buy & hold"] = row_for(spx.reindex(res.returns.index), market)
    print(pd.DataFrame(rows).T[["alpha/yr", "alpha t", "beta", "corr SPX", "up capture", "down capture", "Sharpe FULL", "CAGR", "Vol"]].to_string(float_format=fmt))

    exps = {"Base: SPY QQQ GLD TLT XOM": cfg}
    for a in NEW:
        exps[f"+ {a}"] = cfg.but(assets=BASE + (a,))
    exps["+ IEF TIP (intermediate + inflation bonds)"] = cfg.but(assets=BASE + ("IEF", "TIP"))
    exps["+ EFA EEM (international stocks)"] = cfg.but(assets=BASE + ("EFA", "EEM"))
    exps["+ EFA IEF DBC (intl, bonds, commodities)"] = cfg.but(assets=BASE + ("EFA", "IEF", "DBC"))
    exps["All 12 assets"] = cfg.but(assets=ALL)
    exps["All except SHY (11)"] = cfg.but(assets=tuple(a for a in ALL if a != "SHY"))
    exps["Base + trend filter (above 200d avg)"] = cfg.but(trend_window=200)
    exps["Base + momentum (best 3 of 5)"] = cfg.but(momentum_top=3)
    exps["All 11 + trend filter"] = cfg.but(assets=tuple(a for a in ALL if a != "SHY"), trend_window=200)
    exps["All 11 + momentum (best 6 of 11)"] = cfg.but(assets=tuple(a for a in ALL if a != "SHY"), momentum_top=6)
    exps["All 11 + trend + momentum"] = cfg.but(assets=tuple(a for a in ALL if a != "SHY"), trend_window=200, momentum_top=6)
    exps["Base, risk-parity weights"] = cfg.but(weighting="risk_parity")
    exps["Base, min-variance weights"] = cfg.but(weighting="min_variance")
    exps["All 11, risk-parity weights"] = cfg.but(assets=tuple(a for a in ALL if a != "SHY"), weighting="risk_parity")

    print("\n=== 1. Extra assets, signals and weightings on top of the best strategy (6% target, brake, re-entry; fixed settings) ===")
    rows, runs = {}, {}
    for name, c in exps.items():
        runs[name] = run(c)
        rows[name] = row_for(runs[name].returns, market, runs[name])
    t = pd.DataFrame(rows).T
    base = t.iloc[0]
    for m in ("Sharpe FULL", "MaxDD FULL", "Calmar FULL", "Sharpe 2020-now", "alpha/yr"):
        t[f"chg {m}"] = t[m] - base[m]
    print(t.to_string(float_format=fmt))

    W = vt.build_targets(exps["All 12 assets"], market, hmm)
    print("\nAverage weight (share of NAV) with all 12 assets:", ", ".join(f"{a} {w:.0%}" for a, w in W.mean().sort_values(ascending=False).items()))

    cand = t.drop(t.index[0])
    top = list(cand.sort_values("Calmar FULL", ascending=False).index[:4])
    print(f"\n=== 2. Walk-forward (each January, settings from past data only) for the top 4 by Calmar: {top} ===")
    rows, wf = {}, {}
    for name in ["Base: SPY QQQ GLD TLT XOM"] + top:
        wf[name], _ = vt.run_walkforward(exps[name], market, hmm)
        rows[name] = row_for(wf[name].returns, market, wf[name])
    rows["SPX buy & hold"] = row_for(spx.reindex(wf[top[0]].returns.index), market)
    print(pd.DataFrame(rows).T.to_string(float_format=fmt))
    print("\nBootstrap, walk-forward vs base walk-forward (Sharpe difference, share of 5000 paths ahead):")
    b = wf["Base: SPY QQQ GLD TLT XOM"].returns
    for name in top:
        a = wf[name].returns
        print(f"  {name:45s} " + " | ".join(f"{p}: {analytics.compare(a, b, a * 0, per)['diff']:+.3f} ({analytics.compare(a, b, a * 0, per)['ahead']:.0%})" for p, per in PERIODS[1:]))

    print("\n=== 3. Fair-test fixes: bond rule on every bond fund, and trend-filtered weight goes to cash ===")
    bonds = ("IEF", "TIP", "LQD", "SHY")
    fixes = {
        "Base: SPY QQQ GLD TLT XOM": cfg,
        "+ IEF, bond rule on IEF": cfg.but(assets=BASE + ("IEF",), extra_bonds=bonds),
        "+ TIP, bond rule on TIP": cfg.but(assets=BASE + ("TIP",), extra_bonds=bonds),
        "+ IEF TIP LQD, bond rule on all": cfg.but(assets=BASE + ("IEF", "TIP", "LQD"), extra_bonds=bonds),
        "All 11, bond rule on all bonds": cfg.but(assets=tuple(a for a in ALL if a != "SHY"), extra_bonds=bonds),
        "Base + trend filter -> cash": cfg.but(trend_window=200, trend_to_cash=True),
        "Base + trend filter -> cash (100d)": cfg.but(trend_window=100, trend_to_cash=True),
        "All 11, bond rule + trend -> cash": cfg.but(assets=tuple(a for a in ALL if a != "SHY"), extra_bonds=bonds, trend_window=200, trend_to_cash=True),
    }
    frows = {}
    for name, c in fixes.items():
        res = run(c)
        frows[name] = row_for(res.returns, market, res)
    ft = pd.DataFrame(frows).T
    for m in ("Sharpe FULL", "MaxDD FULL", "Calmar FULL", "Sharpe 2020-now"):
        ft[f"chg {m}"] = ft[m] - ft.iloc[0][m]
    print(ft.to_string(float_format=fmt))
    print("\nStand-alone buy & hold of each asset 2007-now (Sharpe rf=0 / CAGR / MaxDD):")
    for a in ALL:
        st = analytics.stats(analytics.window(market.ret[a], PERIODS[0][1]), analytics.window(market.ret[a], PERIODS[0][1]) * 0)
        st20 = analytics.stats(analytics.window(market.ret[a], PERIODS[2][1]), analytics.window(market.ret[a], PERIODS[2][1]) * 0)
        print(f"  {a:4s} Sharpe {st['Sharpe rf=0']:.2f} (2020-now {st20['Sharpe rf=0']:.2f}), CAGR {st['CAGR']:.1%}, MaxDD {st['MaxDD']:.0%}, corr with SPY {market.ret[a].corr(spx):+.2f}")
    ft.to_csv(os.path.join(ROOT, "results", "extra_assets_fixes.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(18, 0.36 * len(t) + 1.5), sharey=True)
    labels = list(t.index)
    for ax, (m, good) in zip(axes, [("chg Sharpe FULL", "higher"), ("chg MaxDD FULL", "higher"), ("chg Calmar FULL", "higher")]):
        v = t[m].to_numpy()
        ax.barh(range(len(v)), v, color=["#1a7f37" if x > 0 else "#cf222e" for x in v], height=0.65)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(v)), labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_title(f"{m.replace('chg ', 'Change in ').replace(' FULL', '')} vs base" + (" (positive = smaller drawdown)" if "MaxDD" in m else ""), loc="left", fontsize=10, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "extra_assets_changes.png"), dpi=115, facecolor="white")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.1})
    cols = ["#1a7f37", "#2f6fdb", "#e4572e", "#8250df", "#bf8700"]
    for (name, res), col in zip(wf.items(), cols):
        c = 100000 * (1 + res.returns).cumprod()
        r = rows[name]
        a1.plot(c.index, c, color=col, lw=1.3, label=f"{name} (WF): Sharpe {r['Sharpe FULL']:.2f}, max DD {r['MaxDD FULL']:.0%}, Calmar {r['Calmar FULL']:.2f}, alpha {r['alpha/yr']:.1%}, beta {r['beta']:.2f}")
        a2.plot(c.index, c / c.cummax() - 1, color=col, lw=0.8)
    s = spx.reindex(res.returns.index)
    c = 100000 * (1 + s).cumprod()
    a1.plot(c.index, c, color=MUTED, lw=1.1, label="SPX buy & hold")
    a2.plot(c.index, c / c.cummax() - 1, color=MUTED, lw=0.8)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.legend(frameon=False, fontsize=8, loc="upper left")
    a1.set_title("Best strategy with extra assets / signals, walk-forward (Sharpe rf = 0)", loc="left", color=INK, fontsize=12)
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
    fig.savefig(os.path.join(ROOT, "results", "extra_assets_walkforward.png"), dpi=120, bbox_inches="tight", facecolor="white")
    t.to_csv(os.path.join(ROOT, "results", "extra_assets_signals.csv"))
    print("\nCharts: results/extra_assets_changes.png, results/extra_assets_walkforward.png")


if __name__ == "__main__":
    main()
