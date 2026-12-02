import itertools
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
from qlab.portfolio.scaling import realized_vol
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")

PERIODS = [("FULL", ("2007-02-01", None)), ("2007-2019", ("2007-02-01", "2019-12-31")),
           ("2020-now", ("2020-01-01", None)), ("OOS 2009-now", ("2009-01-01", None))]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"


def metrics(r, per, rf=None):
    x = analytics.window(r, per)
    st = analytics.stats(x, x * 0)
    out = {"Sharpe": st["Sharpe rf=0"], "MaxDD": st["MaxDD"], "Calmar": st["Calmar"], "CAGR": st["CAGR"], "Vol": x.std() * np.sqrt(252)}
    if rf is not None:
        out["Sharpe xs T-bill"] = analytics.sharpe(x - rf.reindex(x.index).fillna(0.0))
    return out


def row_for(r, rf, res=None):
    row = {}
    for p, per in PERIODS:
        m = metrics(r, per, rf)
        row |= {f"Sharpe {p}": m["Sharpe"], f"MaxDD {p}": m["MaxDD"], f"Calmar {p}": m["Calmar"], f"CAGR {p}": m["CAGR"]}
    f = metrics(r, PERIODS[0][1], rf)
    row |= {"Sharpe xs T-bill FULL": f["Sharpe xs T-bill"], "Vol FULL": f["Vol"]}
    if res is not None:
        row |= {"avg exposure": res.exposure.mean(), "max exposure": res.exposure.max()}
    return row


def walkforward_select(runs, keys, rf, score, first_oos=2009):
    idx = runs[keys[0]].returns.index
    picks, parts = {}, []
    for y in sorted(set(idx.year)):
        if y < first_oos:
            k = keys[len(keys) // 2]
        else:
            past = ("2007-02-01", f"{y - 1}-12-31")
            s = {k: score(analytics.window(runs[k].returns, past), rf) for k in keys}
            isl = {k: np.mean([s[keys[j]] for j in range(max(0, i - 1), min(len(keys), i + 2))]) for i, k in enumerate(keys)}
            k = max(isl, key=isl.get)
            picks[y] = k
        parts.append(runs[k].returns[idx.year == y])
    return pd.concat(parts), picks


def main():
    pd.options.display.width = 270
    fmt = lambda v: f"{v:.3f}"
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=False)
    cheap = load_market(cfg.assets, cfg.cash, start=cfg.data_start, borrow_spread=0.005, refresh=False)
    rf = market.cash.reindex(market.index)
    cache = {}

    def run(c, mk=market):
        key = (repr(c), id(mk))
        if key not in cache:
            cache[key] = engine.run(vt.build_targets(c, mk, hmm), mk, c.execution, c.band_pct / len(c.assets), c.cost_bps)
        return cache[key]

    base = run(cfg)
    idx = base.returns.index
    spx = market.ret["SPY"].reindex(idx)

    print("=== 1. Can the target set itself? (all other settings = default: brake + re-entry) ===")
    rows, curves = {}, {}
    rows["Fixed 6%"] = row_for(base.returns, rf, base)
    for k in (0.5, 0.65, 0.8, 1.0):
        c = cfg.but(target_mode="mix", target_ratio=k)
        rows[f"Mix-relative: {k} x long-run median vol of the 5-asset mix"] = row_for(run(c).returns, rf, run(c))
    for k in (0.3, 0.43, 0.55, 0.7):
        c = cfg.but(target_mode="spy", target_ratio=k)
        rows[f"SPY-relative: {k} x long-run median SPY vol (since 1993)"] = row_for(run(c).returns, rf, run(c))
    targets = [0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12]
    truns = {t: run(cfg.but(target_vol=t)) for t in targets}
    crit = {
        "Sharpe rf=0": lambda r, rf_: analytics.sharpe(r),
        "Sharpe over T-bills": lambda r, rf_: analytics.sharpe(r - rf_.reindex(r.index).fillna(0.0)),
        "Calmar": lambda r, rf_: analytics.stats(r, r * 0)["Calmar"],
    }
    wf_picks = {}
    for name, f in crit.items():
        r, picks = walkforward_select(truns, targets, rf, f)
        rows[f"Walk-forward target, chosen yearly by best past {name}"] = row_for(r, rf)
        wf_picks[name] = picks
        curves[name] = r
    rows["SPX buy & hold"] = row_for(spx, rf)
    t1 = pd.DataFrame(rows).T
    cols = [c for c in t1.columns if not c.startswith("CAGR ") or c in ("CAGR FULL", "CAGR 2020-now")]
    print(t1[cols].to_string(float_format=fmt))
    print("\nTargets the walk-forward picked each year:")
    print(pd.DataFrame(wf_picks).to_string(float_format=lambda v: f"{v:.0%}"))
    d = vt.direction(cfg, market)
    vol = realized_vol(d, market.ret, cfg.vol_lookback)
    implied = {"mix 0.65x": vt.base_target(cfg.but(target_mode="mix", target_ratio=0.65), market, vol),
               "SPY 0.43x": vt.base_target(cfg.but(target_mode="spy", target_ratio=0.43), market, vol)}
    for n, s in implied.items():
        print(f"  implied target {n}: 2008 {s.loc['2008'].mean():.1%}, 2012 {s.loc['2012'].mean():.1%}, 2020 {s.loc['2020'].mean():.1%}, now {s.iloc[-1]:.1%}")

    print("\n=== 2. Leverage: higher target x higher exposure cap, borrowing at T-bill + 1.5% vs + 0.5% ===")
    rows = {}
    for spread, mk in [("+1.5%", market), ("+0.5%", cheap)]:
        for t, cap in itertools.product([0.06, 0.08, 0.10, 0.12, 0.15, 0.18], [1.5, 2.0, 3.0]):
            res = run(cfg.but(target_vol=t, max_exposure=cap), mk)
            rows[(spread, t, cap)] = row_for(res.returns, rf, res)
    rows[("SPX", "", "")] = row_for(spx, rf)
    t2 = pd.DataFrame(rows).T
    t2.index.names = ["borrow", "target", "cap"]
    show = ["CAGR FULL", "CAGR 2020-now", "Sharpe FULL", "Sharpe 2020-now", "Sharpe xs T-bill FULL", "MaxDD FULL", "MaxDD 2020-now",
            "Calmar FULL", "Calmar 2020-now", "Vol FULL", "avg exposure", "max exposure"]
    print(t2[show].to_string(float_format=fmt))
    spx_full, spx_after = t2.loc[("SPX", "", ""), "CAGR FULL"], t2.loc[("SPX", "", ""), "CAGR 2020-now"]
    beat = t2[(t2["CAGR FULL"] > spx_full) & (t2["CAGR 2020-now"] > spx_after)].drop(("SPX", "", ""), errors="ignore")
    print(f"\nBeats SPX on return in BOTH the full sample ({spx_full:.1%}) and after 2020 ({spx_after:.1%}):")
    print(beat[show].to_string(float_format=fmt) if len(beat) else "  none")

    print("\n=== 3. Same risk as SPX: what return does the strategy make at SPX's drawdown or volatility? ===")
    for t in (0.15, 0.18):
        r = run(cfg.but(target_vol=t, max_exposure=3.0), cheap).returns
        print(f"  target {t:.0%}, cap 3x, borrow +0.5%: CAGR {metrics(r, PERIODS[0][1])['CAGR']:.1%} vs SPX {spx_full:.1%}; "
              f"vol {metrics(r, PERIODS[0][1])['Vol']:.1%} vs {metrics(spx, PERIODS[0][1])['Vol']:.1%}; "
              f"MaxDD {metrics(r, PERIODS[0][1])['MaxDD']:.1%} vs {metrics(spx, PERIODS[0][1])['MaxDD']:.1%}")

    lev = cfg.but(target_vol=0.12, max_exposure=3.0)
    lev_r = run(lev, cheap)
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(14, 12), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1], "hspace": 0.12})
    lines = [("Default: 6% target, 1.5x cap", base.returns, "#1a7f37"),
             ("Levered: 12% target, 3x cap, borrow T-bill + 0.5%", lev_r.returns, "#e4572e"),
             ("Walk-forward target (by Sharpe over T-bills)", curves["Sharpe over T-bills"], "#2f6fdb"),
             ("SPX buy & hold", spx, MUTED)]
    for n, r, col in lines:
        c = 100000 * (1 + r).cumprod()
        m = metrics(r, (None, None))
        a1.plot(c.index, c, color=col, lw=1.3, label=f"{n}: CAGR {m['CAGR']:.1%}, Sharpe {m['Sharpe']:.2f}, max DD {m['MaxDD']:.0%}, Calmar {m['Calmar']:.2f}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
        a2.plot(c.index, c / c.cummax() - 1, color=col, lw=0.9)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.legend(frameon=False, fontsize=8.5, loc="upper left")
    a1.set_title("Leverage turns the strategy's higher Sharpe into return (Sharpe rf = 0, costs and borrowing included)", loc="left", color=INK, fontsize=12)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.set_title("Drawdown from previous peak", loc="left", color=INK, fontsize=11)
    a3.plot(lev_r.exposure.index, lev_r.exposure, color="#e4572e", lw=0.8, label="levered exposure")
    a3.plot(base.exposure.index, base.exposure, color="#1a7f37", lw=0.8, label="default exposure")
    a3.set_title("Exposure (x)", loc="left", color=INK, fontsize=11)
    a3.legend(frameon=False, fontsize=9, loc="upper left")
    for ax in (a1, a2, a3):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.axvline(pd.Timestamp("2020-01-01"), color=INK, lw=0.8, ls=":")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    a3.xaxis.set_major_locator(mdates.YearLocator(2))
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    out = os.path.join(ROOT, "results", "adaptive_target_leverage.png")
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor="white")
    t1.to_csv(os.path.join(ROOT, "results", "adaptive_target.csv"))
    t2.to_csv(os.path.join(ROOT, "results", "leverage_grid.csv"))
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
