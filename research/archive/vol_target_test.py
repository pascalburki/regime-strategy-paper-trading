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
from qlab.strategies import hmm_vol_bands as ruleg
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")

PERIODS = [("2007-2019", ("2007-02-01", "2019-12-31")), ("2020-now", ("2020-01-01", None)),
           ("OOS 2009-now", ("2009-01-01", None)), ("FULL", ("2007-02-01", None))]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"


def ps(r, per):
    x = analytics.window(r, per)
    st = analytics.stats(x, x * 0)
    return {"Sharpe": st["Sharpe rf=0"], "MaxDD": st["MaxDD"], "Calmar": st["Calmar"], "CAGR": st["CAGR"], "Vol": x.std() * np.sqrt(252)}


def main():
    pd.options.display.width = 250
    gcfg = ruleg.Config()
    market, hmm = ruleg.load(gcfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    cfg = vt.Config()
    spx = market.ret["SPY"]

    rows, runs, parts = {}, {}, {}
    for tv, vl in itertools.product([0.06, 0.08, 0.10, 0.12], [20, 63]):
        c = cfg.but(target_vol=tv, vol_lookback=vl)
        W, scale, vol = vt.build_targets(c, market, return_parts=True)
        res = engine.run(W, market, c.execution, c.band_pct / len(c.assets), c.cost_bps)
        name = f"Vol target {tv:.0%}, vol over {vl}d"
        runs[name], parts[name] = res, (scale, vol)
        row = {}
        for p, per in PERIODS:
            s = ps(res.returns, per)
            row |= {f"Sharpe {p}": s["Sharpe"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"]}
        row |= {"CAGR": ps(res.returns, PERIODS[-1][1])["CAGR"], "Vol": ps(res.returns, PERIODS[-1][1])["Vol"],
                "avg exposure": scale.mean(), "days at 1.5x cap": (scale >= 1.499).mean(),
                "turnover/yr": res.turnover.mean() * 252, "big trades": int((res.trades.abs() >= 0.05).sum().sum())}
        rows[name] = row
    wf, picks = vt.run_walkforward(cfg, market)
    runs["Vol target, walk-forward"] = wf
    g = ruleg.run(gcfg, market, hmm)
    gwf, _ = ruleg.run_walkforward(gcfg, market, hmm)
    runs["Rule G + inverse vol (fixed)"] = g
    runs["Rule G + inverse vol (walk-forward)"] = gwf
    for n in ["Vol target, walk-forward", "Rule G + inverse vol (fixed)", "Rule G + inverse vol (walk-forward)"]:
        res = runs[n]
        row = {}
        for p, per in PERIODS:
            s = ps(res.returns, per)
            row |= {f"Sharpe {p}": s["Sharpe"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"]}
        row |= {"CAGR": ps(res.returns, PERIODS[-1][1])["CAGR"], "Vol": ps(res.returns, PERIODS[-1][1])["Vol"],
                "avg exposure": res.exposure.mean(), "turnover/yr": res.turnover.mean() * 252,
                "big trades": int((res.trades.abs() >= 0.05).sum().sum())}
        rows[n] = row
    s_idx = g.returns.index
    sp = spx.reindex(s_idx)
    row = {}
    for p, per in PERIODS:
        s = ps(sp, per)
        row |= {f"Sharpe {p}": s["Sharpe"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"]}
    rows["SPX buy & hold"] = row | {"CAGR": ps(sp, PERIODS[-1][1])["CAGR"], "Vol": ps(sp, PERIODS[-1][1])["Vol"]}
    t = pd.DataFrame(rows).T
    print("=== Inverse-vol direction x (target vol / realized portfolio vol), capped at 1.5x; Sharpe rf = 0 ===")
    print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nWalk-forward picks (vol target):")
    print(picks.to_string())

    print("\nBootstrap of the Sharpe difference (share of 5000 paths ahead):")
    ref = runs["Rule G + inverse vol (walk-forward)"].returns
    for n in ["Vol target, walk-forward"] + [k for k in runs if k.startswith("Vol target 8%") or k.startswith("Vol target 10%")]:
        r = runs[n].returns
        out = []
        for p, per in PERIODS[:2]:
            a = analytics.compare(r, sp, r * 0, per)
            b = analytics.compare(r, ref, r * 0, per)
            out.append(f"{p}: vs SPX {a['diff']:+.2f} ({a['ahead']:.0%}), vs rule G WF {b['diff']:+.2f} ({b['ahead']:.0%})")
        print(f"  {n:32s} " + " | ".join(out))

    best_fixed = max([k for k in rows if k.startswith("Vol target ") and "walk" not in k],
                     key=lambda k: rows[k]["Calmar FULL"])
    scale, vol = parts[best_fixed]
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(14, 11), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1], "hspace": 0.14})
    show = {"Vol target, walk-forward": ("#1a7f37", "-"), best_fixed: ("#2f6fdb", "--"),
            "Rule G + inverse vol (walk-forward)": ("#e4572e", "-")}
    for n, (col, ls) in show.items():
        r = runs[n].returns
        c = 100000 * (1 + r).cumprod()
        s = ps(r, (None, None))
        a1.plot(c.index, c, color=col, ls=ls, lw=1.4, label=f"{n}: Sharpe {s['Sharpe']:.2f}, max DD {s['MaxDD']:.0%}, Calmar {s['Calmar']:.2f}")
        a2.plot(c.index, c / c.cummax() - 1, color=col, ls=ls, lw=0.9)
    c = 100000 * (1 + sp).cumprod()
    s = ps(sp, (None, None))
    a1.plot(c.index, c, color=MUTED, lw=1.2, label=f"SPX buy & hold: Sharpe {s['Sharpe']:.2f}, max DD {s['MaxDD']:.0%}, Calmar {s['Calmar']:.2f}")
    a2.plot(c.index, c / c.cummax() - 1, color=MUTED, lw=0.9)
    a3.plot(scale.index, scale, color="#2f6fdb", lw=0.9, label=f"exposure ({best_fixed})")
    a3.plot(vol.index, vol, color="#8250df", lw=0.8, label="realized portfolio vol of the inverse-vol direction")
    a3.axhline(1.5, color=MUTED, ls="--", lw=0.8)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.set_title("Inverse-vol direction scaled to a volatility target (max 1.5x) vs rule G; Sharpe rf = 0", loc="left", color=INK, fontsize=12)
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    a2.set_title("Drawdown from previous peak", loc="left", color=INK, fontsize=11)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a3.set_title("Exposure (x) and realized portfolio vol", loc="left", color=INK, fontsize=11)
    a3.legend(frameon=False, fontsize=9, loc="upper right")
    for ax in (a1, a2, a3):
        ax.axvline(pd.Timestamp("2020-01-01"), color=INK, lw=0.8, ls=":")
        ax.grid(axis="y", color=GRID, lw=0.6)
        for spn in ("top", "right"):
            ax.spines[spn].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    a3.xaxis.set_major_locator(mdates.YearLocator(2))
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    out = os.path.join(ROOT, "results", "vol_target.png")
    fig.savefig(out, dpi=125, bbox_inches="tight", facecolor="white")
    t.to_csv(os.path.join(ROOT, "results", "vol_target.csv"))
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
