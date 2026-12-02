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
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    gcfg = ruleg.Config()
    runs = {}
    runs["Vol target 6% + HMM brake (fixed)"] = vt.run(cfg, market, hmm)
    wf, picks = vt.run_walkforward(cfg, market, hmm)
    runs["Vol target + HMM brake (walk-forward)"] = wf
    runs["Vol target 6%, no brake (fixed)"] = vt.run(cfg.but(brake=False), market, hmm)
    wf_nb, _ = vt.run_walkforward(cfg.but(brake=False), market, hmm)
    runs["Vol target, no brake (walk-forward)"] = wf_nb
    runs["Rule G + inverse vol (fixed)"] = ruleg.run(gcfg, market, hmm)
    runs["Rule G + inverse vol (walk-forward)"] = ruleg.run_walkforward(gcfg, market, hmm)[0]
    idx = runs["Rule G + inverse vol (fixed)"].returns.index
    spx = market.ret["SPY"].reindex(idx)

    rows = {}
    for n, res in list(runs.items()) + [("SPX buy & hold", None)]:
        r = spx if res is None else res.returns
        row = {}
        for p, per in PERIODS:
            s = ps(r, per)
            row |= {f"Sharpe {p}": s["Sharpe"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"]}
        f = ps(r, PERIODS[-1][1])
        row |= {"CAGR": f["CAGR"], "Vol": f["Vol"]}
        if res is not None:
            row |= {"avg exposure": res.exposure.mean(), "big trades": int((res.trades.abs() >= 0.05).sum().sum()),
                    "turnover/yr": res.turnover.mean() * 252}
        rows[n] = row
    print("=== Sharpe with rf = 0, next-open execution, costs and borrowing included ===")
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nWalk-forward picks, vol target + brake (chosen each January from past data only):")
    print(picks.to_string(formatters={"target_vol": "{:.0%}".format, "brake_on": "{:.0%}".format, "brake_off": "{:.0%}".format}))

    print("\nBootstrap of the Sharpe difference, walk-forward versions (share of 5000 paths ahead):")
    me = runs["Vol target + HMM brake (walk-forward)"].returns
    for other in ["SPX", "Vol target, no brake (walk-forward)", "Rule G + inverse vol (walk-forward)"]:
        o = spx if other == "SPX" else runs[other].returns
        parts = [f"{p}: {analytics.compare(me, o, me * 0, per)['diff']:+.3f} ({analytics.compare(me, o, me * 0, per)['ahead']:.0%})"
                 for p, per in PERIODS[:2]]
        print(f"  vol target + brake WF minus {other:38s} " + " | ".join(parts))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.1})
    show = {"Vol target + HMM brake (walk-forward)": ("#1a7f37", "-"), "Vol target 6% + HMM brake (fixed)": ("#1a7f37", "--"),
            "Rule G + inverse vol (walk-forward)": ("#e4572e", "-"), "SPX buy & hold": (MUTED, "-")}
    for n, (col, ls) in show.items():
        r = spx if n == "SPX buy & hold" else runs[n].returns
        c = 100000 * (1 + r).cumprod()
        s = ps(r, (None, None))
        a1.plot(c.index, c, color=col, ls=ls, lw=1.4,
                label=f"{n}: Sharpe {s['Sharpe']:.2f}, max DD {s['MaxDD']:.0%}, Calmar {s['Calmar']:.2f}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
        a2.plot(c.index, c / c.cummax() - 1, color=col, ls=ls, lw=0.9)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.set_title("Inverse-vol direction, 6% vol target, HMM brake: fixed vs walk-forward vs rule G and SPX (Sharpe rf = 0)", loc="left", color=INK, fontsize=12)
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    a2.set_title("Drawdown from previous peak", loc="left", color=INK, fontsize=11)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    for ax in (a1, a2):
        ax.axvline(pd.Timestamp("2020-01-01"), color=INK, lw=0.8, ls=":")
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    a2.xaxis.set_major_locator(mdates.YearLocator(2))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    out = os.path.join(ROOT, "results", "vol_target_brake.png")
    fig.savefig(out, dpi=125, bbox_inches="tight", facecolor="white")
    pd.DataFrame(rows).T.to_csv(os.path.join(ROOT, "results", "vol_target_brake.csv"))
    picks.to_csv(os.path.join(ROOT, "results", "vol_target_brake_wf_picks.csv"))
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
