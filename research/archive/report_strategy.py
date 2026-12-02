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
from qlab.strategies import hmm_vol_bands as strat

warnings.filterwarnings("ignore")

PERIODS = [("2007-2019", ("2007-02-01", "2019-12-31")), ("2020-now", ("2020-01-01", None)),
           ("OOS 2009-now", ("2009-01-01", None)), ("FULL 2007-now", ("2007-02-01", None))]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"


def pstats(r, per):
    x = analytics.window(r, per)
    st = analytics.stats(x, x * 0)
    return {"Sharpe": st["Sharpe rf=0"], "MaxDD": st["MaxDD"], "Calmar": st["Calmar"], "CAGR": st["CAGR"],
            "Vol": x.std() * np.sqrt(252), "$100k": 100000 * (1 + x).prod()}


def main():
    pd.options.display.width = 230
    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    fixed = strat.run(cfg, market, hmm)
    wf, picks = strat.run_walkforward(cfg, market, hmm)
    spx = market.ret["SPY"].reindex(fixed.returns.index)
    series = {"Rule G + inverse vol (fixed)": (fixed.returns, "#1a7f37", "-"),
              "Rule G + inverse vol (walk-forward)": (wf.returns, "#2f6fdb", "--"),
              "SPX buy & hold": (spx, MUTED, "-")}

    print("Strategy: rule G (HMM vol forecast; 1.5x when 20-30% for 10 days, 0.5x above 30% until below 20%),")
    print("inverse-vol weights (63d), XOM <= 5%, daily TLT bond rule, next-open execution, costs and borrowing included.\n")
    for pname, per in PERIODS:
        t = pd.DataFrame({n: pstats(r, per) for n, (r, _, _) in series.items()}).T
        print(f"--- {pname} ---")
        print(t.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 1000 else f"{v:,.0f}"))
        print()
    print("Walk-forward picks (chosen each January from past data only):")
    print(picks.to_string())
    print("\nBootstrap vs SPX, Sharpe (rf=0) difference, share of 5000 paths ahead:")
    for n in list(series)[:2]:
        r = series[n][0]
        print(f"  {n:38s} " + " | ".join(
            f"{p}: {analytics.compare(r, spx, r * 0, per)['diff']:+.2f} ({analytics.compare(r, spx, r * 0, per)['ahead']:.0%})"
            for p, per in PERIODS[:2]))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.1})
    for n, (r, col, ls) in series.items():
        c = 100000 * (1 + r).cumprod()
        s = pstats(r, (None, None))
        a1.plot(c.index, c, color=col, ls=ls, lw=1.4,
                label=f"{n}: Sharpe {s['Sharpe']:.2f}, max DD {s['MaxDD']:.0%}, Calmar {s['Calmar']:.2f}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
        a2.plot(c.index, c / c.cummax() - 1, color=col, ls=ls, lw=0.9)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.set_title("Rule G + inverse-vol weights, fixed vs walk-forward, Feb 2007 - now (Sharpe rf = 0)", loc="left", color=INK, fontsize=12)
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
    out = os.path.join(ROOT, "results", "strategy_rule_g_invvol.png")
    fig.savefig(out, dpi=125, bbox_inches="tight", facecolor="white")
    pd.DataFrame({n: (1 + r).cumprod() for n, (r, _, _) in series.items()}).resample("M").last().to_csv(
        os.path.join(ROOT, "results", "strategy_rule_g_invvol_monthly.csv"))
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
