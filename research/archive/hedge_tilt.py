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
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")

PERIODS = [("FULL", ("2007-02-01", None)), ("2007-2015", ("2007-02-01", "2015-12-31")), ("2016-now", ("2016-01-01", None)),
           ("2007-2019", ("2007-02-01", "2019-12-31")), ("2020-now", ("2020-01-01", None))]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"


def row_for(r, market, res=None):
    row = {}
    for p, per in PERIODS:
        x = analytics.window(r, per)
        s = analytics.stats(x, x * 0)
        row |= {f"Sharpe {p}": s["Sharpe rf=0"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"], f"CAGR {p}": s["CAGR"]}
    ab = analytics.alpha_beta(analytics.window(r, PERIODS[0][1]), market.ret["SPY"], market.cash)
    row |= {"alpha/yr": ab["alpha/yr"], "beta": ab["beta"]}
    if res is not None:
        h = res.holdings.reindex(r.index)
        row |= {"avg SPY": h["SPY"].mean(), "avg GLD": h["GLD"].mean(), "avg TLT": h["TLT"].mean() if "TLT" in h else 0.0,
                "avg exposure": h.drop(columns="CASH").sum(axis=1).mean(), "turnover/yr": res.turnover.mean() * 252}
    return row


def main():
    pd.options.display.width = 280
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=False)
    no_tlt = cfg.but(assets=("SPY", "QQQ", "GLD", "XOM"), bond="")
    variants = {
        "V7 (current)": cfg,
        "A. Drop TLT, GLD only hedge": no_tlt,
        "B. TLT capped at 10% of portfolio": cfg.but(caps={"XOM": 0.05, "TLT": 0.10}),
        "C. TLT capped at 5%": cfg.but(caps={"XOM": 0.05, "TLT": 0.05}),
        "D. Uptrend (SPY > 200d): halve GLD+TLT, move to SPY": cfg.but(tilt="spy_trend", tilt_factor=0.5),
        "E. Uptrend: cut GLD+TLT to 25%, move to SPY": cfg.but(tilt="spy_trend", tilt_factor=0.25),
        "F. Uptrend: halve GLD+TLT, move to SPY+QQQ": cfg.but(tilt="spy_trend", tilt_factor=0.5, tilt_to=("SPY", "QQQ")),
        "G. HMM calm: halve GLD+TLT, move to SPY": cfg.but(tilt="hmm_calm", tilt_factor=0.5),
        "H. Drop TLT + uptrend halves GLD into SPY": no_tlt.but(tilt="spy_trend", tilt_factor=0.5),
        "I. TLT cap 10% + uptrend halves GLD+TLT into SPY": cfg.but(caps={"XOM": 0.05, "TLT": 0.10}, tilt="spy_trend", tilt_factor=0.5),
    }
    runs, rows = {}, {}
    for n, c in variants.items():
        runs[n] = engine.run(vt.build_targets(c, market, hmm), market, c.execution, c.band_pct / len(c.assets), c.cost_bps)
        rows[n] = row_for(runs[n].returns, market, runs[n])
    idx = runs["V7 (current)"].returns.index
    spx = market.ret["SPY"].reindex(idx)
    rows["SPX"] = row_for(spx, market)
    t = pd.DataFrame(rows).T
    show = ["Sharpe FULL", "MaxDD FULL", "Calmar FULL", "CAGR FULL", "Sharpe 2007-2015", "CAGR 2007-2015", "Sharpe 2016-now", "CAGR 2016-now",
            "Sharpe 2007-2019", "Calmar 2007-2019", "Sharpe 2020-now", "MaxDD 2020-now", "Calmar 2020-now", "CAGR 2020-now",
            "alpha/yr", "beta", "avg SPY", "avg GLD", "avg TLT", "avg exposure", "turnover/yr"]
    print("=== Hedge variants on V7 (fixed settings; Sharpe rf = 0) ===")
    print(t[show].to_string(float_format=lambda v: f"{v:.3f}"))

    print("\nBootstrap vs V7 (Sharpe difference, share of 5000 paths ahead):")
    b = runs["V7 (current)"].returns
    for n in list(variants)[1:]:
        a = runs[n].returns
        print(f"  {n:52s} " + " | ".join(f"{p}: {analytics.compare(a, b, a * 0, per)['diff']:+.3f} ({analytics.compare(a, b, a * 0, per)['ahead']:.0%})"
                                          for p, per in [PERIODS[3], PERIODS[4], PERIODS[0]]))

    print("\n=== Honest test: each January pick the variant with the best past Sharpe (or Calmar), from past data only ===")
    names = list(variants)
    for crit in ("Sharpe", "Calmar"):
        parts, picks = [], {}
        for y in sorted(set(idx.year)):
            if y < 2010:
                k = "V7 (current)"
            else:
                past = ("2007-02-01", f"{y - 1}-12-31")
                score = {n: analytics.stats(analytics.window(runs[n].returns, past), analytics.window(runs[n].returns, past) * 0)[
                    "Sharpe rf=0" if crit == "Sharpe" else "Calmar"] for n in names}
                k = max(score, key=score.get)
                picks[y] = k.split(".")[0] if "." in k else "V7"
            parts.append(runs[k].returns[idx.year == y])
        r = pd.concat(parts)
        row = row_for(r, market)
        print(f"  by past {crit}: Sharpe {row['Sharpe FULL']:.3f}, MaxDD {row['MaxDD FULL']:.1%}, Calmar {row['Calmar FULL']:.3f}, CAGR {row['CAGR FULL']:.1%} | "
              f"after 2020: Sharpe {row['Sharpe 2020-now']:.3f}, MaxDD {row['MaxDD 2020-now']:.1%}, Calmar {row['Calmar 2020-now']:.3f}")
        print("    picks: " + ", ".join(f"{y}:{k}" for y, k in picks.items()))
        rows[f"Variant chosen yearly by past {crit}"] = row
        runs[f"Variant chosen yearly by past {crit}"] = r

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.1})
    show_lines = [("V7 (current)", "#1a7f37"), ("A. Drop TLT, GLD only hedge", "#bf8700"), ("D. Uptrend (SPY > 200d): halve GLD+TLT, move to SPY", "#2f6fdb"),
                  ("H. Drop TLT + uptrend halves GLD into SPY", "#e4572e")]
    for n, col in show_lines:
        r = runs[n].returns
        c = 100000 * (1 + r).cumprod()
        a1.plot(c.index, c, color=col, lw=1.3, label=f"{n}: Sharpe {rows[n]['Sharpe FULL']:.2f}, max DD {rows[n]['MaxDD FULL']:.0%}, Calmar {rows[n]['Calmar FULL']:.2f}, CAGR {rows[n]['CAGR FULL']:.1%}")
        a2.plot(c.index, c / c.cummax() - 1, color=col, lw=0.8)
    c = 100000 * (1 + spx).cumprod()
    a1.plot(c.index, c, color=MUTED, lw=1.1, label="SPX")
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.legend(frameon=False, fontsize=8.5, loc="upper left")
    a1.set_title("V7 with less TLT / GLD and more SPY in uptrends (fixed settings; Sharpe rf = 0)", loc="left", color=INK, fontsize=12)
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
    out = os.path.join(ROOT, "results", "hedge_tilt.png")
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor="white")
    pd.DataFrame(rows).T.to_csv(os.path.join(ROOT, "results", "hedge_tilt.csv"))
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
