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
from qlab import analytics, engine, portfolio, signals
from qlab.strategies import hmm_vol_bands as strat

warnings.filterwarnings("ignore")

PERIODS = [("2007-2019 (before 2020)", ("2007-02-01", "2019-12-31")), ("2020-now (after)", ("2020-01-01", None)),
           ("FULL 2007-now", ("2007-02-01", None))]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"


def main():
    pd.options.display.width = 240
    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    idx = market.index[market.index >= pd.Timestamp(cfg.start)]
    h = hmm.reindex(idx).ffill()
    ps, pc, lab, fvol = h["p_stress"], h["p_calm"], h["label"].astype(int), h["fvol"]
    assets = list(cfg.assets)
    base = portfolio.weights.equal(market.ret, assets).reindex(idx)
    elig = {"TLT": signals.bond_rule.compute(market.ret)}

    def run(e):
        W = portfolio.targets(base, e, elig, cfg.caps, cfg.cap_base)
        return engine.run(W, market, "next_open", cfg.band_pct / len(assets), cfg.cost_bps)

    stress = portfolio.exposure.vol_regime(ps, 9.0, 0.5, 1, 0.04) == 0.5
    calm = portfolio.exposure.vol_regime(pc, 9.0, 0.90, 1, 0.50, normal=0.0, cut=1.0).astype(bool)
    designs = {
        "HMM map before (calm 1.5 / moderate 1.0 / stress 0.5)": (lab.map({0: 1.5, 1: 1.0, 2: 0.5}), "#8250df", "-"),
        "Rule G (vol lines, 1.5x leg)": (portfolio.exposure.vol_regime(fvol, 0.20, 0.30, 10, 0.20), "#e4572e", "-"),
        "Probability rule 1.0x / 0.5x": (pd.Series(np.where(stress, 0.5, 1.0), index=idx), "#2f6fdb", "-"),
        "Prob rule levered 1.25x / 0.625x": (pd.Series(np.where(stress, 0.625, 1.25), index=idx), "#1f9e89", "-"),
        "Prob rule levered 1.5x / 0.75x": (pd.Series(np.where(stress, 0.75, 1.5), index=idx), "#1a7f37", "-"),
        "Three levels: calm 1.5x / normal 1.25x / stress 0.625x":
            (pd.Series(np.where(stress, 0.625, np.where(calm, 1.5, 1.25)), index=idx), "#c99a06", "-"),
    }
    runs = {n: run(e) for n, (e, _, _) in designs.items()}
    rets = {n: r.returns for n, r in runs.items()}
    spx = market.ret["SPY"].reindex(idx[1:])
    rets["SPX buy & hold"] = spx

    for pname, per in PERIODS:
        rows = {}
        for n, r in rets.items():
            x = analytics.window(r, per)
            st = analytics.stats(x, x * 0)
            row = {"Sharpe rf=0": st["Sharpe rf=0"], "CAGR": st["CAGR"], "Vol": x.std() * np.sqrt(252),
                   "MaxDD": st["MaxDD"], "$100k ->": 100000 * (1 + x).prod()}
            if n in runs:
                row["avg exposure"] = analytics.window(runs[n].exposure, per).mean()
                row["big trades"] = int((analytics.window(runs[n].trades, per).abs() >= 0.05).sum().sum())
            rows[n] = row
        print(f"\n=== {pname} (next-open execution, XOM <= 5%, daily TLT rule, costs + borrowing at T-bill + 1.5%) ===")
        print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 1000 else f"{v:,.0f}"))

    print("\n=== Bootstrap (5000 paths): Sharpe (rf=0) difference and share of paths ahead ===")
    rows = {}
    ref = rets["Probability rule 1.0x / 0.5x"]
    for n in designs:
        r = rets[n]
        row = {}
        for pname, per in PERIODS[:2]:
            a = analytics.compare(r, spx.reindex(r.index), r * 0, per)
            row[f"vs SPX, {pname}"] = f"{a['diff']:+.2f} ({a['ahead']:.0%})"
            if n != "Probability rule 1.0x / 0.5x":
                b = analytics.compare(r, ref, r * 0, per)
                row[f"vs prob rule, {pname}"] = f"{b['diff']:+.2f} ({b['ahead']:.0%})"
        rows[n] = row
    print(pd.DataFrame(rows).T.fillna("").to_string())

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.1})
    for n, r in rets.items():
        col, ls = (designs[n][1], designs[n][2]) if n in designs else (MUTED, "-")
        c = 100000 * (1 + r).cumprod()
        st = analytics.stats(r, r * 0)
        a1.plot(c.index, c.values, color=col, lw=1.6 if n.startswith("Prob rule levered 1.25") else 1.1, ls=ls,
                label=f"{n}: Sharpe {st['Sharpe rf=0']:.2f}, max DD {st['MaxDD']:.0%}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
        a2.plot(c.index, (c / c.cummax() - 1).values, color=col, lw=0.9, ls=ls)
    for ax in (a1, a2):
        ax.axvline(pd.Timestamp("2020-01-01"), color=INK, lw=0.8, ls=":")
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.set_title("$100k invested Feb 2007 (log scale); dotted line = 1 Jan 2020; Sharpe with rf = 0", loc="left", color=INK, fontsize=12)
    a1.legend(frameon=False, fontsize=8.8, loc="upper left")
    a2.set_title("Drawdown from previous peak", loc="left", color=INK, fontsize=11)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.xaxis.set_major_locator(mdates.YearLocator(2))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    out = os.path.join(ROOT, "results", "leverage_compare.png")
    fig.savefig(out, dpi=125, bbox_inches="tight", facecolor="white")
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
