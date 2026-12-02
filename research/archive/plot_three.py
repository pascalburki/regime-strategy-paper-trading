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
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"


def main():
    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    idx = market.index[market.index >= pd.Timestamp(cfg.start)]
    h = hmm.reindex(idx).ffill()
    base = portfolio.weights.equal(market.ret, list(cfg.assets)).reindex(idx)
    elig = {"TLT": signals.bond_rule.compute(market.ret)}

    def sim(e):
        W = portfolio.targets(base, e, elig, cfg.caps, cfg.cap_base)
        return engine.run(W, market, "next_open", cfg.band_pct / len(cfg.assets), cfg.cost_bps).returns

    series = {
        "Probability rule (0.5x when stress > 50%, back below 4%)":
            (sim(portfolio.exposure.vol_regime(h["p_stress"], 9.0, 0.50, 1, 0.04)), "#2f6fdb", 1.7),
        "Rule G (vol lines 20% / 30%, 1.5x leg)":
            (sim(portfolio.exposure.vol_regime(h["fvol"], 0.20, 0.30, 10, 0.20)), "#e4572e", 1.3),
        "SPX buy & hold": (market.ret["SPY"].reindex(idx[1:]), MUTED, 1.3),
    }
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.1})
    rows = {}
    for name, (r, col, lw) in series.items():
        c = (1 + r).cumprod()
        st = analytics.stats(r, r * 0)
        lab = f"{name}: Sharpe {st['Sharpe rf=0']:.2f}, CAGR {st['CAGR']:.1%}, max DD {st['MaxDD']:.0%}, \\$1 → \\${c.iloc[-1]:.2f}"
        a1.plot(c.index, c.values, color=col, lw=lw, label=lab)
        dd = c / c.cummax() - 1
        a2.plot(dd.index, dd.values, color=col, lw=lw * 0.8)
        rows[name] = {"Sharpe rf=0": st["Sharpe rf=0"], "CAGR": st["CAGR"], "Vol": r.std() * np.sqrt(252),
                      "MaxDD": st["MaxDD"], "$1 becomes": c.iloc[-1]}
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
    a1.set_title("Growth of $1, Feb 2007 - Nov 2026 (log scale), next-open execution, costs included", loc="left", color=INK, fontsize=12)
    a1.legend(frameon=False, fontsize=9.5, loc="upper left")
    a2.set_title("Drawdown from previous peak", loc="left", color=INK, fontsize=11)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    for ax in (a1, a2):
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    a2.xaxis.set_major_locator(mdates.YearLocator(2))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    out = os.path.join(ROOT, "results", "equity_spx_ruleg_prob.png")
    fig.savefig(out, dpi=125, bbox_inches="tight", facecolor="white")
    print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"Chart: {out}")


if __name__ == "__main__":
    main()
