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
from qlab import analytics, engine, portfolio, signals
from qlab.strategies import hmm_vol_bands as strat

warnings.filterwarnings("ignore")

START = "2007-02-01"
FIRST_OOS = 2009
PERIODS = [("2009-2019", ("2009-01-01", "2019-12-31")), ("2020-now", ("2020-01-01", None)), ("OOS 2009-now", ("2009-01-01", None))]
CUT = 0.5
RULE_GRID = {
    "Rule G": {"buy": [0.20, 0.22, 0.25], "cut": [0.30, 0.35], "exit": [0.20, 0.22]},
    "Prob rule": {"on": [0.30, 0.50, 0.70], "off": [0.02, 0.04, 0.10, 0.25]},
}
FIXED = {"Rule G": (0.20, 0.30, 0.20), "Prob rule": (0.50, 0.04)}
LOOKBACKS = [63, 126, 252]
COLORS = {"Rule G, equal": "#e4572e", "Prob rule, equal": "#2f6fdb", "Rule G, inverse vol": "#c99a06", "Prob rule, inverse vol": "#1a7f37"}
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"


def exposure(rule, p, h):
    if rule == "Rule G":
        e = portfolio.exposure.vol_regime(h["fvol"], p[0], p[1], 10, p[2])
        return e.where(e != 0.5, CUT)
    return portfolio.exposure.vol_regime(h["p_stress"], 9.0, p[0], 1, p[1], cut=CUT)


def pstats(r, per):
    x = analytics.window(r, per)
    st = analytics.stats(x, x * 0)
    return {"Sharpe": st["Sharpe rf=0"], "MaxDD": st["MaxDD"], "Calmar": st["Calmar"], "CAGR": st["CAGR"]}


def main():
    pd.options.display.width = 250
    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    idx = market.index[market.index >= pd.Timestamp(START)]
    h = hmm.reindex(idx).ffill()
    assets = list(cfg.assets)
    elig = {"TLT": signals.bond_rule.compute(market.ret)}
    spx = market.ret["SPY"].reindex(idx[1:])
    bw = cfg.band_pct / len(assets)
    bases = {"equal": {None: portfolio.weights.equal(market.ret, assets).reindex(idx)},
             "inverse vol": {lb: portfolio.weights.inverse_vol(market.ret, assets, lookback=lb).reindex(idx) for lb in LOOKBACKS}}

    iv = bases["inverse vol"][63]
    print("Inverse-vol weights (63d) before XOM cap / TLT rule: average " +
          ", ".join(f"{a} {iv[a].mean():.0%}" for a in assets) + "; latest " + ", ".join(f"{a} {iv[a].iloc[-1]:.0%}" for a in assets))
    print("Average weight by year (inverse vol 63d):")
    print(iv.groupby(iv.index.year).mean().loc[[2008, 2013, 2019, 2022, 2025]].to_string(float_format=lambda v: f"{v:.0%}"))

    def sim(base, e):
        W = portfolio.targets(base, e, elig, cfg.caps, cfg.cap_base)
        return engine.run(W, market, "next_open", bw, cfg.cost_bps)

    runs, picks = {}, {}
    for rule, grid in RULE_GRID.items():
        params = list(itertools.product(*grid.values()))
        exps = {p: exposure(rule, p, h) for p in params}
        for wname, wbases in bases.items():
            label = f"{rule}, {wname}"
            cells = {(lb, p): sim(b, exps[p]) for lb, b in wbases.items() for p in params}
            fixed_lb = None if wname == "equal" else 63
            runs[f"{label} (fixed)"] = cells[(fixed_lb, FIXED[rule])]
            keys = list(cells)
            lbs = sorted({k[0] for k in keys}, key=lambda x: -1 if x is None else x)

            def neighbours(k):
                out = []
                if len(lbs) > 1:
                    i = lbs.index(k[0])
                    out += [(lbs[j], k[1]) for j in (i - 1, i + 1) if 0 <= j < len(lbs)]
                for pos, vals in enumerate(grid.values()):
                    i = vals.index(k[1][pos])
                    for j in (i - 1, i + 1):
                        if 0 <= j < len(vals):
                            q = list(k[1])
                            q[pos] = vals[j]
                            out.append((k[0], tuple(q)))
                return out

            e_wf = pd.Series(np.nan, index=idx)
            W_wf = None
            chosen = {}
            for y in sorted(set(idx.year)):
                if y < FIRST_OOS:
                    continue
                past = (START, f"{y - 1}-12-31")
                sh = {k: analytics.sharpe(analytics.window(cells[k].returns, past)) for k in keys}
                isl = {k: np.mean([sh[k]] + [sh[n] for n in neighbours(k)]) for k in keys}
                best = max(isl, key=isl.get)
                chosen[y] = best
            W_parts = []
            for y in sorted(set(idx.year)):
                k = chosen[max(y, FIRST_OOS)]
                m = idx.year == y
                Wk = portfolio.targets(wbases[k[0]], exps[k[1]], elig, cfg.caps, cfg.cap_base)
                W_parts.append(Wk[m])
            W_wf = pd.concat(W_parts)
            runs[f"{label} (walk-forward)"] = engine.run(W_wf, market, "next_open", bw, cfg.cost_bps)
            names = list(grid)
            picks[label] = pd.Series({y: (f"lb {k[0]}d, " if k[0] else "") + ", ".join(f"{n} {v:.0%}" for n, v in zip(names, k[1]))
                                      for y, k in chosen.items()})

    rows = {}
    for n, res in runs.items():
        row = {}
        for p, per in PERIODS:
            s = pstats(res.returns, per)
            row |= {f"Sharpe {p}": s["Sharpe"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"]}
        row["CAGR OOS"] = pstats(res.returns, PERIODS[-1][1])["CAGR"]
        row["big trades"] = int((res.trades.abs() >= 0.05).sum().sum())
        rows[n] = row
    srow = {}
    for p, per in PERIODS:
        s = pstats(spx, per)
        srow |= {f"Sharpe {p}": s["Sharpe"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"]}
    srow["CAGR OOS"] = pstats(spx, PERIODS[-1][1])["CAGR"]
    rows["SPX buy & hold"] = srow
    t = pd.DataFrame(rows).T
    print(f"\n=== Stress = {CUT}x, TLT kept, next-open. Walk-forward picks settings each January from {START[:4]}..last year (Sharpe, island) ===")
    print(t.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n=== Walk-forward picks ===")
    print(pd.DataFrame(picks).to_string())

    print("\n=== Bootstrap of the Sharpe difference, walk-forward versions (share of 5000 paths ahead) ===")
    ref = runs["Prob rule, equal (walk-forward)"].returns
    for n in [k for k in runs if k.endswith("(walk-forward)")]:
        r = runs[n].returns
        parts = []
        for p, per in PERIODS[:2]:
            a = analytics.compare(r, spx.reindex(r.index), r * 0, per)
            parts.append(f"{p}: vs SPX {a['diff']:+.2f} ({a['ahead']:.0%})")
            if n != "Prob rule, equal (walk-forward)":
                b = analytics.compare(r, ref, r * 0, per)
                parts.append(f"vs prob/equal {b['diff']:+.2f} ({b['ahead']:.0%})")
        print(f"  {n:38s} " + " | ".join(parts))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 9.5), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.1})
    oos = PERIODS[-1][1]
    for label, col in COLORS.items():
        r = analytics.window(runs[f"{label} (walk-forward)"].returns, oos)
        c = 100000 * (1 + r).cumprod()
        s = pstats(r, (None, None))
        a1.plot(c.index, c, color=col, lw=1.5 if "inverse" in label else 1.1,
                label=f"{label} [walk-forward]: Sharpe {s['Sharpe']:.2f}, max DD {s['MaxDD']:.0%}, Calmar {s['Calmar']:.2f}")
        a2.plot(c.index, c / c.cummax() - 1, color=col, lw=0.9)
    r = analytics.window(spx, oos)
    c = 100000 * (1 + r).cumprod()
    s = pstats(r, (None, None))
    a1.plot(c.index, c, color=MUTED, lw=1.2, label=f"SPX buy & hold: Sharpe {s['Sharpe']:.2f}, max DD {s['MaxDD']:.0%}, Calmar {s['Calmar']:.2f}")
    a2.plot(c.index, c / c.cummax() - 1, color=MUTED, lw=0.9)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.set_title("Out-of-sample walk-forward, Jan 2009 - Nov 2026, $100k start; stress = 0.5x; Sharpe rf = 0", loc="left", color=INK, fontsize=12)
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
    out = os.path.join(ROOT, "results", "wf_four_candidates.png")
    fig.savefig(out, dpi=125, bbox_inches="tight", facecolor="white")
    t.to_csv(os.path.join(ROOT, "results", "wf_four_candidates.csv"))
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
