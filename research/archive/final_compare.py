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
PERIODS = [("FULL 2007-now", (START, None)), ("2007-2020", (START, "2020-12-31")), ("2021-now", ("2021-01-01", None)),
           (f"OOS {FIRST_OOS}-now", (f"{FIRST_OOS}-01-01", None))]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"

FAMILIES = {
    "Rule G (vol lines + 1.5x leg)": {
        "grid": {"buy": [0.20, 0.22, 0.25], "cut": [0.30, 0.35], "exit": [0.20, 0.22]},
        "fixed": {"buy": 0.20, "cut": 0.30, "exit": 0.20}},
    "Vol cut (cut >30%, leave <22%)": {
        "grid": {"cut": [0.25, 0.30, 0.35], "exit": [0.20, 0.22, 0.25]},
        "fixed": {"cut": 0.30, "exit": 0.22}},
    "Probability rule (stress >50% / <4%)": {
        "grid": {"on": [0.30, 0.50, 0.70], "off": [0.02, 0.04, 0.10, 0.25]},
        "fixed": {"on": 0.50, "off": 0.04}},
}


def exposure(family, p, fvol, ps):
    if family.startswith("Rule G"):
        return portfolio.exposure.vol_regime(fvol, p["buy"], p["cut"], 10, p["exit"])
    if family.startswith("Vol cut"):
        return portfolio.exposure.vol_regime(fvol, 9.0, p["cut"], 1, p["exit"])
    return portfolio.exposure.vol_regime(ps, 9.0, p["on"], 1, p["off"])


def main():
    pd.options.display.width = 230
    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    idx = market.index[market.index >= pd.Timestamp(START)]
    h = hmm.reindex(idx).ffill()
    fvol, ps = h["fvol"], h["p_stress"]
    base = portfolio.weights.equal(market.ret, list(cfg.assets)).reindex(idx)
    elig = {"TLT": signals.bond_rule.compute(market.ret)}
    bw = cfg.band_pct / len(cfg.assets)
    spx = market.ret["SPY"].reindex(idx[1:])

    def sim(e):
        W = portfolio.targets(base, e, elig, cfg.caps, cfg.cap_base)
        return engine.run(W, market, "next_open", bw, cfg.cost_bps)

    runs, exps = {}, {}
    wf_picks = {}
    for fam, spec in FAMILIES.items():
        keys = list(spec["grid"])
        combos = [dict(zip(keys, v)) for v in itertools.product(*spec["grid"].values())]
        cell_e = {tuple(c.values()): exposure(fam, c, fvol, ps) for c in combos}
        cell_r = {k: sim(e).returns for k, e in cell_e.items()}
        fixed_key = tuple(spec["fixed"].values())
        exps[f"{fam}"] = cell_e[fixed_key]
        runs[f"{fam}"] = sim(cell_e[fixed_key])

        def neighbours(k):
            out = []
            for pos, name in enumerate(keys):
                g = spec["grid"][name]
                i = g.index(k[pos])
                for j in (i - 1, i + 1):
                    if 0 <= j < len(g):
                        nk = list(k)
                        nk[pos] = g[j]
                        out.append(tuple(nk))
            return out

        e = pd.Series(np.nan, index=idx)
        picks = {}
        for y in sorted(set(idx.year)):
            if y < FIRST_OOS:
                continue
            past = (START, f"{y - 1}-12-31")
            sh = {k: analytics.sharpe(analytics.window(r, past)) for k, r in cell_r.items()}
            isl = {k: np.mean([sh[k]] + [sh[n] for n in neighbours(k)]) for k in sh}
            best = max(isl, key=isl.get)
            picks[y] = best
            m = idx.year == y
            e[m] = cell_e[best][m]
        first = picks[FIRST_OOS]
        e[idx.year < FIRST_OOS] = cell_e[first][idx.year < FIRST_OOS]
        runs[f"{fam} [walk-forward]"] = sim(e)
        wf_picks[fam] = pd.Series({y: ", ".join(f"{n} {v:.0%}" for n, v in zip(keys, k)) for y, k in picks.items()})

    runs["Same five assets, no timing"] = sim(pd.Series(1.0, index=idx))

    def rowstats(r):
        out = {}
        for p, per in PERIODS:
            out[f"Sharpe {p}"] = analytics.sharpe(analytics.window(r, per))
        st = analytics.stats(r, r * 0)
        out |= {"CAGR": st["CAGR"], "Vol": r.std() * np.sqrt(252), "MaxDD": st["MaxDD"], "Calmar": st["Calmar"]}
        for y in ("2008", "2020", "2022"):
            out[y] = (1 + analytics.window(r, (y, y))).prod() - 1
        return out

    table = {n: rowstats(res.returns) | {"big trades": int((res.trades.abs() >= 0.05).sum().sum()),
                                         "turnover/yr": res.turnover.mean() * 252} for n, res in runs.items()}
    table["SPX buy & hold (benchmark)"] = rowstats(spx)
    t = pd.DataFrame(table).T
    print("=== Sharpe with rf = 0, next-open execution, XOM <= 5%, daily TLT bond rule ===")
    print(t.to_string(float_format=lambda x: f"{x:.3f}"))

    print(f"\n=== Walk-forward picks (chosen each January on {START[:4]}..last year, traded that year) ===")
    print(pd.DataFrame(wf_picks).to_string())

    print("\n=== Block bootstrap of the Sharpe (rf=0) difference: share of 5000 paths where the row is ahead ===")
    others = {"SPX": spx, "Rule G": runs["Rule G (vol lines + 1.5x leg)"].returns,
              "no timing": runs["Same five assets, no timing"].returns}
    rows = {}
    for n, res in runs.items():
        if n == "Same five assets, no timing":
            continue
        r = res.returns
        row = {}
        for on, o in others.items():
            if on == "Rule G" and n.startswith("Rule G (vol lines + 1.5x leg)") and "walk" not in n:
                continue
            for p, per in PERIODS[1:]:
                b = analytics.compare(r, o.reindex(r.index), r * 0, per)
                row[f"vs {on}, {p}"] = f"{b['diff']:+.2f} ({b['ahead']:.0%})"
        rows[n] = row
    print(pd.DataFrame(rows).T.fillna("").to_string())

    plot(runs, spx)


def plot(runs, spx):
    show = {"Probability rule (stress >50% / <4%)": ("#2f6fdb", 1.6, "-"),
            "Probability rule (stress >50% / <4%) [walk-forward]": ("#2f6fdb", 1.1, "--"),
            "Rule G (vol lines + 1.5x leg)": ("#e4572e", 1.2, "-"),
            "Vol cut (cut >30%, leave <22%)": ("#1f9e89", 1.1, "-"),
            "Same five assets, no timing": ("#c99a06", 1.1, "-")}
    curves = {n: (1 + runs[n].returns).cumprod() for n in show}
    curves["SPX buy & hold"] = (1 + spx).cumprod()
    style = show | {"SPX buy & hold": (MUTED, 1.2, "-")}
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(14, 12), sharex=True,
                                     gridspec_kw={"height_ratios": [2, 1, 1], "hspace": 0.14})
    for n, c in curves.items():
        col, lw, ls = style[n]
        sh = analytics.sharpe(runs[n].returns if n in runs else spx)
        a1.plot(c.index, c.values, color=col, lw=lw, ls=ls, label=f"{n}  (Sharpe {sh:.2f}, end {c.iloc[-1]:.1f}x)")
        dd = c / c.cummax() - 1
        a2.plot(dd.index, dd.values, color=col, lw=lw * 0.8, ls=ls)
        r = runs[n].returns if n in runs else spx
        roll = r.rolling(756).mean() / r.rolling(756).std() * np.sqrt(252)
        a3.plot(roll.index, roll.values, color=col, lw=lw * 0.8, ls=ls)
    a1.set_yscale("log")
    a1.set_title("Growth of $1 since Feb 2007 (log scale); Sharpe with rf = 0", loc="left", color=INK, fontsize=12)
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    a2.set_title("Drawdown from previous peak", loc="left", color=INK, fontsize=11)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a3.set_title("Rolling 3-year Sharpe (rf = 0)", loc="left", color=INK, fontsize=11)
    a3.axhline(0, color=MUTED, lw=0.8)
    for ax in (a1, a2, a3):
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    a3.xaxis.set_major_locator(mdates.YearLocator(2))
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    out = os.path.join(ROOT, "results", "final_equity.png")
    fig.savefig(out, dpi=125, bbox_inches="tight", facecolor="white")
    curves_df = pd.DataFrame(curves).resample("M").last()
    curves_df.to_csv(os.path.join(ROOT, "results", "final_equity_monthly.csv"))
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
