import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics
from qlab.strategies import hmm_vol_bands as strat

warnings.filterwarnings("ignore")

SELECT = ("2007-02-01", "2020-12-31")
CHECK = ("2021-01-01", None)
BIG = 0.05

TLT_RULES = {
    "current (63d corr < 0, daily)": {},
    "wait 5 days": {"bond_persist": 5},
    "wait 10 days": {"bond_persist": 10},
    "wait 20 days": {"bond_persist": 20},
    "dead zone: on < -0.1, off > +0.1": {"bond_enter": -0.1, "bond_exit": 0.1},
    "dead zone: on < -0.2, off > +0.2": {"bond_enter": -0.2, "bond_exit": 0.2},
    "slower: 126d corr < 0": {"bond_window": 126},
    "monthly check (63d corr < 0)": {"bond_monthly": True},
    "always hold TLT": {"bond_enter": 2.0, "bond_exit": 2.0},
    "never hold TLT": {"bond_enter": -2.0, "bond_exit": -2.0},
}
CUTS = [0, 10, 20]


def metrics(cfg, market, hmm, years):
    res = strat.run(cfg, market, hmm)
    r = res.returns
    W = strat.build_targets(cfg, market, hmm)
    tlt_on = W["TLT"] > 0
    gross = W.sum(axis=1)
    level = pd.Series(np.select([gross < 0.75 * tlt_on.map({True: 1, False: 0.8}), gross > 1.2], [0.5, 1.5], 1.0), index=W.index)
    contrib = res.contrib.sum() / years
    st = analytics.stats(r, r * 0)
    return res, {
        "Sharpe 07-20": analytics.sharpe(analytics.window(r, SELECT)),
        "Sharpe 21-now": analytics.sharpe(analytics.window(r, CHECK)),
        "Sharpe FULL": st["Sharpe rf=0"], "CAGR": st["CAGR"], "MaxDD": st["MaxDD"],
        "TLT switches": int((tlt_on != tlt_on.shift(1)).iloc[1:].sum()),
        "cut switches": int((level != level.shift(1)).iloc[1:].sum()),
        "big trades": int((res.trades.abs() >= BIG).sum().sum()),
        "turnover/yr": res.turnover.mean() * 252,
        "TLT held": res.holdings["TLT"].mean(),
        "TLT contrib/yr": contrib["TLT"],
        "2022": (1 + analytics.window(r, ("2022", "2022"))).prod() - 1,
        "2008": (1 + analytics.window(r, ("2008", "2008"))).prod() - 1,
    }


def main():
    pd.options.display.width = 250
    base = strat.Config()
    market, hmm = strat.load(base, refresh=False)
    years = len(market.index[market.index >= base.start]) / 252
    spx = market.ret["SPY"]
    fmt = lambda x: f"{x:.3f}"

    print("=== Test 1: TLT rule (rule G cut unchanged) ===")
    rows, runs = {}, {}
    for name, kw in TLT_RULES.items():
        runs[name], rows[name] = metrics(base.but(**kw), market, hmm, years)
    print(pd.DataFrame(rows).T.to_string(float_format=fmt))

    print("\n=== Test 2: minimum days in the 0.5x cut (TLT rule unchanged) ===")
    rows2, runs2 = {}, {}
    for mc in CUTS:
        runs2[mc], rows2[f"min cut {mc}d"] = metrics(base.but(min_cut_days=mc), market, hmm, years)
    print(pd.DataFrame(rows2).T.to_string(float_format=fmt))

    print("\n=== Test 3: both together (TLT rule x min cut) ===")
    rows3, runs3 = {}, {}
    for name, kw in TLT_RULES.items():
        for mc in CUTS:
            runs3[(name, mc)], rows3[(name, mc)] = metrics(base.but(min_cut_days=mc, **kw), market, hmm, years)
    t3 = pd.DataFrame(rows3).T
    t3.index = [f"{n} | min cut {mc}d" for n, mc in t3.index]
    print(t3.sort_values("Sharpe 07-20", ascending=False).to_string(float_format=fmt))

    keys = list(rows3)
    names, cuts = list(TLT_RULES), CUTS

    def nb(k):
        i, j = names.index(k[0]), cuts.index(k[1])
        out = [(k[0], cuts[jj]) for jj in (j - 1, j + 1) if 0 <= jj < len(cuts)]
        return out

    score = {k: np.mean([rows3[k]["Sharpe 07-20"]] + [rows3[n]["Sharpe 07-20"] for n in nb(k)]) for k in keys}
    best = max(score, key=score.get)
    print(f"\nBest on 2007-2020 (averaged with neighbouring min-cut values): {best[0]} | min cut {best[1]}d "
          f"(Sharpe {rows3[best]['Sharpe 07-20']:.3f}, island {score[best]:.3f})")

    print("\nBlock bootstrap, Sharpe (rf=0) difference:")
    cur = runs3[(names[0], 0)].returns
    for k in [best] + [(n, 0) for n in names[1:4]] + [(names[0], 10), (names[0], 20)]:
        r = runs3[k].returns
        parts = []
        for p, per in [("07-20", SELECT), ("21-now", CHECK)]:
            a = analytics.compare(r, cur, r * 0, per)
            b = analytics.compare(r, spx.reindex(r.index), r * 0, per)
            parts.append(f"{p}: vs rule G {a['diff']:+.3f} ({a['ahead']:.0%}), vs SPX {b['diff']:+.3f} ({b['ahead']:.0%})")
        print(f"  {k[0]} | min cut {k[1]}d:  " + " | ".join(parts))
    print(f"\nSPX buy & hold Sharpe (rf=0): 07-20 {analytics.sharpe(analytics.window(spx, SELECT)):.3f}, "
          f"21-now {analytics.sharpe(analytics.window(spx, CHECK)):.3f}, FULL {analytics.sharpe(analytics.window(spx, ('2007-02-01', None))):.3f}")


if __name__ == "__main__":
    main()
