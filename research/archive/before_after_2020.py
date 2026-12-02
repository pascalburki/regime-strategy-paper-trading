import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics, engine, portfolio, signals
from qlab.strategies import hmm_vol_bands as strat

warnings.filterwarnings("ignore")

BEFORE = ("2007-02-01", "2019-12-31")
AFTER = ("2020-01-01", None)
FULL = ("2007-02-01", None)


def yearly(x, per):
    x = analytics.window(x, per)
    return (1 + x).prod() ** (252 / len(x)) - 1


def main():
    pd.options.display.width = 240
    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=False)
    idx = market.index[market.index >= pd.Timestamp(cfg.start)]
    h = hmm.reindex(idx).ffill()
    assets = list(cfg.assets)
    elig = {"TLT": signals.bond_rule.compute(market.ret)}
    spx = market.ret["SPY"].reindex(idx[1:])
    g = portfolio.exposure.vol_regime(h["fvol"], 0.20, 0.30, 10, 0.20)
    p = portfolio.exposure.vol_regime(h["p_stress"], 9.0, 0.5, 1, 0.04)

    print("=== 1. Why the picture flips around 2020 ===")
    rows = {}
    for a in assets + ["BIL"]:
        r = market.ret[a].reindex(idx[1:])
        rows[a] = {"per year before": yearly(r, BEFORE), "per year after": yearly(r, AFTER),
                   "Sharpe rf=0 before": analytics.sharpe(analytics.window(r, BEFORE)),
                   "Sharpe rf=0 after": analytics.sharpe(analytics.window(r, AFTER))}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:+.3f}"))
    corr = market.ret["SPY"].rolling(252).corr(market.ret["TLT"]).reindex(idx)
    print(f"SPY-TLT 1-year correlation, average: before {analytics.window(corr, BEFORE).mean():+.2f}, after {analytics.window(corr, AFTER).mean():+.2f}")
    b = market.borrow.reindex(idx) * 252
    print(f"Borrowing rate (T-bill + 1.5%), average: before {analytics.window(b, BEFORE).mean():.1%}, after {analytics.window(b, AFTER).mean():.1%}")
    cut = p == 0.5
    for name, per in [("before", BEFORE), ("after", AFTER)]:
        c = analytics.window(cut, per)
        s = analytics.window(spx.reindex(idx).fillna(0), per)
        print(f"Probability rule in the 0.5x cut {name}: {c.mean():.1%} of days; SPX return on those days combined {(1 + s[c]).prod() - 1:+.1%}, "
              f"on all other days {(1 + s[~c]).prod() - 1:+.1%}")
    spx_dd = (1 + spx).cumprod()
    print(f"SPX worst drawdown before {analytics.stats(analytics.window(spx, BEFORE), spx * 0)['MaxDD']:.0%} (2008-09), "
          f"after {analytics.stats(analytics.window(spx, AFTER), spx * 0)['MaxDD']:.0%} (2020, recovered within 5 months)")

    print("\n=== 2. Rule G and the probability rule, with leverage and different asset weights ===")
    weightings = {
        "equal (now: ~24% each, XOM 5%)": ("equal", None),
        "less TLT (TLT 15%, others 26.7%)": ("fixed", {"SPY": 0.2667, "QQQ": 0.2667, "GLD": 0.2667, "TLT": 0.15, "XOM": 0.05}),
        "more stocks (SPY 30, QQQ 30, GLD 20, TLT 15, XOM 5)": ("fixed", {"SPY": 0.30, "QQQ": 0.30, "GLD": 0.20, "TLT": 0.15, "XOM": 0.05}),
        "inverse volatility (63d)": ("inverse_vol", None),
        "risk parity (252d)": ("risk_parity", None),
    }
    rules = {"Rule G": g, "Prob rule": p}
    rows = {}
    for (wname, (method, w)) in weightings.items():
        base = portfolio.weights.METHODS[method](market.ret, assets, weights=w).reindex(idx)
        for rname, e in rules.items():
            for lev in (1.0, 1.25, 1.5):
                W = portfolio.targets(base, e * lev, elig, cfg.caps, cfg.cap_base)
                res = engine.run(W, market, "next_open", cfg.band_pct / len(assets), cfg.cost_bps)
                r = res.returns
                full = analytics.stats(r, r * 0)
                rows[(wname, rname, f"{lev}x")] = {
                    "Sharpe before": analytics.sharpe(analytics.window(r, BEFORE)),
                    "Sharpe after": analytics.sharpe(analytics.window(r, AFTER)),
                    "Sharpe FULL": full["Sharpe rf=0"], "CAGR": full["CAGR"], "Vol": r.std() * np.sqrt(252),
                    "MaxDD": full["MaxDD"], "$100k FULL": 100000 * (1 + r).prod(),
                    "$100k after 2020": 100000 * (1 + analytics.window(r, AFTER)).prod(),
                    "big trades": int((res.trades.abs() >= 0.05).sum().sum())}
    t = pd.DataFrame(rows).T
    t.index = [f"{w} | {r} {l}" for w, r, l in t.index]
    fmt = lambda v: f"{v:,.3f}" if abs(v) < 1000 else f"{v:,.0f}"
    print(t.to_string(float_format=fmt))
    st = analytics.stats(spx, spx * 0)
    print(f"SPX: Sharpe before {analytics.sharpe(analytics.window(spx, BEFORE)):.3f}, after {analytics.sharpe(analytics.window(spx, AFTER)):.3f}, "
          f"FULL {st['Sharpe rf=0']:.3f}, CAGR {st['CAGR']:.3f}, MaxDD {st['MaxDD']:.3f}, $100k {100000 * (1 + spx).prod():,.0f}, "
          f"after 2020 {100000 * (1 + analytics.window(spx, AFTER)).prod():,.0f}")
    t.to_csv(os.path.join(ROOT, "results", "rule_weight_leverage_grid.csv"))

    print("\n=== 3. What the probability rule changes vs rule G ===")
    diff = g != p
    print(f"Days the two rules hold a different exposure: {diff.sum()} of {len(idx)} ({diff.mean():.1%})")
    kinds = pd.Series(np.select([(g == 1.5) & (p == 1.0), (g == 0.5) & (p == 1.0), (g == 1.0) & (p == 0.5)],
                                ["rule G at 1.5x, prob rule 1.0x", "rule G cut, prob rule not", "prob rule cut, rule G not"], "other"), index=idx)
    print(kinds[diff].value_counts().to_string())
    print("By year (days different):")
    print(diff.groupby(idx.year).sum().loc[lambda s: s > 0].to_dict())
    edge_g = h["fvol"][(g == 0.5) & (p == 1.0)]
    edge_p = h["p_stress"][(g == 0.5) & (p == 1.0)]
    if len(edge_g):
        print(f"When rule G cuts but the prob rule does not: forecast vol {edge_g.median():.1%} (median), stress prob {edge_p.median():.0%}, "
              f"moderate-state vol that month {h['vol_moderate'][edge_g.index].median():.1%}")
    e2 = (g == 1.0) & (p == 0.5)
    if e2.any():
        print(f"When the prob rule cuts but rule G does not: forecast vol {h['fvol'][e2].median():.1%}, stress prob {h['p_stress'][e2].median():.0%}, "
              f"stress-state vol that month {h['vol_stress'][e2].median():.1%}")


if __name__ == "__main__":
    main()
