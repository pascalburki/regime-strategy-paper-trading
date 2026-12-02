import itertools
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


def m(r, per):
    x = analytics.window(r, per)
    st = analytics.stats(x, x * 0)
    return st["Sharpe rf=0"], st["MaxDD"], st["Calmar"], st["CAGR"], x.std() * np.sqrt(252)


def main():
    pd.options.display.width = 250
    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=False)
    idx = market.index[market.index >= pd.Timestamp(cfg.start)]
    h = hmm.reindex(idx).ffill()
    assets = list(cfg.assets)
    elig = {"TLT": signals.bond_rule.compute(market.ret)}
    spx = market.ret["SPY"].reindex(idx[1:])
    W_ = portfolio.weights
    weightings = {
        "equal": W_.equal(market.ret, assets),
        "inverse vol 63d": W_.inverse_vol(market.ret, assets, lookback=63),
        "inverse vol 126d": W_.inverse_vol(market.ret, assets, lookback=126),
        "risk parity 252d": W_.risk_parity(market.ret, assets),
        "inverse vol, no TLT": W_.inverse_vol(market.ret, [a for a in assets if a != "TLT"]).assign(TLT=0.0)[assets],
    }
    stress_p = portfolio.exposure.vol_regime(h["p_stress"], 9.0, 0.5, 1, 0.04) == 0.5
    rule_g = portfolio.exposure.vol_regime(h["fvol"], 0.20, 0.30, 10, 0.20)
    rows, runs = {}, {}
    for (wname, base), rname, cut in itertools.product(weightings.items(), ["prob rule", "rule G"], [0.5, 0.25, 0.0]):
        if rname == "prob rule":
            e = pd.Series(np.where(stress_p, cut, 1.0), index=idx)
        else:
            e = rule_g.where(rule_g != 0.5, cut)
        W = portfolio.targets(base.reindex(idx), e, elig, cfg.caps, cfg.cap_base)
        res = engine.run(W, market, "next_open", cfg.band_pct / len(assets), cfg.cost_bps)
        key = f"{wname} | {rname} | stress {cut}x"
        runs[key] = res
        row = {}
        for p, per in [("FULL", FULL), ("before", BEFORE), ("after", AFTER)]:
            s, dd, cal, cagr, vol = m(res.returns, per)
            row |= {f"Sharpe {p}": s, f"MaxDD {p}": dd, f"Calmar {p}": cal}
            if p == "FULL":
                row |= {"CAGR": cagr, "Vol": vol}
        row["big trades"] = int((res.trades.abs() >= 0.05).sum().sum())
        rows[key] = row
    t = pd.DataFrame(rows).T
    srow = {}
    for p, per in [("FULL", FULL), ("before", BEFORE), ("after", AFTER)]:
        s, dd, cal, cagr, vol = m(spx, per)
        srow |= {f"Sharpe {p}": s, f"MaxDD {p}": dd, f"Calmar {p}": cal}
        if p == "FULL":
            srow |= {"CAGR": cagr, "Vol": vol}
    score_cols = [f"{k} {p}" for k in ("Sharpe", "MaxDD", "Calmar") for p in ("before", "after")]
    ranks = t[score_cols].rank(ascending=False)
    t["avg rank (Sharpe, DD, Calmar; before & after 2020)"] = ranks.mean(axis=1)
    t = t.sort_values("avg rank (Sharpe, DD, Calmar; before & after 2020)")
    fmt = lambda v: f"{v:.3f}"
    cols = ["Sharpe FULL", "MaxDD FULL", "Calmar FULL", "Sharpe before", "MaxDD before", "Calmar before",
            "Sharpe after", "MaxDD after", "Calmar after", "CAGR", "Vol", "big trades", "avg rank (Sharpe, DD, Calmar; before & after 2020)"]
    print("=== 30 candidates ranked on Sharpe (rf=0), max drawdown and Calmar, before and after 2020 equally ===")
    print(t[cols].to_string(float_format=fmt))
    print("SPX: " + ", ".join(f"{k} {v:.3f}" for k, v in srow.items()))

    top = list(t.index[:5])
    print("\nBootstrap of the Sharpe difference (share of 5000 paths ahead):")
    ref = runs["equal | prob rule | stress 0.5x"].returns
    for k in top:
        r = runs[k].returns
        parts = []
        for p, per in [("before", BEFORE), ("after", AFTER)]:
            a = analytics.compare(r, spx.reindex(r.index), r * 0, per)
            b = analytics.compare(r, ref, r * 0, per)
            parts.append(f"{p} 2020: vs SPX {a['diff']:+.2f} ({a['ahead']:.0%}), vs equal prob 0.5x {b['diff']:+.2f} ({b['ahead']:.0%})")
        print(f"  {k:45s} " + " | ".join(parts))
    t.to_csv(os.path.join(ROOT, "results", "risk_objective_search.csv"))


if __name__ == "__main__":
    main()
