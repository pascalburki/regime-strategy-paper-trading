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
LEVERAGE = [1.0, 1.25, 1.5, 1.75, 2.0]


def period_stats(r, per):
    x = analytics.window(r, per)
    st = analytics.stats(x, x * 0)
    return {"CAGR": st["CAGR"], "Vol": x.std() * np.sqrt(252), "Sharpe": st["Sharpe rf=0"], "MaxDD": st["MaxDD"],
            "$100k": 100000 * (1 + x).prod()}


def main():
    pd.options.display.width = 250
    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=False)
    idx = market.index[market.index >= pd.Timestamp(cfg.start)]
    h = hmm.reindex(idx).ffill()
    assets = list(cfg.assets)
    elig = {"TLT": signals.bond_rule.compute(market.ret)}
    rule = portfolio.exposure.vol_regime(h["p_stress"], 9.0, 0.5, 1, 0.04)
    spx = market.ret["SPY"].reindex(idx[1:])
    W_ = portfolio.weights
    no_tlt = W_.inverse_vol(market.ret, [a for a in assets if a != "TLT"]).assign(TLT=0.0)[assets]
    weightings = {
        "equal": W_.equal(market.ret, assets),
        "inverse vol 63d": W_.inverse_vol(market.ret, assets, lookback=63),
        "inverse vol 126d": W_.inverse_vol(market.ret, assets, lookback=126),
        "inverse vol, no TLT": no_tlt,
        "less TLT (15%)": W_.fixed(market.ret, assets, {"SPY": 0.2667, "QQQ": 0.2667, "GLD": 0.2667, "TLT": 0.15, "XOM": 0.05}),
        "more stocks (30/30/20/15/5)": W_.fixed(market.ret, assets, {"SPY": 0.30, "QQQ": 0.30, "GLD": 0.20, "TLT": 0.15, "XOM": 0.05}),
    }
    rows, runs = {}, {}
    for wname, base in weightings.items():
        base = base.reindex(idx)
        for lev in LEVERAGE:
            W = portfolio.targets(base, rule * lev, elig, cfg.caps, cfg.cap_base)
            res = engine.run(W, market, "next_open", cfg.band_pct / len(assets), cfg.cost_bps)
            runs[(wname, lev)] = res
            a, b = period_stats(res.returns, AFTER), period_stats(res.returns, BEFORE)
            f = period_stats(res.returns, ("2007-02-01", None))
            rows[(wname, lev)] = {"AFTER $100k": a["$100k"], "AFTER CAGR": a["CAGR"], "AFTER Sharpe": a["Sharpe"],
                                  "AFTER Vol": a["Vol"], "AFTER MaxDD": a["MaxDD"],
                                  "BEFORE CAGR": b["CAGR"], "BEFORE Sharpe": b["Sharpe"], "BEFORE MaxDD": b["MaxDD"],
                                  "FULL Sharpe": f["Sharpe"], "FULL MaxDD": f["MaxDD"], "FULL $100k": f["$100k"],
                                  "big trades": int((res.trades.abs() >= 0.05).sum().sum()),
                                  "borrow/yr after": -analytics.window(res.contrib["CASH"].clip(upper=0), AFTER).sum() / (len(analytics.window(res.returns, AFTER)) / 252)}
    t = pd.DataFrame(rows).T
    t.index = [f"{w} x{l}" for w, l in t.index]
    sa, sb, sf = period_stats(spx, AFTER), period_stats(spx, BEFORE), period_stats(spx, ("2007-02-01", None))
    spx_row = pd.DataFrame({"AFTER $100k": sa["$100k"], "AFTER CAGR": sa["CAGR"], "AFTER Sharpe": sa["Sharpe"], "AFTER Vol": sa["Vol"],
                            "AFTER MaxDD": sa["MaxDD"], "BEFORE CAGR": sb["CAGR"], "BEFORE Sharpe": sb["Sharpe"], "BEFORE MaxDD": sb["MaxDD"],
                            "FULL Sharpe": sf["Sharpe"], "FULL MaxDD": sf["MaxDD"], "FULL $100k": sf["$100k"]}, index=["SPX buy & hold"])
    fmt = lambda v: f"{v:,.3f}" if abs(v) < 1000 else f"{v:,.0f}"
    print("=== All candidates (probability rule: cut to half when stress prob > 50%, back below 4%; next open; XOM <= 5%) ===")
    print(pd.concat([t, spx_row]).to_string(float_format=fmt))

    ok = t[(t["AFTER $100k"] >= sa["$100k"]) & (t["AFTER Vol"] < sa["Vol"]) & (t["AFTER MaxDD"] > sa["MaxDD"])]
    print(f"\n=== Pass: after 2020 more money than SPX (${sa['$100k']:,.0f}), lower vol ({sa['Vol']:.1%}), smaller drawdown ({sa['MaxDD']:.0%}) ===")
    print(ok.sort_values("AFTER Sharpe", ascending=False).to_string(float_format=fmt))

    print("\nBootstrap vs SPX (Sharpe rf=0 difference; share of 5000 paths ahead), for the passing candidates:")
    for name in ok.sort_values("AFTER Sharpe", ascending=False).index:
        w, l = name.rsplit(" x", 1)
        r = runs[(w, float(l))].returns
        parts = []
        for p, per in [("after 2020", AFTER), ("before 2020", BEFORE)]:
            c = analytics.compare(r, spx.reindex(r.index), r * 0, per)
            parts.append(f"{p}: {c['diff']:+.2f} ({c['ahead']:.0%})")
        print(f"  {name:36s} " + " | ".join(parts))
    t.to_csv(os.path.join(ROOT, "results", "beat_spx_after_2020.csv"))


if __name__ == "__main__":
    main()
