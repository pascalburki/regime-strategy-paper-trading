import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics, engine, portfolio, signals
from qlab.signals import hmm_spy
from qlab.strategies import hmm_vol_bands as strat

warnings.filterwarnings("ignore")

LIVE_HMM = {"data_start": "2010-01-01", "walkforward_start": "2015-01-01"}
FULL = ("2007-02-01", None)
SELECT = ("2007-02-01", "2020-12-31")
CHECK = ("2021-01-01", None)


def stats(r):
    st = analytics.stats(r, r * 0)
    return {"CAGR": st["CAGR"], "Vol": r.std() * np.sqrt(252), "Sharpe rf=0": st["Sharpe rf=0"], "MaxDD": st["MaxDD"],
            "$100k ->": 100000 * (1 + r).prod()}


def main():
    pd.options.display.width = 230
    cfg = strat.Config()
    market, hmm93 = strat.load(cfg, refresh=False)
    hmm10 = hmm_spy.compute(LIVE_HMM, refresh=False)
    assets = list(cfg.assets)
    elig = {"TLT": signals.bond_rule.compute(market.ret)}
    bw = cfg.band_pct / len(assets)

    def run(e, idx, caps, execution, eligible=elig):
        base = portfolio.weights.equal(market.ret, assets).reindex(idx)
        W = portfolio.targets(base, e.reindex(idx).ffill(), eligible, caps, cfg.cap_base)
        return engine.run(W, market, execution, bw, cfg.cost_bps)

    print("=== Part 1: what changed since the earlier curve (Jan 2015 - Nov 2026) ===")
    idx = market.index[market.index >= "2015-01-02"]
    lab10 = hmm10["label"].reindex(idx).ffill().astype(int)
    lab93 = hmm93["label"].reindex(idx).ffill().astype(int)
    ps93 = hmm93["p_stress"].reindex(idx).ffill()
    mapping = {0: 1.5, 1: 1.0, 2: 0.5}
    steps = {
        "0. Earlier curve: HMM from 2010, calm 1.5x/mod 1.0x/stress 0.5x, XOM 20%, trade at signal close":
            (lab10.map(mapping), {}, "close"),
        "1. + XOM capped at 5%": (lab10.map(mapping), cfg.caps, "close"),
        "2. + trade at next open": (lab10.map(mapping), cfg.caps, "next_open"),
        "3. + HMM trained from 1993": (lab93.map(mapping), cfg.caps, "next_open"),
        "4. Probability rule instead (1.0x / 0.5x, no 1.5x)": (portfolio.exposure.vol_regime(ps93, 9.0, 0.5, 1, 0.04), cfg.caps, "next_open"),
    }
    rows = {}
    for name, (e, caps, ex) in steps.items():
        res = run(e, idx, caps, ex)
        rows[name] = stats(res.returns) | {"avg exposure": res.exposure.mean(), "days at 1.5x": f"{(e == 1.5).mean():.0%}"}
    spx = market.ret["SPY"].reindex(idx[1:])
    rows["Equal-weight 5 assets, XOM 20% (the earlier benchmark)"] = stats(run(pd.Series(1.0, index=idx), idx, {}, "close",
                                                                              {"TLT": pd.Series(True, index=market.index)}).returns)
    rows["SPX buy & hold"] = stats(spx)
    print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x:,.3f}"))

    print("\n=== Part 2: hold more, keep volatility below SPX (Feb 2007 - Nov 2026, next open, XOM 5%) ===")
    idx = market.index[market.index >= FULL[0]]
    h = hmm93.reindex(idx).ffill()
    ps, pc, lab = h["p_stress"], h["p_calm"], h["label"].astype(int)
    prob_cut = portfolio.exposure.vol_regime(ps, 9.0, 0.5, 1, 0.04)
    cutting = prob_cut == 0.5

    def calm_boost(level, on=0.90, off=0.50):
        boost = portfolio.exposure.vol_regime(pc, 9.0, on, 1, off, normal=0.0, cut=1.0).astype(bool)
        return pd.Series(np.where(cutting, 0.5, np.where(boost, level, 1.0)), index=idx)

    designs = {"Probability rule (current candidate)": prob_cut}
    for lev in (1.25, 1.5):
        designs[f"A. Always {lev}x, cut to {lev / 2:.3g}x in stress"] = prob_cut * lev
    for lev in (1.25, 1.5):
        designs[f"B. Calm {lev}x (calm prob >90%, until <50%), else 1.0x, stress 0.5x"] = calm_boost(lev)
    for target in (0.10, 0.12):
        port_vol = pd.Series(np.nan, index=idx)
        rv = signals.realized_vol.compute(market.close[assets]).reindex(idx)
        base_w = portfolio.weights.equal(market.ret, assets).reindex(idx)
        cov_ret = market.ret[assets].reindex(idx)
        pv = (cov_ret @ base_w.iloc[0].to_numpy()).rolling(63).std() * np.sqrt(252)
        lev = (target / pv).clip(0.5, 1.5)
        lev = (lev / 0.25).round() * 0.25
        lev = lev.where(~cutting, np.minimum(lev, 0.5))
        designs[f"C. Portfolio vol target {target:.0%} (0.5-1.5x, 0.25 steps), stress 0.5x"] = lev.ffill().fillna(1.0)
    rows, runs = {}, {}
    for name, e in designs.items():
        res = run(e, idx, cfg.caps, "next_open")
        runs[name] = res
        r = res.returns
        rows[name] = stats(r) | {"Sharpe 07-20": analytics.sharpe(analytics.window(r, SELECT)),
                                 "Sharpe 21-now": analytics.sharpe(analytics.window(r, CHECK)),
                                 "avg exposure": res.exposure.mean(),
                                 "level changes/yr": (e != e.shift(1)).iloc[1:].sum() / (len(idx) / 252),
                                 "big trades": int((res.trades.abs() >= 0.05).sum().sum()),
                                 "borrow cost/yr": -res.contrib["CASH"].clip(upper=0).sum() / (len(idx) / 252),
                                 "2008": (1 + analytics.window(r, ("2008", "2008"))).prod() - 1,
                                 "2022": (1 + analytics.window(r, ("2022", "2022"))).prod() - 1}
    spx = market.ret["SPY"].reindex(idx[1:])
    rows["SPX buy & hold"] = stats(spx) | {"Sharpe 07-20": analytics.sharpe(analytics.window(spx, SELECT)),
                                           "Sharpe 21-now": analytics.sharpe(analytics.window(spx, CHECK)), "avg exposure": 1.0,
                                           "2008": (1 + analytics.window(spx, ("2008", "2008"))).prod() - 1,
                                           "2022": (1 + analytics.window(spx, ("2022", "2022"))).prod() - 1}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x:,.3f}"))

    print("\nBootstrap, Sharpe (rf=0) vs SPX and vs the probability rule (share of paths ahead):")
    ref = runs["Probability rule (current candidate)"].returns
    for name in list(designs)[1:]:
        r = runs[name].returns
        parts = []
        for p, per in [("07-20", SELECT), ("21-now", CHECK)]:
            a = analytics.compare(r, spx.reindex(r.index), r * 0, per)
            b = analytics.compare(r, ref, r * 0, per)
            parts.append(f"{p}: vs SPX {a['diff']:+.2f} ({a['ahead']:.0%}), vs prob rule {b['diff']:+.2f} ({b['ahead']:.0%})")
        print(f"  {name[:66]:66s} " + " | ".join(parts))
    curves = pd.DataFrame({n: (1 + runs[n].returns).cumprod() for n in designs} | {"SPX buy & hold": (1 + spx).cumprod()})
    curves.resample("M").last().to_csv(os.path.join(ROOT, "results", "leverage_designs_monthly.csv"))


if __name__ == "__main__":
    main()
