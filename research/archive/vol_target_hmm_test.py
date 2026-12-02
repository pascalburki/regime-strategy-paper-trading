import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics, engine, portfolio, signals
from qlab.portfolio.constraints import cap_weights
from qlab.portfolio.scaling import realized_vol
from qlab.strategies import hmm_vol_bands as ruleg
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")

PERIODS = [("2007-2019", ("2007-02-01", "2019-12-31")), ("2020-now", ("2020-01-01", None)), ("FULL", ("2007-02-01", None))]


def ps(r, per):
    x = analytics.window(r, per)
    st = analytics.stats(x, x * 0)
    return st["Sharpe rf=0"], st["MaxDD"], st["Calmar"], st["CAGR"]


def main():
    pd.options.display.width = 250
    gcfg = ruleg.Config()
    market, hmm = ruleg.load(gcfg, refresh=False)
    cfg = vt.Config()
    d = vt.direction(cfg, market)
    idx = d.index
    h = hmm.reindex(idx).ffill()
    port_vol = realized_vol(d, market.ret, cfg.vol_lookback)
    spy_vol = signals.realized_vol.compute(market.close["SPY"], cfg.vol_lookback).reindex(idx)
    ratio = (h["fvol"] / spy_vol).clip(lower=1.0)
    hmm_vol = port_vol * ratio
    brake = portfolio.exposure.vol_regime(h["p_stress"], 9.0, 0.5, 1, 0.04) == 0.5
    print(f"HMM 'risk rising' multiplier (HMM forecast / SPY 63d realized, floored at 1): above 1 on {(ratio > 1.001).mean():.0%} of days, "
          f"median when above 1: {ratio[ratio > 1.001].median():.2f}; brake on {brake.mean():.0%} of days")

    spx = market.ret["SPY"]
    rows, runs = {}, {}
    for target in (0.06, 0.08):
        variants = {
            "pure vol target (no HMM)": (port_vol, pd.Series(False, index=idx)),
            "A. HMM as vol input": (np.maximum(port_vol, hmm_vol), pd.Series(False, index=idx)),
            "B. HMM brake (half target in stress)": (port_vol, brake),
            "C. both": (np.maximum(port_vol, hmm_vol), brake),
        }
        for vname, (vol, br) in variants.items():
            tgt = pd.Series(target, index=idx).where(~br, target / 2)
            scale = (tgt / vol).clip(0, cfg.max_exposure).fillna(1.0)
            W = cap_weights(d.mul(scale, axis=0), cfg.caps, "nav")
            res = engine.run(W, market, "next_open", cfg.band_pct / len(cfg.assets), cfg.cost_bps)
            name = f"{target:.0%} target | {vname}"
            runs[name] = res
            row = {}
            for p, per in PERIODS:
                s, dd, cal, cagr = ps(res.returns, per)
                row |= {f"Sharpe {p}": s, f"MaxDD {p}": dd, f"Calmar {p}": cal}
            row |= {"CAGR": ps(res.returns, PERIODS[-1][1])[3], "avg exposure": scale.mean(),
                    "big trades": int((res.trades.abs() >= 0.05).sum().sum()), "turnover/yr": res.turnover.mean() * 252}
            for y in ("2008", "2020", "2022"):
                row[y] = (1 + analytics.window(res.returns, (y, y))).prod() - 1
            rows[name] = row
    g = ruleg.run(gcfg, market, hmm)
    for n, r in [("Rule G + inverse vol (fixed)", g.returns), ("SPX buy & hold", spx.reindex(g.returns.index))]:
        row = {}
        for p, per in PERIODS:
            s, dd, cal, cagr = ps(r, per)
            row |= {f"Sharpe {p}": s, f"MaxDD {p}": dd, f"Calmar {p}": cal}
        row["CAGR"] = ps(r, PERIODS[-1][1])[3]
        for y in ("2008", "2020", "2022"):
            row[y] = (1 + analytics.window(r, (y, y))).prod() - 1
        rows[n] = row
    print("\n=== Vol target with and without the HMM (Sharpe rf = 0, next open, costs + borrowing) ===")
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\nBootstrap: Sharpe (rf=0) difference vs the pure vol target with the same target (share of 5000 paths ahead):")
    for target in (0.06, 0.08):
        ref = runs[f"{target:.0%} target | pure vol target (no HMM)"].returns
        for v in ["A. HMM as vol input", "B. HMM brake (half target in stress)", "C. both"]:
            r = runs[f"{target:.0%} target | {v}"].returns
            parts = [f"{p}: {analytics.compare(r, ref, r * 0, per)['diff']:+.3f} ({analytics.compare(r, ref, r * 0, per)['ahead']:.0%})"
                     for p, per in PERIODS[:2]]
            print(f"  {target:.0%} | {v:38s} " + " | ".join(parts))


if __name__ == "__main__":
    main()
