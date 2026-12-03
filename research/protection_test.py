import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics, engine
from qlab.portfolio.exposure import vol_regime
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")
PERIODS = [("2007-now", ("2007-02-01", None)), ("2007-2019", ("2007-02-01", "2019-12-31")), ("2020-now", ("2020-01-01", None)),
           ("last 6 months", ("2026-06-02", None))]


def stats(r):
    row = {}
    for p, per in PERIODS:
        x = analytics.window(r, per)
        s = analytics.stats(x, x * 0)
        if p == "last 6 months":
            row |= {"last 6M return": (1 + x).prod() - 1, "last 6M max DD": s["MaxDD"]}
        else:
            row |= {f"Sharpe {p}": s["Sharpe rf=0"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"]}
    row["CAGR"] = analytics.stats(r, r * 0)["CAGR"]
    roll = (1 + r).rolling(126).apply(np.prod, raw=True) - 1
    row["worst 6M"] = roll.min()
    row["6M windows below -5%"] = (roll < -0.05).mean()
    return row


def main():
    pd.options.display.width = 260
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=False)
    W = vt.build_targets(cfg, market, hmm)
    d = vt.direction(cfg, market, hmm)
    idx = W.index
    R = market.ret[list(cfg.assets)].reindex(idx).fillna(0.0)
    mix = (d.shift(1).fillna(0.0) * R).sum(axis=1)
    mix_eq = (1 + mix).cumprod()
    band = cfg.band_pct / len(cfg.assets)
    run = lambda w: engine.run(w, market, cfg.execution, band, cfg.cost_bps).returns

    rows, rets = {}, {}
    rets["V7 (as is)"] = run(W)
    for look in (63, 126):
        dd = mix_eq / mix_eq.rolling(look, min_periods=20).max() - 1
        for x in (0.04, 0.06, 0.08):
            on = vol_regime(-dd, 9.0, x, 1, x / 2) == 0.5
            rets[f"Mix drawdown brake: halve when the mix is {x:.0%} below its {look}d high"] = run(W.mul(np.where(on, 0.5, 1.0), axis=0))
    for look in (63, 126):
        mom = mix_eq / mix_eq.shift(look) - 1
        rets[f"Mix trend: halve when the mix lost money over {look}d"] = run(W.mul(np.where(mom < 0, 0.5, 1.0), axis=0))
    rets["Lower target: 7% instead of 9%"] = run(vt.build_targets(cfg.but(target_vol=0.07), market, hmm))
    rets["Lower cap: 1.5x instead of 2x"] = run(vt.build_targets(cfg.but(max_exposure=1.5), market, hmm))
    for n, r in rets.items():
        rows[n] = stats(r)
    spx = market.ret["SPY"].reindex(idx)
    rows["SPX"] = stats(spx)
    t = pd.DataFrame(rows).T
    show = ["Sharpe 2007-now", "MaxDD 2007-now", "Calmar 2007-now", "CAGR", "Sharpe 2007-2019", "Sharpe 2020-now", "MaxDD 2020-now",
            "worst 6M", "6M windows below -5%", "last 6M return", "last 6M max DD"]
    print("=== Ways to lose less when everything V7 owns falls together (Sharpe rf = 0) ===")
    print(t[show].to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nBootstrap vs V7 as is (Sharpe difference, share of 5000 paths ahead):")
    b = rets["V7 (as is)"]
    for n, r in rets.items():
        if n == "V7 (as is)":
            continue
        print(f"  {n[:75]:75s} " + " | ".join(f"{p}: {analytics.compare(r, b, b * 0, per)['diff']:+.3f} ({analytics.compare(r, b, b * 0, per)['ahead']:.0%})"
                                              for p, per in PERIODS[:3]))
    t.to_csv(os.path.join(ROOT, "results", "protection_test.csv"))


if __name__ == "__main__":
    main()
