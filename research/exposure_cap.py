import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics, engine
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")
GAP = {"SPY": -0.20, "QQQ": -0.25, "XOM": -0.20, "GLD": 0.0, "TLT": 0.03}


def main():
    pd.options.display.width = 250
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=False)
    spx = market.ret["SPY"]
    rows = {}
    for cap in (1.0, 1.25, 1.5, 1.75, 2.0):
        c = cfg.but(max_exposure=cap)
        res = engine.run(vt.build_targets(c, market, hmm), market, c.execution, c.band_pct / len(c.assets), c.cost_bps)
        r = res.returns
        h = res.holdings.reindex(r.index)
        e = h.drop(columns="CASH").sum(axis=1)
        crash = sum(h[a] * g for a, g in GAP.items())
        row = {}
        for p, per in [("FULL", ("2007-02-01", None)), ("2020-now", ("2020-01-01", None))]:
            x = analytics.window(r, per)
            s = analytics.stats(x, x * 0)
            row |= {f"CAGR {p}": s["CAGR"], f"Sharpe {p}": s["Sharpe rf=0"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"]}
        row |= {"avg exposure": e.mean(), "days at cap": (e >= cap - 0.02).mean(), "max SPY+QQQ": (h["SPY"] + h["QQQ"]).max(),
                "worst day": r.min(), "worst 5 days": (1 + r).rolling(5).apply(np.prod, raw=True).min() - 1,
                "1987-style crash, worst case": crash.min(), "1987-style crash, typical (median)": crash.median()}
        rows[f"cap {cap:.2f}x"] = row
    rows["SPX"] = {"CAGR FULL": analytics.stats(spx.loc["2007-02-01":], spx.loc["2007-02-01":] * 0)["CAGR"], "worst day": spx.loc["2007-02-01":].min(),
                   "1987-style crash, worst case": -0.20, "1987-style crash, typical (median)": -0.20}
    print("=== V7 at 9% target with different hard caps on total exposure (borrowing ≈ Alpaca 6.25%) ===")
    print("Crash scenario: one overnight gap with SPY -20%, QQQ -25%, XOM -20%, GLD 0%, TLT +3%, before the strategy can react")
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
