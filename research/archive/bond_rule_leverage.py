import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics, engine
from qlab.data import load_market
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")

PERIODS = [("FULL", ("2007-02-01", None)), ("2007-2019", ("2007-02-01", "2019-12-31")), ("2020-now", ("2020-01-01", None))]


def row_for(r, res=None):
    row = {}
    for p, per in PERIODS:
        x = analytics.window(r, per)
        s = analytics.stats(x, x * 0)
        row |= {f"Sharpe {p}": s["Sharpe rf=0"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"], f"CAGR {p}": s["CAGR"]}
    row["Vol"] = analytics.window(r, PERIODS[0][1]).std() * np.sqrt(252)
    if res is not None:
        row["avg TLT"] = res.holdings["TLT"].mean() if "TLT" in res.holdings else 0.0
        row["avg exposure"] = res.holdings.drop(columns="CASH").sum(axis=1).mean()
    return row


def main():
    pd.options.display.width = 280
    fmt = lambda v: f"{v:.3f}"
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=False)

    def run(c, mk=market):
        return engine.run(vt.build_targets(c, mk, hmm), mk, c.execution, c.band_pct / len(c.assets), c.cost_bps)

    print("=== 1. Stricter bond rule: hold TLT only while its 63d correlation with SPY is below 'enter', drop it once above 'exit' ===")
    rows, runs = {}, {}
    grid = [(0.0, 0.0), (-0.1, -0.1), (-0.1, 0.0), (-0.2, -0.2), (-0.2, 0.0), (-0.3, -0.3), (-0.3, 0.0), (-0.4, 0.0)]
    for e, x in grid:
        n = f"enter {e:+.1f}, exit {x:+.1f}" + ("  (current V7)" if (e, x) == (0.0, 0.0) else "")
        runs[n] = run(cfg.but(bond_enter=e, bond_exit=x))
        d = vt.direction(cfg.but(bond_enter=e, bond_exit=x), market)
        rows[n] = row_for(runs[n].returns, runs[n]) | {"TLT held % of days": (d["TLT"] > 0).mean(),
                                                       "TLT switches/yr": d["TLT"].gt(0).astype(int).diff().abs().sum() / (len(d) / 252)}
    runs["No TLT"] = run(cfg.but(assets=("SPY", "QQQ", "GLD", "XOM"), bond=""))
    rows["No TLT"] = row_for(runs["No TLT"].returns, runs["No TLT"])
    print(pd.DataFrame(rows).T.to_string(float_format=fmt))
    base = list(runs.values())[0].returns
    print("\nBootstrap vs current V7 (Sharpe difference, share of 5000 paths ahead):")
    for n, res in list(runs.items())[1:]:
        print(f"  {n:28s} " + " | ".join(f"{p}: {analytics.compare(res.returns, base, base * 0, per)['diff']:+.3f} ({analytics.compare(res.returns, base, base * 0, per)['ahead']:.0%})" for p, per in PERIODS[1:] + PERIODS[:1]))
    print("\nStability: symmetric threshold (enter = exit) on a finer grid:")
    for e in (0.0, -0.05, -0.1, -0.15, -0.2, -0.25, -0.3, -0.35, -0.4, -0.5):
        res = run(cfg.but(bond_enter=e))
        r = row_for(res.returns, res)
        d = vt.direction(cfg.but(bond_enter=e), market)
        print(f"  {e:+.2f}: Sharpe {r['Sharpe FULL']:.3f} (before 2020 {r['Sharpe 2007-2019']:.3f}, after {r['Sharpe 2020-now']:.3f}), MaxDD {r['MaxDD FULL']:.1%}, "
              f"Calmar {r['Calmar FULL']:.3f} (after 2020 {r['Calmar 2020-now']:.3f}), CAGR {r['CAGR FULL']:.1%}, TLT held {(d['TLT'] > 0).mean():.0%} of days, switches/yr {d['TLT'].gt(0).astype(int).diff().abs().sum() / (len(d) / 252):.1f}")
    wf_grid = {"bond_enter": [0.0, -0.1, -0.2, -0.3, -0.4]}
    wf, picks = vt.run_walkforward(cfg, market, hmm, grid=wf_grid)
    r = row_for(wf.returns, wf)
    print(f"\nWalk-forward on the enter threshold (chosen each January from past data): Sharpe {r['Sharpe FULL']:.3f}, MaxDD {r['MaxDD FULL']:.1%}, "
          f"Calmar {r['Calmar FULL']:.3f} | after 2020: Sharpe {r['Sharpe 2020-now']:.3f}, Calmar {r['Calmar 2020-now']:.3f}")
    print("  picks: " + ", ".join(f"{y}:{v:+.1f}" for y, v in picks["bond_enter"].items()))

    wf2, picks2 = vt.run_walkforward(cfg, market, hmm, grid=vt.WALKFORWARD_GRID | {"bond_enter": [0.0, -0.2, -0.3]})
    r = row_for(wf2.returns, wf2)
    print(f"Walk-forward on the full V7 grid + bond threshold (0 / -0.2 / -0.3): Sharpe {r['Sharpe FULL']:.3f}, MaxDD {r['MaxDD FULL']:.1%}, Calmar {r['Calmar FULL']:.3f}, "
          f"CAGR {r['CAGR FULL']:.1%} | after 2020: Sharpe {r['Sharpe 2020-now']:.3f}, MaxDD {r['MaxDD 2020-now']:.1%}, Calmar {r['Calmar 2020-now']:.3f}")
    print("  bond picks: " + ", ".join(f"{y}:{v:+.1f}" for y, v in picks2["bond_enter"].items()))
    wf0 = vt.run_walkforward(cfg, market, hmm)[0]
    print("  vs V7 walk-forward (bootstrap): " + " | ".join(f"{p}: {analytics.compare(wf2.returns, wf0.returns, base * 0, per)['diff']:+.3f} ({analytics.compare(wf2.returns, wf0.returns, base * 0, per)['ahead']:.0%})" for p, per in PERIODS[1:] + PERIODS[:1]))

    print("\n=== 2. Leverage V7 up to SPX: which vol target matches SPX's return? (cap 2x = what a normal margin account allows) ===")
    spx = market.ret["SPY"].reindex(base.index)
    rows = {"SPX": row_for(spx)}
    for spread, mk in [("T-bill +1.5%", market), ("T-bill +3.0%", load_market(cfg.assets, cfg.cash, start=cfg.data_start, borrow_spread=0.03, refresh=False))]:
        for t in (0.06, 0.10, 0.12, 0.14, 0.16):
            res = run(cfg.but(target_vol=t, max_exposure=2.0), mk)
            rows[f"V7 target {t:.0%}, cap 2x, borrow {spread}"] = row_for(res.returns, res)
    print(pd.DataFrame(rows).T.to_string(float_format=fmt))


if __name__ == "__main__":
    main()
