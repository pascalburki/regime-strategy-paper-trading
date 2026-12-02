import itertools
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qlab import analytics, engine, portfolio, signals
from qlab.signals import hmm_spy
from qlab.strategies import hmm_vol_bands as strat

warnings.filterwarnings("ignore")

VOL_WINDOWS = [20, 40, 60]
SMOOTH = [1, 5, 10]
CUT_EXITS = [0.30, 0.25, 0.20]
MIN_CUT = [0, 20]
SELECT = ("2007-02-01", "2020-12-31")
CHECK = ("2021-01-01", None)
FULL = ("2007-02-01", None)
BIG_DD = -0.15


def fit(window):
    return window, hmm_spy.compute({"vol_window": window}, refresh=False, verbose=False)


def main():
    pd.options.display.width = 240
    cfg = strat.Config()
    market, _ = strat.load(cfg, refresh=False)
    with Pool(len(VOL_WINDOWS)) as pool:
        hmms = dict(pool.map(fit, VOL_WINDOWS))
    idx = market.index[market.index >= pd.Timestamp(cfg.start)]
    rf = market.cash
    base = portfolio.weights.equal(market.ret, list(cfg.assets)).reindex(idx)
    eligible = {"TLT": signals.bond_rule.compute(market.ret)}
    band = cfg.band_pct / len(cfg.assets)
    spy = market.close["SPY"]
    big_dd = (signals.drawdown.compute(spy).reindex(idx) <= BIG_DD)
    years = len(idx) / 252

    lv = np.log(spy / spy.shift(1))
    fwd = (lv.rolling(20).std().shift(-20) * np.sqrt(252)).reindex(idx)
    print("HMM vol forecast vs next-20-day realized vol, by HMM vol lookback:")
    for w, h in hmms.items():
        f = h["fvol"].reindex(idx).ffill()
        ok = fwd.notna()
        print(f"  {w}d: correlation {f[ok].corr(fwd[ok]):+.3f}, days forecast > 30%: {(f > 0.30).mean():.1%}")

    rows, results, exps = {}, {}, {}
    for w, s, ce, mc in itertools.product(VOL_WINDOWS, SMOOTH, CUT_EXITS, MIN_CUT):
        fvol = hmms[w]["fvol"].reindex(idx).ffill()
        if s > 1:
            fvol = fvol.rolling(s, min_periods=1).mean()
        e = portfolio.exposure.vol_regime(fvol, cfg.buy_line, cfg.cut_line, cfg.persist, ce, mc)
        W = portfolio.targets(base, e, eligible, cfg.caps, cfg.cap_base)
        res = engine.run(W, market, "next_open", band, cfg.cost_bps)
        key = (w, s, ce, mc)
        results[key], exps[key] = res, e
        changes = e != e.shift(1)
        rows[key] = {"Sharpe 07-20": analytics.summary(res, rf, SELECT)["Sharpe"],
                     "Sharpe 21-now": analytics.summary(res, rf, CHECK)["Sharpe"],
                     "Sharpe FULL": analytics.summary(res, rf, FULL)["Sharpe"],
                     "CAGR": analytics.summary(res, rf, FULL)["CAGR"],
                     "MaxDD": analytics.summary(res, rf, FULL)["MaxDD"],
                     "switches/yr": changes.iloc[1:].sum() / years,
                     "switches in big DD": int((changes & big_dd).sum()),
                     "turnover/yr": analytics.summary(res, rf, FULL)["Turnover/yr"],
                     "2008": (1 + analytics.window(res.returns, ("2008-01-01", "2008-12-31"))).prod() - 1,
                     "2020": (1 + analytics.window(res.returns, ("2020-01-01", "2020-12-31"))).prod() - 1,
                     "2022": (1 + analytics.window(res.returns, ("2022-01-01", "2022-12-31"))).prod() - 1}
    t = pd.DataFrame(rows).T
    t.index = [f"vol {w}d, smooth {s}d, leave cut <{ce:.0%}, min cut {mc}d" for w, s, ce, mc in t.index]
    keys = list(rows)

    def neighbours(k):
        out = []
        for pos, grid in enumerate([VOL_WINDOWS, SMOOTH, CUT_EXITS, MIN_CUT]):
            i = grid.index(k[pos])
            for j in (i - 1, i + 1):
                if 0 <= j < len(grid):
                    out.append(k[:pos] + (grid[j],) + k[pos + 1:])
        return out

    sh = {k: rows[k]["Sharpe 07-20"] for k in keys}
    island = {k: np.mean([sh[k]] + [sh[n] for n in neighbours(k)]) for k in keys}
    t["island 07-20"] = [island[k] for k in keys]
    current = (20, 1, 0.30, 0)
    best = max(island, key=island.get)
    fmt = lambda x: f"{x:.3f}"
    print(f"\n=== All {len(keys)} versions, sorted by island score on 2007-2020 (next-open execution) ===")
    print(t.sort_values("island 07-20", ascending=False).to_string(float_format=fmt))

    label = lambda k: f"vol {k[0]}d, smooth {k[1]}d, leave cut <{k[2]:.0%}, min cut {k[3]}d"
    bh = strat.buy_and_hold(cfg, market)
    print("\n=== Current rule G vs the chosen version vs buy & hold ===")
    cmp = t.loc[[label(current), label(best)]].copy()
    cmp.index = [f"Current G: {label(current)}", f"Chosen: {label(best)}"]
    print(cmp.drop(columns=["island 07-20"]).to_string(float_format=fmt))
    print(f"Buy & hold: Sharpe 07-20 {analytics.summary(bh, rf, SELECT)['Sharpe']:.3f}, 21-now "
          f"{analytics.summary(bh, rf, CHECK)['Sharpe']:.3f}, FULL {analytics.summary(bh, rf, FULL)['Sharpe']:.3f}, "
          f"MaxDD {analytics.summary(bh, rf, FULL)['MaxDD']:.3f}")

    print("\nBlock bootstrap (Sharpe difference):")
    for p, per in [("2007-2020", SELECT), ("2021-now", CHECK)]:
        for other, name in [(results[current].returns, "current G"), (bh.returns, "buy & hold")]:
            b = analytics.compare(results[best].returns, other, rf, per)
            print(f"  chosen minus {name}, {p}: {b['diff']:+.3f} (ahead in {b['ahead']:.0%} of paths)")

    print("\nSwitches by year, current vs chosen:")
    by_year = pd.DataFrame({n: (exps[k] != exps[k].shift(1)).iloc[1:].groupby(idx[1:].year).sum()
                            for n, k in [("current", current), ("chosen", best)]})
    print(by_year.T.to_string())
    pd.DataFrame({"current": exps[current], "chosen": exps[best]}).to_csv(os.path.join("results", "lookback_exposures.csv"))


if __name__ == "__main__":
    main()
