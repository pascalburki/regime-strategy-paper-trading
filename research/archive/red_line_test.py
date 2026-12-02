import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qlab import analytics, engine, portfolio, signals
from qlab.signals import hmm_spy
from qlab.strategies import hmm_vol_bands as strat

warnings.filterwarnings("ignore")

RED = 0.30
EXITS = [0.10, 0.125, 0.15]
PERIODS = [("2007-2020", ("2007-02-01", "2020-12-31")), ("2021-now", ("2021-01-01", None)), ("FULL", ("2007-02-01", None))]
YEARS = ["2008", "2009", "2011", "2020", "2022", "2025"]


def lookahead_check(n_dates=8, seed=1):
    p = hmm_spy.DEFAULTS | {"version": hmm_spy.VERSION}
    feats = hmm_spy.features(p, refresh=False)
    full = hmm_spy.compute(refresh=False)
    rng = np.random.default_rng(seed)
    dates = sorted(rng.choice(full.index[full.index >= "2008-01-01"], n_dates, replace=False))
    dates += [pd.Timestamp("2008-10-10"), pd.Timestamp("2020-03-16")]
    rows = []
    for d in dates:
        d = pd.Timestamp(d)
        month = max(s for s in hmm_spy.month_starts(p, feats.index[-1]) if s <= d)
        prev = month - pd.DateOffset(months=1)
        truncated = feats.loc[:d]
        out = None
        for s in (prev, month):
            o = hmm_spy.fit_month(truncated, s, p)
            if o is not None and d in o.index and out is None:
                out = o.loc[d]
        rows.append({"date": d.date(), "fvol full data": full.loc[d, "fvol"], "fvol data cut at that day": out["fvol"],
                     "label full": int(full.loc[d, "label"]), "label cut": int(out["label"])})
    return pd.DataFrame(rows)


def main():
    pd.options.display.width = 230
    print("=== 1. Lookahead check: recompute the forecast with every day after the date deleted ===")
    chk = lookahead_check()
    print(chk.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"max difference: {(chk['fvol full data'] - chk['fvol data cut at that day']).abs().max():.2e}, "
          f"labels equal: {(chk['label full'] == chk['label cut']).all()}")

    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=False)
    idx = market.index[market.index >= pd.Timestamp(cfg.start)]
    fvol = hmm["fvol"].reindex(idx).ffill()
    realized = signals.realized_vol.compute(market.close["SPY"]).reindex(idx)
    rf = market.cash
    band = cfg.band_pct / len(cfg.assets)

    def run_exposure(e, execution):
        base = portfolio.weights.equal(market.ret, list(cfg.assets)).reindex(idx)
        eligible = {"TLT": signals.bond_rule.compute(market.ret)}
        W = portfolio.targets(base, e, eligible, cfg.caps, cfg.cap_base)
        return engine.run(W, market, execution, band, cfg.cost_bps)

    rules = {"G: current (1.5x in 20-30% band 10d, 0.5x above 30%)":
             portfolio.exposure.vol_bands(fvol, 0.20, 0.30, 10)}
    for x in EXITS:
        rules[f"Red line: 1.5x when forecast > 30%, back to 1.0x when realized <= {x:.1%}"] = \
            portfolio.exposure.enter_exit(fvol > RED, realized <= x)

    print("\n=== 2. Execution timing (lookahead in the trade, not the forecast) and the red-line rule ===")
    results = {}
    for execution in engine.EXECUTIONS:
        for name, e in rules.items():
            results[(execution, name)] = run_exposure(e, execution)
        results[(execution, "Buy & hold (capped)")] = strat.buy_and_hold(cfg.but(execution=execution), market)
    for execution in engine.EXECUTIONS:
        print(f"\n--- execution: {execution} ---")
        rows = {}
        for name in list(rules) + ["Buy & hold (capped)"]:
            res = results[(execution, name)]
            row = {f"Sharpe {p}": analytics.summary(res, rf, per)["Sharpe"] for p, per in PERIODS}
            full = analytics.summary(res, rf, PERIODS[-1][1])
            row |= {"CAGR": full["CAGR"], "MaxDD": full["MaxDD"], "Avg exp": full["Avg exposure"], "Turnover/yr": full["Turnover/yr"]}
            for y in YEARS:
                row[y] = (1 + analytics.window(res.returns, (f"{y}-01-01", f"{y}-12-31"))).prod() - 1
            rows[name] = row
        print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x:.3f}"))

    print("\n=== Red-line episodes (exit at realized <= 10%), next-open execution ===")
    e = rules[f"Red line: 1.5x when forecast > 30%, back to 1.0x when realized <= {EXITS[0]:.1%}"]
    on = e == 1.5
    starts = idx[on & ~on.shift(1, fill_value=False)]
    ends = idx[~on & on.shift(1, fill_value=False)]
    spy = market.close["SPY"].reindex(idx)
    eps = []
    for s in starts:
        later = ends[ends > s]
        en = later[0] if len(later) else idx[-1]
        seg = spy.loc[s:en]
        eps.append({"enter": s.date(), "exit": en.date(), "days": len(seg), "SPY return": seg.iloc[-1] / seg.iloc[0] - 1,
                    "SPY worst dip after entry": seg.min() / seg.iloc[0] - 1})
    print(pd.DataFrame(eps).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\nBlock bootstrap, next-open execution, Sharpe difference vs buy & hold:")
    bh = results[("next_open", "Buy & hold (capped)")].returns
    for name in rules:
        for p, per in PERIODS[:2]:
            b = analytics.compare(results[("next_open", name)].returns, bh, rf, per)
            print(f"  {name[:60]:60s} {p}: {b['diff']:+.3f} (ahead in {b['ahead']:.0%} of paths)")


if __name__ == "__main__":
    main()
