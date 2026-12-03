import dataclasses
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics, engine, signals
from qlab.signals import hmm_spy
from qlab.strategies import catalog
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")


def truncate(market, T):
    def cut(x):
        x = x.copy()
        x.loc[x.index > T] = np.nan
        return x
    return dataclasses.replace(market, **{f.name: cut(getattr(market, f.name)) for f in dataclasses.fields(market)})


def hmm_truncated(T, p, feats, full):
    cut = feats.loc[:T]
    month = pd.Timestamp(T.year, T.month, 1)
    rows = {}
    for s in (month - pd.DateOffset(months=1), month):
        out = hmm_spy.fit_month(cut, s, p)
        if out is not None:
            for d, r in zip(out.index, out.itertuples(index=False)):
                rows.setdefault(d, r)
    recent = pd.DataFrame.from_dict(rows, orient="index", columns=hmm_spy.COLUMNS).sort_index()
    out = pd.concat([full.loc[:month - pd.DateOffset(months=1) - pd.Timedelta(days=1)], recent]).loc[:T]
    return out.reindex(full.index)


def main():
    pd.options.display.width = 220
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=False)
    p = hmm_spy.DEFAULTS | {"version": hmm_spy.VERSION}
    feats = hmm_spy.features(p, refresh=False)
    idx = market.index[market.index >= pd.Timestamp("2008-01-01")]
    rng = np.random.default_rng(1)
    dates = sorted(set(rng.choice(idx[:-5], 22, replace=False)) | {pd.Timestamp("2008-09-15"), pd.Timestamp("2020-03-16"),
                                                                    pd.Timestamp("2022-06-13"), pd.Timestamp("2026-11-23")})
    dates = [pd.Timestamp(d) for d in dates if pd.Timestamp(d) in market.index]

    print("=== 1. Truncation test: blank out all data after day T (prices, returns, T-bills, HMM refit on data up to T), recompute, compare day T ===")
    W_full = {n: vt.build_targets(c, market, hmm) for n, (_, c, _) in catalog.STRATEGIES.items()}
    rows = []
    for T in dates:
        h_cut = hmm_truncated(T, p, feats, hmm)
        hmm_diff = (h_cut.loc[[T], ["fvol", "p_stress", "p_calm"]] - hmm.loc[[T], ["fvol", "p_stress", "p_calm"]]).abs().max().max()
        m_cut = truncate(market, T)
        row = {"T": T.date(), "HMM max diff": hmm_diff}
        for n, (_, c, _) in catalog.STRATEGIES.items():
            W_cut = vt.build_targets(c, m_cut, h_cut)
            row[f"{n} target weight max diff"] = (W_cut.loc[T] - W_full[n].loc[T]).abs().max()
            row[f"{n} exposure"] = W_full[n].loc[T].sum()
        rows.append(row)
    t = pd.DataFrame(rows).set_index("T")
    print(t.to_string(float_format=lambda v: f"{v:.2e}" if v < 0.01 else f"{v:.3f}"))
    worst = t[[c for c in t.columns if "diff" in c]].max()
    print("Largest difference over all tested days:", ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    print("PASS: signals on day T use no data after T" if worst.max() < 1e-9 else "FAIL: some signal changes when future data is removed")

    print("\n=== 2. Engine test: changing the target on day t must not change any return on or before day t ===")
    W = W_full["V7"]
    base = engine.run(W, market, cfg.execution, cfg.band_pct / len(cfg.assets), cfg.cost_bps).returns
    fails = 0
    for t0 in rng.choice(W.index[300:-5], 15, replace=False):
        W2 = W.copy()
        W2.loc[t0] = W2.loc[t0] * 1.7 + 0.05
        r2 = engine.run(W2, market, cfg.execution, cfg.band_pct / len(cfg.assets), cfg.cost_bps).returns
        before = (r2.loc[:t0] - base.loc[:t0]).abs().max()
        after = (r2.loc[t0:].iloc[1] - base.loc[t0:].iloc[1])
        fails += before > 0
        print(f"  changed target on {pd.Timestamp(t0).date()}: max change in returns up to that day {before:.1e}; change on the next day {after:+.2e}")
    print("PASS: a target set at day t's close only affects returns from day t+1 (traded at the next open)" if fails == 0 else f"FAIL in {fails} cases")

    print("\n=== 3. Timing sensitivity: what if signals arrived one day later, or (cheating) one day earlier? ===")
    stats = {}
    for label, shift in [("as built (decide at close t, trade open t+1)", 0), ("one extra day of delay", 1), ("two extra days of delay", 2),
                         ("CHEATING: use tomorrow's signal today", -1)]:
        Ws = W.shift(shift).dropna(how="all") if shift else W
        r = engine.run(Ws, market, cfg.execution, cfg.band_pct / len(cfg.assets), cfg.cost_bps).returns
        s = analytics.stats(r, r * 0)
        stats[label] = {"Sharpe": s["Sharpe rf=0"], "MaxDD": s["MaxDD"], "Calmar": s["Calmar"], "CAGR": s["CAGR"]}
    print(pd.DataFrame(stats).T.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n=== 4. Data checks ===")
    on = market.overnight.drop(columns="BIL")
    intr = market.intraday.drop(columns="BIL")
    gap = ((1 + on) * (1 + intr) - 1 - market.ret.drop(columns="BIL")).abs().max().max()
    print(f"  overnight x intraday reproduces the close-to-close return: max gap {gap:.1e}")
    hm = hmm.index.to_series()
    print(f"  HMM rows: {len(hmm)}, first {hm.iloc[0].date()}, last {hm.iloc[-1].date()}, duplicate dates {hm.duplicated().sum()}")


if __name__ == "__main__":
    main()
