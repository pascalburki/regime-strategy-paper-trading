import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics, engine, portfolio, signals
from qlab.data import store
from qlab.signals import hmm_spy
from qlab.strategies import hmm_vol_bands as strat

warnings.filterwarnings("ignore")

SELECT = ("2007-02-01", "2020-12-31")
CHECK = ("2021-01-01", None)
FULL = ("2007-02-01", None)
OWN = ["QQQ", "GLD", "TLT", "XOM"]
FIRST = {"SPY": "1993-01-01", "QQQ": "1999-03-10", "GLD": "2004-11-18", "TLT": "2002-07-30", "XOM": "1993-01-01"}


def fit(sym):
    return sym, hmm_spy.compute({"symbol": sym, "data_start": FIRST[sym]}, refresh=False, verbose=False)


def row(res, years):
    r = res.returns
    st = analytics.stats(r, r * 0)
    return {"Sharpe 07-20": analytics.sharpe(analytics.window(r, SELECT)),
            "Sharpe 21-now": analytics.sharpe(analytics.window(r, CHECK)),
            "Sharpe FULL": st["Sharpe rf=0"], "CAGR": st["CAGR"], "Vol": r.std() * np.sqrt(252), "MaxDD": st["MaxDD"],
            "big trades": int((res.trades.abs() >= 0.05).sum().sum()), "turnover/yr": res.turnover.mean() * 252,
            "2008": (1 + analytics.window(r, ("2008", "2008"))).prod() - 1,
            "2022": (1 + analytics.window(r, ("2022", "2022"))).prod() - 1}


def main():
    pd.options.display.width = 250
    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=False)
    idx = market.index[market.index >= pd.Timestamp(cfg.start)]
    assets = list(cfg.assets)
    years = len(idx) / 252
    spx = market.ret["SPY"]
    fmt = lambda x: f"{x:.3f}"
    band = cfg.band_pct / len(assets)
    eligible = {"TLT": signals.bond_rule.compute(market.ret)}

    print("Fitting the live-style HMM on each asset's own returns (cached after the first run)...")
    with Pool(len(OWN)) as pool:
        own = dict(pool.map(fit, OWN))
    own["SPY"] = hmm

    long_px = store.prices(assets, refresh=False)
    lr = np.log(long_px / long_px.shift(1))
    scale = {a: (lr[a].expanding(252).std() / lr["SPY"].expanding(252).std()).shift(1).reindex(idx).ffill() for a in assets}

    def rule(fvol, k):
        lo, hi = cfg.buy_line * k, cfg.cut_line * k
        fv = (fvol / k).reindex(idx).ffill()
        return portfolio.exposure.vol_regime(fv, cfg.buy_line, cfg.cut_line, cfg.persist, cfg.cut_exit)

    def own_exposure(a):
        return rule(own[a]["fvol"], scale[a])

    spy_e = rule(hmm["fvol"], pd.Series(1.0, index=idx))
    E = {}
    E["A. Everything on SPY's HMM (current rule G)"] = pd.DataFrame({a: spy_e for a in assets})
    E["B. Only stocks (SPY, QQQ, XOM) on SPY's HMM; GLD, TLT held 1.0x"] = \
        pd.DataFrame({a: (spy_e if a in ("SPY", "QQQ", "XOM") else pd.Series(1.0, index=idx)) for a in assets})
    E["C. Each asset on its own HMM (lines scaled to its normal vol)"] = pd.DataFrame({a: own_exposure(a) for a in assets})
    E["D. Stocks on SPY's HMM; GLD, TLT on their own HMM"] = \
        pd.DataFrame({a: (spy_e if a in ("SPY", "QQQ", "XOM") else own_exposure(a)) for a in assets})
    E["E. Stocks on SPY's HMM; GLD, TLT on SPY's HMM cut only (no 1.5x)"] = \
        pd.DataFrame({a: (spy_e if a in ("SPY", "QQQ", "XOM") else spy_e.clip(upper=1.0)) for a in assets})
    E["Same five assets, no timing"] = pd.DataFrame(1.0, index=idx, columns=assets)

    base = portfolio.weights.equal(market.ret, assets).reindex(idx)
    print("\nForecast vs realized vol (next 20 days), each asset's own HMM:")
    for a in assets:
        fv = own[a]["fvol"].reindex(idx).ffill()
        fwd = (lr[a].rolling(20).std().shift(-20) * np.sqrt(252)).reindex(idx)
        spy_f = hmm["fvol"].reindex(idx).ffill()
        ok = fwd.notna()
        print(f"  {a}: own HMM {fv[ok].corr(fwd[ok]):+.3f}, SPY's HMM {spy_f[ok].corr(fwd[ok]):+.3f}; "
              f"vol scale vs SPY today {scale[a].iloc[-1]:.2f}")

    print("\n=== Question 1: should SPY's HMM drive everything? (Sharpe rf = 0, next-open execution) ===")
    rows, runs = {}, {}
    for name, ex in E.items():
        W = portfolio.targets(base, ex, eligible, cfg.caps, cfg.cap_base)
        runs[name] = engine.run(W, market, "next_open", band, cfg.cost_bps)
        rows[name] = row(runs[name], years)
    s = analytics.stats(analytics.window(spx, FULL), analytics.window(spx, FULL) * 0)
    rows["SPX buy & hold"] = {"Sharpe 07-20": analytics.sharpe(analytics.window(spx, SELECT)),
                              "Sharpe 21-now": analytics.sharpe(analytics.window(spx, CHECK)), "Sharpe FULL": s["Sharpe rf=0"],
                              "CAGR": s["CAGR"], "Vol": analytics.window(spx, FULL).std() * np.sqrt(252), "MaxDD": s["MaxDD"]}
    print(pd.DataFrame(rows).T.to_string(float_format=fmt))
    a_r = runs[list(E)[0]].returns
    for name in list(E)[1:-1]:
        parts = [f"{p}: {analytics.compare(runs[name].returns, a_r, a_r * 0, per)['diff']:+.3f} "
                 f"(ahead {analytics.compare(runs[name].returns, a_r, a_r * 0, per)['ahead']:.0%})" for p, per in [("07-20", SELECT), ("21-now", CHECK)]]
        print(f"  {name[:60]:60s} vs A  " + " | ".join(parts))

    print("\n=== Question 2: hold less TLT (rule G timing; XOM 5%; rest split over SPY, QQQ, GLD) ===")
    rows2, runs2 = {}, {}
    for tlt in (0.2375, 0.15, 0.10, 0.05, 0.0):
        other = (1 - 0.05 - tlt) / 3
        wts = {"SPY": other, "QQQ": other, "GLD": other, "TLT": tlt, "XOM": 0.05}
        c = cfg.but(weighting="fixed", fixed_weights=wts)
        runs2[tlt] = strat.run(c, market, hmm)
        rows2[f"TLT {tlt:.1%} / others {other:.1%} each"] = row(runs2[tlt], years) | {"TLT contrib/yr": runs2[tlt].contrib["TLT"].sum() / years}
    print(pd.DataFrame(rows2).T.to_string(float_format=fmt))
    ref = runs2[0.2375].returns
    for tlt in (0.15, 0.10, 0.05, 0.0):
        parts = [f"{p}: {analytics.compare(runs2[tlt].returns, ref, ref * 0, per)['diff']:+.3f} "
                 f"(ahead {analytics.compare(runs2[tlt].returns, ref, ref * 0, per)['ahead']:.0%})" for p, per in [("07-20", SELECT), ("21-now", CHECK)]]
        print(f"  TLT {tlt:.0%} vs 23.75%: " + " | ".join(parts))

    print("\n=== Question 3: how the HMM forecasts returns ===")
    p = hmm_spy.DEFAULTS | {"version": hmm_spy.VERSION}
    feats = hmm_spy.features(p, refresh=False)
    month = hmm_spy.month_starts(p, feats.index[-1])[-1]
    m = hmm_spy.model(p)
    m.fit(feats.loc[:month].to_numpy())
    order = np.argsort(m.means_[:, 1])
    names = {order[0]: "calm", order[1]: "moderate", order[2]: "stress"}
    sd = np.sqrt(np.array([np.diag(c) for c in m.covars_]))
    print(f"Model fitted {month.date()} on SPY {feats.index[0].date()} to {month.date()}. Each state has a mean daily return and a mean 20d vol:")
    st = pd.DataFrame({"mean daily return (ann.)": m.means_[:, 0] * 252, "spread of daily return (ann.)": sd[:, 0] * np.sqrt(252),
                       "mean 20d vol level (ann.)": m.means_[:, 1] * np.sqrt(252), "stay-probability per day": np.diag(m.transmat_)},
                      index=[names[i] for i in range(3)]).loc[["calm", "moderate", "stress"]]
    print(st.to_string(float_format=lambda x: f"{x:+.3f}"))
    print("Return forecast = tomorrow's state probabilities x each state's mean return; vol forecast = same probabilities x each state's vol.")
    full = hmm.reindex(idx).ffill()
    lab = full["label"].map({0: "calm", 1: "moderate", 2: "stress"})
    fwd = (market.close["SPY"].shift(-20) / market.close["SPY"] - 1).reindex(idx) * 252 / 20
    ok = fwd.notna()
    cmp = pd.DataFrame({"HMM's forecast return (ann.)": full["fret"][ok].groupby(lab[ok]).mean(),
                        "what SPY actually did next 20d (ann.)": fwd[ok].groupby(lab[ok]).mean()}).loc[["calm", "moderate", "stress"]]
    print(cmp.to_string(float_format=lambda x: f"{x:+.1%}"))
    print(f"Correlation of return forecast with next-20d return: {full['fret'][ok].corr(fwd[ok]):+.3f}; "
          f"with the vol forecast: {full['fret'].corr(full['fvol']):+.3f}")


if __name__ == "__main__":
    main()
