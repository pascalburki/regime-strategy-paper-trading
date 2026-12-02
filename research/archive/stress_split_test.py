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

SELECT = ("2007-02-01", "2020-12-31")
CHECK = ("2021-01-01", None)


def main():
    pd.options.display.width = 250
    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=False)
    idx = market.index[market.index >= pd.Timestamp(cfg.start)]
    fvol = hmm["fvol"].reindex(idx).ffill()
    label = hmm["label"].reindex(idx).ffill().map({0: "calm", 1: "moderate", 2: "stress"})
    spy = market.close["SPY"]
    years = len(idx) / 252
    g = portfolio.exposure.vol_regime(fvol, cfg.buy_line, cfg.cut_line, cfg.persist, cfg.cut_exit)

    print("=== Why is rule G so rarely at 1.5x? ===")
    print("Forecast vol by HMM state (the forecast is a blend of the three state vols):")
    print(fvol.groupby(label).describe()[["mean", "25%", "50%", "75%"]].loc[["calm", "moderate", "stress"]]
          .to_string(float_format=lambda x: f"{x:.1%}"))
    bins = pd.cut(fvol, [0, 0.15, 0.19, 0.20, 0.25, 0.30, 1], right=False,
                  labels=["<15%", "15-19%", "19-20%", "20-25%", "25-30%", ">=30%"])
    print("\nShare of days by forecast level:")
    print(bins.value_counts(normalize=True).sort_index().to_string(float_format=lambda x: f"{x:.1%}"))
    band = (fvol >= cfg.buy_line) & (fvol <= cfg.cut_line)
    cutting = g == cfg.cut
    persist_ok = band.astype(int).rolling(cfg.persist).sum() == cfg.persist
    print(f"\nDays with forecast in the 20-30% band: {band.sum()}")
    print(f"  of which still in the 0.5x cut (left above 30%, not yet below 20%): {(band & cutting).sum()}")
    print(f"  of which the 10-day wait not yet met:                             {(band & ~cutting & ~persist_ok).sum()}")
    print(f"  of which at 1.5x:                                                   {(g == cfg.buy).sum()}")
    runs = ((band) & (~band.shift(1, fill_value=False))).sum()
    lens = band.groupby((band != band.shift()).cumsum()).sum()
    lens = lens[lens > 0]
    print(f"Separate stretches in the band: {runs}; median length {lens.median():.0f} days; "
          f"stretches of 10+ days: {(lens >= 10).sum()}")

    print("\n=== Can stress be split into 'falling' and 'recovering'? Days rule G is at 0.5x ===")
    ret20 = (spy / spy.shift(20) - 1).reindex(idx)
    ma20 = (spy > spy.rolling(20).mean()).reindex(idx)
    ma50 = (spy > spy.rolling(50).mean()).reindex(idx)
    off_low = (spy / spy.rolling(20).min() - 1).reindex(idx)
    fwd = (spy.shift(-20) / spy - 1).reindex(idx)
    fvl = (np.log(spy / spy.shift(1)).rolling(20).std().shift(-20) * np.sqrt(252)).reindex(idx)
    dip = (spy.rolling(20).min().shift(-20) / spy - 1).reindex(idx)
    tests = {"SPY above its 20-day average": ma20, "SPY above its 50-day average": ma50,
             "SPY up over the last 20 days": ret20 > 0, "SPY 10%+ above its 20-day low": off_low >= 0.10}
    rows = {}
    ok = cutting & fwd.notna()
    for name, up in tests.items():
        for side, mask in [("up", up), ("down", ~up)]:
            m = ok & mask.fillna(False)
            rows[(name, side)] = {"days": int(m.sum()), "next-20d return": fwd[m].mean(),
                                  "share of 20d losses": (fwd[m] < 0).mean(), "next-20d vol": fvl[m].mean(),
                                  "worst 5% of dips": dip[m].quantile(0.05)}
    t = pd.DataFrame(rows).T
    print(t.to_string(float_format=lambda x: f"{x:.3f}"))

    print("\n=== Backtest: in the 0.5x cut, go back to X when SPY is 'recovering' ===")
    base = portfolio.weights.equal(market.ret, list(cfg.assets)).reindex(idx)
    eligible = {"TLT": signals.bond_rule.compute(market.ret)}
    band_w = cfg.band_pct / len(cfg.assets)
    variants = {"Rule G (current)": g}
    for name, up in [("above 20d avg", ma20), ("above 50d avg", ma50), ("up over 20d", ret20 > 0)]:
        for level in (1.0, 1.5):
            variants[f"cut -> {level}x when SPY {name}"] = g.where(~(cutting & up.fillna(False)), level)
    rows, runs_ = {}, {}
    spx = market.ret["SPY"]
    for name, e in variants.items():
        W = portfolio.targets(base, e, eligible, cfg.caps, cfg.cap_base)
        res = engine.run(W, market, "next_open", band_w, cfg.cost_bps)
        runs_[name] = res
        r = res.returns
        st = analytics.stats(r, r * 0)
        rows[name] = {"Sharpe 07-20": analytics.sharpe(analytics.window(r, SELECT)),
                      "Sharpe 21-now": analytics.sharpe(analytics.window(r, CHECK)), "Sharpe FULL": st["Sharpe rf=0"],
                      "CAGR": st["CAGR"], "MaxDD": st["MaxDD"],
                      "level changes/yr": (e != e.shift(1)).iloc[1:].sum() / years,
                      "big trades": int((res.trades.abs() >= 0.05).sum().sum()),
                      "2008": (1 + analytics.window(r, ("2008", "2008"))).prod() - 1,
                      "2020": (1 + analytics.window(r, ("2020", "2020"))).prod() - 1,
                      "2022": (1 + analytics.window(r, ("2022", "2022"))).prod() - 1}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x:.3f}"))
    ref = runs_["Rule G (current)"].returns
    print("\nBootstrap vs rule G (Sharpe rf=0):")
    for name in list(variants)[1:]:
        r = runs_[name].returns
        parts = [f"{p}: {analytics.compare(r, ref, r * 0, per)['diff']:+.3f} (ahead {analytics.compare(r, ref, r * 0, per)['ahead']:.0%})"
                 for p, per in [("07-20", SELECT), ("21-now", CHECK)]]
        print(f"  {name:38s} " + " | ".join(parts))


if __name__ == "__main__":
    main()
