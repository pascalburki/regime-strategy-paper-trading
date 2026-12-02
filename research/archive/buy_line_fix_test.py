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
SHIFTS = [0.0, 0.01, 0.02]


def prob_regime(fvol, p_stress, lo, hi, persist, cut_line, cut_exit):
    zone = (p_stress >= lo) & (p_stress <= hi)
    zone &= zone.astype(int).rolling(persist).sum() == persist
    e = portfolio.exposure.vol_regime(fvol, 9.0, cut_line, 1, cut_exit, 0, cut=0.5)
    return e.where(~(zone & (e == 1.0)), 1.5)


def main():
    pd.options.display.width = 250
    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=False)
    idx = market.index[market.index >= pd.Timestamp(cfg.start)]
    h = hmm.reindex(idx).ffill()
    fvol, ps, pm = h["fvol"], h["p_stress"], h["p_moderate"]
    g = portfolio.exposure.vol_regime(fvol, cfg.buy_line, cfg.cut_line, cfg.persist, cfg.cut_exit)
    years = len(idx) / 252

    print("=== Why only 69 days at 1.5x ===")
    print(f"Fitted state vols over 2007-now: calm {h['vol_calm'].min():.1%}-{h['vol_calm'].max():.1%}, "
          f"moderate {h['vol_moderate'].min():.1%}-{h['vol_moderate'].max():.1%}, stress {h['vol_stress'].min():.1%}-{h['vol_stress'].max():.1%}")
    lo_p = ((cfg.buy_line - h["vol_moderate"]) / (h["vol_stress"] - h["vol_moderate"])).median()
    hi_p = ((cfg.cut_line - h["vol_moderate"]) / (h["vol_stress"] - h["vol_moderate"])).median()
    print(f"With calm at ~0%, the forecast is in the 20-30% band only when the stress probability is between "
          f"{lo_p:.0%} and {hi_p:.0%}.")
    buckets = pd.cut(ps, [-1, 0.01, lo_p, hi_p, 0.95, 2], labels=["<1%", f"1-{lo_p:.0%}", f"{lo_p:.0%}-{hi_p:.0%} (band)", f"{hi_p:.0%}-95%", ">95%"])
    print("Share of days by tomorrow's stress probability:")
    print(buckets.value_counts(normalize=True).sort_index().to_string(float_format=lambda x: f"{x:.1%}"))
    mid = (ps >= lo_p) & (ps <= hi_p)
    runs = mid.groupby((mid != mid.shift()).cumsum()).sum()
    runs = runs[runs > 0]
    print(f"Stretches with stress probability inside the band: {len(runs)}; median {runs.median():.0f} days; "
          f"1-2 days: {(runs <= 2).mean():.0%}; 10+ days: {(runs >= 10).sum()}")

    print("\nExample 1, moderate -> stress in 2 days (May 2022):")
    print(h.loc["2022-04-28":"2022-05-10", ["fvol", "p_calm", "p_moderate", "p_stress"]].assign(rule_G=g)
          .to_string(float_format=lambda x: f"{x:.2f}"))
    entries = g.index[(g == 1.5) & (g.shift(1) != 1.5)]
    e0 = entries[2]
    on = g == 1.5
    print(f"\nOn the {int(on.sum())} days at 1.5x: moderate state's fitted vol {h['vol_moderate'][on].min():.1%}-{h['vol_moderate'][on].max():.1%}, "
          f"stress probability max {ps[on].max():.0%}. Months with the moderate state fitted at 20%+: "
          f"{int((h['vol_moderate'].resample('M').last() >= 0.20).sum())} of {h['vol_moderate'].resample('M').last().size}")
    print(f"\nExample 2, one of the 4 times it reached 1.5x ({e0.date()}): stress probability hovered in the band for weeks")
    win = h.loc[e0 - pd.Timedelta(days=16):e0 + pd.Timedelta(days=5), ["fvol", "p_moderate", "p_stress"]].assign(rule_G=g)
    print(win.to_string(float_format=lambda x: f"{x:.2f}"))

    base = portfolio.weights.equal(market.ret, list(cfg.assets)).reindex(idx)
    eligible = {"TLT": signals.bond_rule.compute(market.ret)}
    bw = cfg.band_pct / len(cfg.assets)

    def evaluate(e):
        W = portfolio.targets(base, e, eligible, cfg.caps, cfg.cap_base)
        res = engine.run(W, market, "next_open", bw, cfg.cost_bps)
        r = res.returns
        st = analytics.stats(r, r * 0)
        return res, {"Sharpe 07-20": analytics.sharpe(analytics.window(r, SELECT)),
                     "Sharpe 21-now": analytics.sharpe(analytics.window(r, CHECK)), "Sharpe FULL": st["Sharpe rf=0"],
                     "CAGR": st["CAGR"], "MaxDD": st["MaxDD"], "days 1.5x": int((e == 1.5).sum()),
                     "entries 1.5x": int(((e == 1.5) & (e.shift(1) != 1.5)).sum()),
                     "big trades": int((res.trades.abs() >= 0.05).sum().sum()),
                     "2022": (1 + analytics.window(r, ("2022", "2022"))).prod() - 1}

    def rules(fv):
        out = {"Rule G (buy line 20%)": portfolio.exposure.vol_regime(fv, 0.20, cfg.cut_line, cfg.persist, cfg.cut_exit)}
        for bl in (0.21, 0.22, 0.23, 0.25):
            out[f"Fix 1: buy line {bl:.0%}"] = portfolio.exposure.vol_regime(fv, bl, cfg.cut_line, cfg.persist, cfg.cut_exit)
        for lo in (0.05, 0.10):
            for d in (1, 3, 10):
                out[f"Fix 2: buy when stress prob {lo:.0%}-50% for {d}d"] = prob_regime(fv, ps, lo, 0.5, d, cfg.cut_line, cfg.cut_exit)
        return out

    print("\n=== The fixes, and what happens if a refit pushes the moderate state's vol up ===")
    for shift in SHIFTS:
        fv = fvol + pm * shift
        rows, runs_ = {}, {}
        for name, e in rules(fv).items():
            runs_[name], rows[name] = evaluate(e)
        title = "actual model" if shift == 0 else f"moderate state vol +{shift:.0%} (19.2% -> {0.192 + shift:.1%})"
        print(f"\n--- {title} ---")
        print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x:.3f}"))
        if shift == 0:
            ref = runs_["Rule G (buy line 20%)"].returns
            print("Bootstrap vs rule G (Sharpe rf=0):")
            for name in list(rows)[1:]:
                r = runs_[name].returns
                parts = [f"{p}: {analytics.compare(r, ref, r * 0, per)['diff']:+.3f} (ahead {analytics.compare(r, ref, r * 0, per)['ahead']:.0%})"
                         for p, per in [("07-20", SELECT), ("21-now", CHECK)]]
                print(f"  {name:42s} " + " | ".join(parts))


if __name__ == "__main__":
    main()
