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
FULL = ("2007-02-01", None)


def hysteresis_cut(fvol, on=0.30, off=0.20):
    state, out = False, np.zeros(len(fvol), dtype=bool)
    for i, f in enumerate(fvol.to_numpy()):
        if not state and f > on:
            state = True
        elif state and f < off:
            state = False
        out[i] = state
    return pd.Series(out, index=fvol.index)


def main():
    pd.options.display.width = 240
    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=False)
    idx = market.index[market.index >= pd.Timestamp(cfg.start)]
    fvol = hmm["fvol"].reindex(idx).ffill()
    label = hmm["label"].reindex(idx).ffill().astype(int)
    spy = market.close["SPY"]
    uptrend = (spy > spy.rolling(200).mean()).reindex(idx).fillna(False)
    cut = hysteresis_cut(fvol)
    calm = label == 0

    print("=== Is 'calm' really 'safer and going up'? SPY over the next 20 days, by HMM state ===")
    fwd = (spy.shift(-20) / spy - 1).reindex(idx)
    fvl = (np.log(spy / spy.shift(1)).rolling(20).std().shift(-20) * np.sqrt(252)).reindex(idx)
    near_high = (signals.drawdown.compute(spy).reindex(idx) > -0.05)
    t = pd.DataFrame({"share of days": label.map({0: "calm", 1: "moderate", 2: "stress"}).value_counts(normalize=True),
                      "next-20d return": fwd.groupby(label.map({0: "calm", 1: "moderate", 2: "stress"})).mean(),
                      "next-20d vol": fvl.groupby(label.map({0: "calm", 1: "moderate", 2: "stress"})).mean(),
                      "SPY above 200d avg": uptrend.groupby(label.map({0: "calm", 1: "moderate", 2: "stress"})).mean(),
                      "SPY within 5% of 1y high": near_high.groupby(label.map({0: "calm", 1: "moderate", 2: "stress"})).mean()})
    t["return / vol"] = t["next-20d return"] * 12.6 / t["next-20d vol"]
    print(t.to_string(float_format=lambda x: f"{x:.3f}"))

    g = portfolio.exposure.vol_regime(fvol, cfg.buy_line, cfg.cut_line, cfg.persist, cfg.cut_exit)
    rules = {"1. Current rule G": (g, 4)}
    for up in (1.25, 1.5):
        rules[f"2. HMM state: calm {up}x / moderate 1.0x / stress 0.5x"] = (label.map({0: up, 1: 1.0, 2: 0.5}), 0)
        rules[f"3. State + cut: calm {up}x, 0.5x from >30% until <20%, else 1.0x"] = \
            (pd.Series(np.where(cut, 0.5, np.where(calm, up, 1.0)), index=idx), 2)
        rules[f"4. Same, calm boost only if SPY > 200d avg ({up}x)"] = \
            (pd.Series(np.where(cut, 0.5, np.where(calm & uptrend, up, 1.0)), index=idx), 3)
    for target in (0.12, 0.15):
        e = (target / fvol).clip(0.5, 1.5)
        rules[f"5. Vol target {target:.0%} (0.5-1.5x, 0.25 steps)"] = ((e / 0.25).round() * 0.25, 1)
    rules["Same five assets, always 1.0x"] = (pd.Series(1.0, index=idx), 0)

    base = portfolio.weights.equal(market.ret, list(cfg.assets)).reindex(idx)
    eligible = {"TLT": signals.bond_rule.compute(market.ret)}
    band = cfg.band_pct / len(cfg.assets)
    spx = market.ret["SPY"]
    zero = pd.Series(0.0, index=idx)
    years = len(idx) / 252
    rows, res_all = {}, {}
    for name, (e, n_params) in rules.items():
        W = portfolio.targets(base, e, eligible, cfg.caps, cfg.cap_base)
        res = engine.run(W, market, "next_open", band, cfg.cost_bps)
        res_all[name] = res
        r = res.returns
        sh = lambda per: analytics.sharpe(analytics.window(r, per))
        full = analytics.stats(analytics.window(r, FULL), zero)
        rows[name] = {"settings": n_params, "Sharpe 07-20": sh(SELECT), "Sharpe 21-now": sh(CHECK), "Sharpe FULL": sh(FULL),
                      "CAGR": full["CAGR"], "MaxDD": full["MaxDD"], "avg exp": res.exposure.mean(),
                      "level changes/yr": (e != e.shift(1)).iloc[1:].sum() / years,
                      "turnover/yr": res.turnover.mean() * 252,
                      "2008": (1 + analytics.window(r, ("2008", "2008"))).prod() - 1,
                      "2022": (1 + analytics.window(r, ("2022", "2022"))).prod() - 1,
                      "2023-24": (1 + analytics.window(r, ("2023", "2024"))).prod() - 1}
    s = analytics.window(spx, FULL)
    st = analytics.stats(s, s * 0)
    rows["SPX buy & hold (benchmark)"] = {"settings": 0, "Sharpe 07-20": analytics.sharpe(analytics.window(spx, SELECT)),
                                          "Sharpe 21-now": analytics.sharpe(analytics.window(spx, CHECK)),
                                          "Sharpe FULL": st["Sharpe rf=0"], "CAGR": st["CAGR"], "MaxDD": st["MaxDD"],
                                          "avg exp": 1.0, "level changes/yr": 0, "turnover/yr": 0,
                                          "2008": (1 + analytics.window(spx, ("2008", "2008"))).prod() - 1,
                                          "2022": (1 + analytics.window(spx, ("2022", "2022"))).prod() - 1,
                                          "2023-24": (1 + analytics.window(spx, ("2023", "2024"))).prod() - 1}
    print("\n=== Simpler rules, next-open execution, Sharpe with rf = 0 ===")
    print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x:.3f}"))

    print("\nBlock bootstrap, Sharpe (rf=0) difference vs current rule G and vs SPX:")
    gr = res_all["1. Current rule G"].returns
    for name in list(rules)[1:-1]:
        parts = []
        for p, per in [("07-20", SELECT), ("21-now", CHECK)]:
            a = analytics.compare(res_all[name].returns, gr, zero, per)
            b = analytics.compare(res_all[name].returns, spx.reindex(gr.index), zero, per)
            parts.append(f"{p}: vs G {a['diff']:+.3f} ({a['ahead']:.0%}), vs SPX {b['diff']:+.3f} ({b['ahead']:.0%})")
        print(f"  {name[:62]:62s} " + " | ".join(parts))


if __name__ == "__main__":
    main()
