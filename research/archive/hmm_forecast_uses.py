import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics, engine, portfolio, signals
from qlab.portfolio.constraints import cap_weights
from qlab.portfolio.scaling import realized_vol
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")

PERIODS = [("FULL", ("2007-02-01", None)), ("2007-2019", ("2007-02-01", "2019-12-31")), ("2020-now", ("2020-01-01", None))]
H = 21


def ols_r2(y, X):
    X = np.column_stack([np.ones(len(y))] + list(X))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    pd.options.display.width = 250
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=False)
    spy_r = market.ret["SPY"]
    idx = market.index[market.index >= pd.Timestamp(cfg.start)]
    h = hmm.reindex(idx).ffill()

    print(f"=== 1. How good is the HMM vol forecast? Target = SPY realized vol over the next {H} days ===")
    fut = spy_r.rolling(H).std().shift(-H) * np.sqrt(252)
    preds = {"trailing 5d vol": spy_r.rolling(5).std() * np.sqrt(252), "trailing 20d vol": spy_r.rolling(20).std() * np.sqrt(252),
             "trailing 63d vol": spy_r.rolling(63).std() * np.sqrt(252), "HMM forecast (fvol)": h["fvol"], "HMM p_stress": h["p_stress"]}
    df = pd.concat([fut.rename("future")] + [s.rename(k) for k, s in preds.items()], axis=1).reindex(idx).dropna()
    y = np.log(df["future"].to_numpy())
    rows = {}
    for k in preds:
        xk = np.log(df[k].clip(lower=1e-3).to_numpy()) if k != "HMM p_stress" else df[k].to_numpy()
        rows[k] = {"corr with future vol": df[k].corr(df["future"]), "R2 (log)": ols_r2(y, [xk])}
    rows["20d + 63d trailing"] = {"R2 (log)": ols_r2(y, [np.log(df["trailing 20d vol"]), np.log(df["trailing 63d vol"])])}
    rows["20d + 63d + HMM fvol"] = {"R2 (log)": ols_r2(y, [np.log(df["trailing 20d vol"]), np.log(df["trailing 63d vol"]), np.log(df["HMM forecast (fvol)"])])}
    rows["5d + 20d + 63d trailing"] = {"R2 (log)": ols_r2(y, [np.log(df[c]) for c in ["trailing 5d vol", "trailing 20d vol", "trailing 63d vol"]])}
    rows["5d + 20d + 63d + HMM fvol"] = {"R2 (log)": ols_r2(y, [np.log(df[c]) for c in ["trailing 5d vol", "trailing 20d vol", "trailing 63d vol", "HMM forecast (fvol)"]])}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))

    gap = np.log(df["HMM forecast (fvol)"] / df["trailing 63d vol"])
    fwd_ret = (spy_r.rolling(H).sum().shift(-H)).reindex(df.index)
    q = pd.qcut(gap, 5, labels=["HMM far below 63d", "below", "near", "above", "HMM far above 63d"])
    tab = pd.DataFrame({"days": q.value_counts(sort=False), "next 21d vol / 63d vol": (df["future"] / df["trailing 63d vol"]).groupby(q).median(),
                        "next 21d SPY return": fwd_ret.groupby(q).mean(), "P(next 21d SPY < -5%)": (fwd_ret < -0.05).groupby(q).mean()})
    print("\nWhen the HMM disagrees with trailing 63d vol (quintiles of log HMM / 63d vol):")
    print(tab.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n=== 2. Strategy variants that use the HMM vol forecast (base: inverse-vol direction, 6% target, 1.5x cap) ===")
    d = vt.direction(cfg, market)
    pvol = realized_vol(d, market.ret, cfg.vol_lookback)
    pvol20 = realized_vol(d, market.ret, 20)
    spy63 = signals.realized_vol.compute(market.close["SPY"], 63).reindex(d.index)
    ratio = (h["fvol"] / spy63).reindex(d.index)
    brake = portfolio.exposure.vol_regime(h["p_stress"].reindex(d.index), 9.0, cfg.brake_on, 1, cfg.brake_off) == 0.5
    fmed = h["fvol"].expanding(252).median().reindex(d.index)
    tgt = pd.Series(cfg.target_vol, index=d.index)
    tgt_brake = tgt.where(~brake, cfg.target_vol * cfg.brake_factor)
    defensive = d.copy()
    defensive[["SPY", "QQQ", "XOM"]] = 0.0
    defensive = defensive.div(defensive.sum(axis=1), axis=0)

    variants = {
        "0. Current: realized vol + p_stress brake": (d, pvol, tgt_brake),
        "1. HMM-scaled vol (63d x HMM/63d SPY), no brake": (d, pvol * ratio, tgt),
        "2. HMM-scaled vol, + brake": (d, pvol * ratio, tgt_brake),
        "3. Only raise vol when HMM above realized, + brake": (d, pvol * ratio.clip(lower=1.0), tgt_brake),
        "4. Only lower vol when HMM below realized (faster re-entry), + brake": (d, pvol * ratio.clip(upper=1.0), tgt_brake),
        "5. Max of 20d and 63d vol, + brake (no extra HMM)": (d, np.maximum(pvol, pvol20), tgt_brake),
        "6. Smooth brake: target x clip(median fvol / fvol, 0.5, 1)": (d, pvol, tgt * (fmed / h["fvol"].reindex(d.index)).clip(0.5, 1.0)),
        "7. Smooth brake x clip(.., 0.25, 1)": (d, pvol, tgt * (fmed / h["fvol"].reindex(d.index)).clip(0.25, 1.0)),
        "8. Brake + rotate to GLD/TLT in stress (no stocks)": (d.where(~brake, defensive, axis=0), pvol, tgt_brake),
        "9. Early brake: also halve when HMM > 1.3x 63d SPY vol": (d, pvol, tgt.where(~(brake | (ratio > 1.3)), cfg.target_vol * cfg.brake_factor)),
    }
    rows, rets = {}, {}
    for name, (dir_, vol, target) in variants.items():
        if name.startswith("8"):
            vol = realized_vol(dir_.fillna(d), market.ret, cfg.vol_lookback)
            dir_ = dir_.fillna(d)
        scale = (target / vol).clip(0, cfg.max_exposure).fillna(1.0)
        res = engine.run(cap_weights(dir_.mul(scale, axis=0), cfg.caps, "nav"), market, cfg.execution, cfg.band_pct / len(cfg.assets), cfg.cost_bps)
        rets[name] = res.returns
        row = {}
        for p, per in PERIODS:
            st = analytics.stats(analytics.window(res.returns, per), analytics.window(res.returns, per) * 0)
            row |= {f"Sharpe {p}": st["Sharpe rf=0"], f"MaxDD {p}": st["MaxDD"], f"Calmar {p}": st["Calmar"]}
        st = analytics.stats(res.returns, res.returns * 0)
        row |= {"CAGR": st["CAGR"], "avg exposure": scale.mean(), "turnover/yr": res.turnover.mean() * 252}
        for yr in ("2008", "2020", "2022"):
            row[yr] = (1 + analytics.window(res.returns, (yr, yr))).prod() - 1
        rows[name] = row
    out = pd.DataFrame(rows).T
    print(out.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\nBootstrap vs the current version (Sharpe difference, share of 5000 paths ahead):")
    base = rets["0. Current: realized vol + p_stress brake"]
    for name, r in rets.items():
        if name.startswith("0"):
            continue
        parts = [f"{p}: {analytics.compare(r, base, r * 0, per)['diff']:+.3f} ({analytics.compare(r, base, r * 0, per)['ahead']:.0%})" for p, per in PERIODS]
        print(f"  {name:70s} " + " | ".join(parts))
    out.to_csv(os.path.join(ROOT, "results", "hmm_forecast_uses.csv"))


if __name__ == "__main__":
    main()
