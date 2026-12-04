import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab.data import store
from qlab import engine
from qlab.strategies import catalog
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")
OUT = os.path.join(ROOT, "dashboard_data")


def adjusted_ohlc(ticker, idx):
    f = store.ohlcv(ticker, refresh=False)
    k = f["Adj Close"] / f["Close"]
    out = pd.DataFrame({"open": f["Open"] * k, "high": f["High"] * k, "low": f["Low"] * k, "close": f["Adj Close"]})
    return out.reindex(idx)


def main():
    cfg = catalog.STRATEGIES["V7"][1]
    market, hmm = vt.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    members = vt.ensemble_members(cfg)
    hmms = vt.load_ensemble_hmms(members, refresh=False)
    W, brake_share, _ = vt.build_targets_ensemble(members, market, hmms, return_parts=True)
    res = engine.run(W, market, cfg.execution, cfg.band_pct / len(cfg.assets), cfg.cost_bps)  # V7 = the ensemble average
    old = vt.run(cfg, market, hmm)  # old V7: one fixed setting, kept for comparison
    idx = res.returns.index
    assets = list(cfg.assets)

    eq_close = 100000 * (1 + res.returns).cumprod()
    eq_prev = eq_close.shift(1).fillna(100000.0)
    h_end = res.holdings.reindex(idx)
    h_prev = res.holdings.shift(1).reindex(idx).fillna(0.0)
    on = market.overnight.reindex(idx)
    intr = market.intraday.reindex(idx)
    g1 = (h_prev[assets] * on[assets]).sum(axis=1) + h_prev["CASH"] * market.cash.reindex(idx).fillna(0.0)
    eq_open = eq_prev * (1 + g1)
    g2 = eq_close / eq_open - 1
    h_post = h_end[assets].mul(1 + g2, axis=0) / (1 + intr[assets])
    ohlc = {a: adjusted_ohlc(a, idx) for a in assets}
    up = sum(h_post[a].clip(lower=0) * (ohlc[a]["high"] / ohlc[a]["open"] - 1).fillna(0.0) for a in assets)
    dn = sum(h_post[a].clip(lower=0) * (ohlc[a]["low"] / ohlc[a]["open"] - 1).fillna(0.0) for a in assets)
    sig = market.ret[assets].reindex(idx).rolling(63, min_periods=20).std()
    stand_alone = (h_post.clip(lower=0) * sig).sum(axis=1)
    together = res.returns.rolling(63, min_periods=20).std()
    k = (together / stand_alone).clip(0.3, 1.0).fillna(0.7)
    up, dn = up * k, dn * k
    eq_high = np.maximum.reduce([eq_open * (1 + up), eq_open, eq_close])
    eq_low = np.minimum.reduce([eq_open * (1 + dn), eq_open, eq_close])

    spy = adjusted_ohlc("SPY", idx)
    braking = brake_share.reindex(idx).fillna(0.0)
    daily = pd.DataFrame({"V7": res.returns, "SPX": market.ret["SPY"].reindex(idx), "V7_old": old.returns.reindex(idx), "V6": catalog.run("V6", market, hmm).returns.reindex(idx),
                          "v7_open": eq_open, "v7_high": eq_high, "v7_low": eq_low, "v7_close": eq_close,
                          "spy_open": spy["open"], "spy_high": spy["high"], "spy_low": spy["low"], "spy_close": spy["close"],
                          "exposure": h_end[assets].sum(axis=1), "brake": braking.round(3), "p_stress": hmm["p_stress"].reindex(idx).ffill()})
    for a in assets + ["CASH"]:
        daily[f"w_{a}"] = h_end[a]
    for a in ["QQQ", "GLD", "TLT", "XOM"]:
        for col in ("open", "high", "low", "close"):
            daily[f"{a.lower()}_{col}"] = ohlc[a][col]
    daily.index.name = "date"

    t = res.trades.reindex(idx).stack()
    t = t[t.abs() >= 0.001].rename("change").reset_index()
    t.columns = ["date", "symbol", "change"]
    t["side"] = np.where(t["change"] > 0, "buy", "sell")
    t["weight_after"] = [h_end.loc[d, s] for d, s in zip(t["date"], t["symbol"])]
    t["value_traded"] = [abs(c) * eq_open.loc[d] for d, c in zip(t["date"], t["change"])]
    os.makedirs(OUT, exist_ok=True)
    daily.round(6).to_csv(os.path.join(OUT, "v7_backtest_daily.csv"))
    t.round(5).to_csv(os.path.join(OUT, "v7_backtest_trades.csv"), index=False)
    bad = (daily["v7_high"] < daily[["v7_open", "v7_close"]].max(axis=1) - 1e-6).sum() + (daily["v7_low"] > daily[["v7_open", "v7_close"]].min(axis=1) + 1e-6).sum()
    print(f"{len(daily)} days, {len(t)} trades -> {OUT}; candle consistency issues: {bad}; "
          f"median daily range V7 {((daily['v7_high'] - daily['v7_low']) / daily['v7_open']).median():.2%}, SPY {((daily['spy_high'] - daily['spy_low']) / daily['spy_open']).median():.2%}")


if __name__ == "__main__":
    main()
