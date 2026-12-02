import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import backtest_v3 as v3
import backtest_v5 as v5
import contrarian_test as ct
import entry_timing_test as et
import hmm_only_test as ho
import inverse_forecast_test as inv
from qlab import analytics
from qlab.signals import hmm_spy
from qlab.strategies import hmm_vol_bands as strat

warnings.filterwarnings("ignore")
ho.CAP_MODE = "nav"


def old_pipeline(persist):
    px, rets, tbill = v5.load_data()
    idx = rets.loc[ct.START:].index
    spy = px["SPY"]
    corr = rets["SPY"].rolling(v3.CORR_WINDOW).corr(rets["TLT"])
    bonds_ok = (corr < 0).reindex(idx).fillna(False)
    R = rets.reindex(idx)[ct.ASSETS + [ct.CASH]].fillna(0.0).to_numpy()
    B = (tbill + v5.BORROW_SPREAD / 252).reindex(idx).ffill().to_numpy()
    sig = pd.read_csv(inv.CACHE, index_col=0, parse_dates=True).reindex(idx).ffill()
    realized = (np.log(spy / spy.shift(1)).rolling(20).std() * np.sqrt(252)).reindex(idx)
    variant = ("persist", persist) if persist > 1 else ("none", None)
    e = et.exposure(sig["fvol"], realized, realized.rolling(20).max(), variant)
    strat_r = ho.sim(e, idx, bonds_ok, R, B)[0]
    bh_r = ho.sim(pd.Series(1.0, index=idx), idx, pd.Series(True, index=idx), R, B)[0]
    return strat_r, bh_r, rets[ct.CASH]


def main():
    old_hmm = pd.read_csv(inv.CACHE, index_col=0, parse_dates=True)
    print("=== 1. Engine + portfolio layers vs the old research code (same HMM signals) ===")
    for persist in (1, 10):
        cfg = strat.Config(persist=persist)
        market, _ = strat.load(cfg) if persist == 1 else (market, None)
        new = strat.run(cfg, market, old_hmm)
        new_bh = strat.buy_and_hold(cfg, market)
        old_r, old_bh, rf = old_pipeline(persist)
        for name, a, b in [(f"rule persist={persist}", new.returns, old_r), ("buy & hold", new_bh.returns, old_bh)]:
            same_idx = a.index.equals(b.index)
            diff = (a - b).abs().max()
            sa, sb = analytics.sharpe(a - rf.reindex(a.index)), analytics.sharpe(b - rf.reindex(b.index))
            print(f"  {name:18s} same dates: {same_idx}, max daily return diff {diff:.2e}, Sharpe new {sa:.4f} vs old {sb:.4f}")

    print("\n=== 2. New HMM signal module vs the cached research signals ===")
    new_hmm = hmm_spy.compute()
    a, b = new_hmm.align(old_hmm, join="inner")
    print(f"  dates compared: {len(a)}; label agreement {(a['label'] == b['label']).mean():.4%}; "
          f"max |fvol diff| {(a['fvol'] - b['fvol']).abs().max():.2e}; max |fret diff| {(a['fret'] - b['fret']).abs().max():.2e}")


if __name__ == "__main__":
    main()
