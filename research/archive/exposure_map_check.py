import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v3 as v3
import backtest_v5 as v5
import regime_window_test as rw

warnings.filterwarnings("ignore")

MAPS = {"old 1.0/1.0/0": {0: 1.0, 1: 1.0, 2: 0.0}, "new 1.5/1.0/0.5": {0: 1.5, 1: 1.0, 2: 0.5}}


def run(labels, mapping, idx, bonds_ok, R, B):
    lab = labels.reindex(idx).ffill().fillna(0).astype(int)
    e = lab.map(mapping)
    W = pd.DataFrame({a: e / len(rw.ASSETS) for a in rw.ASSETS}, index=idx)
    W.loc[~bonds_ok, "TLT"] = 0.0
    r, to, ex = v5.simulate(W.to_numpy(), R, B, rw.BAND)
    d = idx[1:]
    return pd.Series(r, d), pd.Series(to, d), pd.Series(ex, d)


def main():
    pd.options.display.width = 220
    px, rets, tbill = v5.load_data()
    rf = rets[rw.CASH]
    labels = pd.read_csv(os.path.join(v3.OUT_DIR, "regime_window_labels.csv"), index_col=0, parse_dates=True)
    idx = rets.loc["2015-01-01":].index
    corr = rets["SPY"].rolling(v3.CORR_WINDOW).corr(rets["TLT"])
    bonds_ok = (corr < 0).reindex(idx).fillna(False)
    R = rets.reindex(idx)[rw.ASSETS + [rw.CASH]].to_numpy()
    B = (tbill + v5.BORROW_SPREAD / 252).reindex(idx).to_numpy()

    runs = {"live labels, old 1.0/1.0/0": run(labels["expanding (live)"], MAPS["old 1.0/1.0/0"], idx, bonds_ok, R, B)}
    for col in labels.columns:
        runs[f"{col}, new 1.5/1.0/0.5"] = run(labels[col], MAPS["new 1.5/1.0/0.5"], idx, bonds_ok, R, B)

    live_new = runs["expanding (live), new 1.5/1.0/0.5"]
    avg_exp = v3.window(live_new[2], rw.CHOOSE_ON).mean()
    W = np.full((len(idx), len(rw.ASSETS)), avg_exp / len(rw.ASSETS))
    r, to, ex = v5.simulate(W, R, B, 0.0)
    runs[f"buy & hold levered {avg_exp:.2f}x"] = (pd.Series(r, idx[1:]), pd.Series(to, idx[1:]), pd.Series(ex, idx[1:]))
    bh = rets.loc[idx[1:], rw.ASSETS].mean(axis=1)
    runs["EW buy & hold 1.0x"] = (bh, None, None)

    sh0 = lambda x: x.mean() / x.std() * np.sqrt(252)
    for bname, period in rw.BLOCKS.items():
        t = {}
        for name, (r, to, ex) in runs.items():
            s = v5.stats_row(r, to, ex, rf, period)
            s["Sharpe rf=0"] = sh0(v3.window(r, period))
            t[name] = s
        print(f"\n--- {bname} ---")
        print(pd.DataFrame(t).T.to_string(float_format=lambda x: f"{x:,.3f}"))

    lab = labels["expanding (live)"].reindex(idx).ffill()
    print(f"\nLive labels: calm {(lab == 0).mean():.0%}, moderate {(lab == 1).mean():.0%}, stress {(lab == 2).mean():.0%} of days")
    print(f"Average exposure with new map 2015-2022: {avg_exp:.2f}x; days above 1.0x: {(live_new[2] > 1.0001).mean():.0%}")
    borrow_cost = (np.clip(live_new[2] - 1, 0, None) * pd.Series(B[1:], idx[1:])).sum() / ((idx[-1] - idx[1]).days / 365.25)
    print(f"Approx. borrowing cost per year: {borrow_cost:.2%} of the portfolio")

    print(f"\nBlock bootstrap of the Sharpe difference ({v3.N_BOOT} paths, {v3.BLOCK}-day blocks), over T-bills:")
    ex = lambda r: r - rf.reindex(r.index)
    old = runs["live labels, old 1.0/1.0/0"][0]
    lev = runs[f"buy & hold levered {avg_exp:.2f}x"][0]
    for pname, period in [("2015-2022", rw.CHOOSE_ON), ("TEST 2023-now", rw.BLOCKS["TEST 2023-now"]), ("FULL", rw.BLOCKS["FULL 2015-now"])]:
        v3.print_bootstrap(f"new map minus old map, {pname}", v3.window(ex(live_new[0]), period), v3.window(ex(old), period))
        v3.print_bootstrap(f"new map minus levered buy & hold, {pname}", v3.window(ex(live_new[0]), period), v3.window(ex(lev), period))

    curves = pd.DataFrame({"Live model, new 1.5/1.0/0.5": live_new[0], "Live model, old 1.0/1.0/0": old,
                           f"Buy & hold levered {avg_exp:.2f}x": lev, "Buy & hold 1.0x": bh})
    eq = (100000 * (1 + curves).cumprod()).resample("ME").last()
    eq.index = eq.index.strftime("%Y-%m-%d")
    eq.round(0).to_csv(os.path.join(v3.OUT_DIR, "exposure_map_equity_monthly.csv"))


if __name__ == "__main__":
    main()
