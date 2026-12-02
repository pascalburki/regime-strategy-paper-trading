import itertools
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v3 as v3
import backtest_v4 as v4
import backtest_v5 as v5
import regime_window_test as rw

warnings.filterwarnings("ignore")

ASSETS = rw.ASSETS
CASH = rw.CASH
HMM_DATA_START = "1993-01-01"
WALKFORWARD_START = pd.Timestamp("2007-01-01")
START = "2007-02-01"
SELECT = (START, "2020-12-31")
CHECK = ("2021-01-01", None)
PERIODS = [("2007-2020 (choice)", SELECT), ("2008", ("2008-01-01", "2008-12-31")), ("2020", ("2020-01-01", "2020-12-31")),
           ("2022", ("2022-01-01", "2022-12-31")), ("2021-now (already seen)", CHECK), ("FULL 2007-now", (START, None))]
HIGH_WINDOW = 252
SHAPES = ["step 5/10", "ramp to -10%", "ramp to -20%"]
GUARDS = [("none", None, None), ("cap 1.0 if vol>40%", 0.40, 1.0), ("cap 1.0 if vol>30%", 0.30, 1.0),
          ("cap 0.5 if vol>40%", 0.40, 0.5), ("cap 0.5 if vol>30%", 0.30, 0.5)]
HMM_MAP = {0: 1.5, 1: 1.0, 2: 0.5}
BAND = 0.03 / len(ASSETS)


def spy_features():
    import data_store
    close = data_store.prices("SPY", start=HMM_DATA_START)["SPY"]
    r = np.log(close / close.shift(1)).dropna()
    return pd.DataFrame({"returns": r, "vol": r.rolling(20).std()}).dropna()


def hmm_signals(feats):
    fvol, labels = {}, {}
    current = WALKFORWARD_START
    while current < feats.index[-1]:
        nxt = current + pd.DateOffset(months=1)
        train = feats.loc[:current]
        test = feats.loc[current:nxt]
        if len(test) == 0:
            current = nxt
            continue
        m = rw.live_model()
        m.fit(train)
        hist = feats.loc[:test.index[-1]]
        p = v4.filtered_probs(m, hist.to_numpy())
        n_before = int((hist.index < test.index[0]).sum())
        tomorrow = p[-len(test):] @ m.transmat_
        for d, v in zip(test.index, tomorrow @ m.means_[:, 1] * np.sqrt(252)):
            fvol.setdefault(d, v)
        prior = p[n_before - 1] @ m.transmat_
        m.startprob_ = prior / prior.sum()
        X = test.to_numpy()
        for i, d in enumerate(test.index):
            if d not in labels:
                labels[d] = int(m.predict(X[:i + 1])[-1])
        current = nxt
    return pd.Series(fvol).sort_index(), pd.Series(labels).sort_index()


def base_exposure(dd, shape):
    depth = -dd
    if shape == "step 5/10":
        return pd.Series(np.where(depth >= 0.10, 1.5, np.where(depth >= 0.05, 1.25, 1.0)), index=dd.index)
    full = 0.10 if shape == "ramp to -10%" else 0.20
    return 1.0 + 0.5 * (depth / full).clip(0, 1)


def simulate_exposure(e, idx, bonds_ok, R, B):
    W = pd.DataFrame({a: e / len(ASSETS) for a in ASSETS}, index=idx)
    W.loc[~bonds_ok, "TLT"] = 0.0
    r, to, ex = v5.simulate(W.to_numpy(), R, B, BAND)
    d = idx[1:]
    return pd.Series(r, d), pd.Series(to, d), pd.Series(ex, d)


def main():
    pd.options.display.width = 230
    px, rets, tbill = v5.load_data()
    rf = rets[CASH]
    idx = rets.loc[START:].index
    spy = px["SPY"]
    dd = (spy / spy.rolling(HIGH_WINDOW, min_periods=20).max() - 1).reindex(idx)
    corr = rets["SPY"].rolling(v3.CORR_WINDOW).corr(rets["TLT"])
    bonds_ok = (corr < 0).reindex(idx).fillna(False)
    R = rets.reindex(idx)[ASSETS + [CASH]].fillna(0.0).to_numpy()
    B = (tbill + v5.BORROW_SPREAD / 252).reindex(idx).ffill().to_numpy()

    print("Fitting the live-style HMM monthly from 2007 (trained on SPY since 1993)...")
    fvol, labels = hmm_signals(spy_features())
    fvol = fvol.reindex(idx).ffill()
    labels = labels.reindex(idx).ffill().fillna(1).astype(int)
    realized = np.log(spy / spy.shift(1)).rolling(20).std().shift(-20).reindex(idx) * np.sqrt(252)
    trailing = np.log(spy / spy.shift(1)).rolling(20).std().reindex(idx) * np.sqrt(252)
    ok = realized.notna()
    print(f"HMM forecast vol vs next 20 days' realized vol, 2007-now: correlation {fvol[ok].corr(realized[ok]):+.3f} "
          f"(today's 20-day vol: {trailing[ok].corr(realized[ok]):+.3f})")
    print(f"Days with HMM forecast vol > 30%: {(fvol > 0.30).mean():.1%}, > 40%: {(fvol > 0.40).mean():.1%}")

    runs = {}
    for shape, (gname, thr, cap) in itertools.product(SHAPES, GUARDS):
        e = base_exposure(dd, shape)
        if thr is not None:
            e = e.where(fvol <= thr, np.minimum(e, cap))
        runs[(shape, gname)] = simulate_exposure(e, idx, bonds_ok, R, B)

    sharpe = {k: v3.stats(v3.window(s[0], SELECT), rf)["Sharpe"] for k, s in runs.items()}
    grid = pd.DataFrame(index=SHAPES, columns=[g[0] for g in GUARDS], dtype=float)
    for (shape, g), v in sharpe.items():
        grid.loc[shape, g] = v

    def neighbours(k):
        i, j = SHAPES.index(k[0]), [g[0] for g in GUARDS].index(k[1])
        out = []
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if 0 <= i + di < len(SHAPES) and 0 <= j + dj < len(GUARDS):
                out.append((SHAPES[i + di], GUARDS[j + dj][0]))
        return out

    score = {k: np.mean([sharpe[k]] + [sharpe[n] for n in neighbours(k)]) for k in sharpe}
    island = grid.copy()
    for (shape, g), v in score.items():
        island.loc[shape, g] = v
    best = max(score, key=score.get)
    print("\n=== Sharpe 2007-2020 (over T-bills); rows = shape, columns = HMM vol guard ===")
    print(grid.to_string(float_format=lambda x: f"{x:.3f}"))
    print("Island score (cell averaged with its neighbours):")
    print(island.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"-> chosen: {best[0]}, {best[1]} (Sharpe {sharpe[best]:.3f}, island {score[best]:.3f})")

    hmm_e = labels.map(HMM_MAP)
    hmm_run = simulate_exposure(hmm_e, idx, bonds_ok, R, B)
    no_guard = runs[(best[0], "none")]
    chosen = runs[best]
    avg_exp = v3.window(chosen[2], SELECT).mean()
    lev = simulate_exposure(pd.Series(avg_exp, index=idx), idx, pd.Series(True, index=idx), R, B)
    bh = rets.loc[idx[1:], ASSETS].mean(axis=1)
    gthr_best, gcap_best = [(g[1], g[2]) for g in GUARDS if g[0] == best[1]][0]
    e_naive = base_exposure(dd, best[0])
    if gthr_best is not None:
        e_naive = e_naive.where(trailing <= gthr_best, np.minimum(e_naive, gcap_best))
    naive_run = simulate_exposure(e_naive, idx, bonds_ok, R, B)
    table_runs = {f"Contrarian: {best[0]}, {best[1]}": chosen,
                  f"Contrarian: {best[0]}, guard on today's 20d vol": naive_run,
                  f"Contrarian: {best[0]}, no guard": no_guard,
                  "HMM 1.5/1.0/0.5 + carry": hmm_run,
                  f"Buy & hold levered {avg_exp:.2f}x": lev,
                  "Buy & hold 100%": (bh, None, None)}
    sh0 = lambda x: x.mean() / x.std() * np.sqrt(252)
    for pname, period in PERIODS:
        t = {}
        for name, (r, to, ex) in table_runs.items():
            s = v5.stats_row(r, to, ex, rf, period)
            s["Sharpe rf=0"] = sh0(v3.window(r, period))
            s["Total"] = (1 + v3.window(r, period)).prod() - 1
            t[name] = s
        print(f"\n--- {pname} ---")
        print(pd.DataFrame(t).T.to_string(float_format=lambda x: f"{x:,.3f}"))

    print(f"\nBlock bootstrap of the Sharpe difference ({v3.N_BOOT} paths, {v3.BLOCK}-day blocks), over T-bills:")
    ex = lambda r: r - rf.reindex(r.index)
    for other in ["Buy & hold 100%", f"Buy & hold levered {avg_exp:.2f}x", "HMM 1.5/1.0/0.5 + carry"]:
        for pname, period in [("2007-2020", SELECT), ("2021-now", CHECK)]:
            v3.print_bootstrap(f"chosen minus {other}, {pname}", v3.window(ex(chosen[0]), period),
                               v3.window(ex(table_runs[other][0]), period))

    print("\nWhen does the guard bite? Days where it cut exposure, by year:")
    e_ng = base_exposure(dd, best[0])
    gthr = dict((g[0], g[1]) for g in GUARDS)[best[1]]
    if gthr is not None:
        cut = (fvol > gthr) & (e_ng > 0)
        print(cut.groupby(cut.index.year).sum().loc[lambda s: s > 0].to_dict())

    curves = pd.DataFrame({k: v[0] for k, v in table_runs.items()})
    eq = (100000 * (1 + curves).cumprod()).resample("ME").last()
    eq.index = eq.index.strftime("%Y-%m-%d")
    eq.round(0).to_csv(os.path.join(v3.OUT_DIR, "contrarian_equity_monthly.csv"))
    pd.DataFrame({"forecast_vol": fvol, "hmm_label": labels, "spy_dd": dd}).to_csv(os.path.join(v3.OUT_DIR, "contrarian_signals.csv"))


if __name__ == "__main__":
    main()
