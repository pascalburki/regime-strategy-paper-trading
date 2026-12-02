import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v3 as v3
import backtest_v5 as v5

warnings.filterwarnings("ignore")

ASSETS = ["SPY", "QQQ", "GLD", "TLT", "XOM"]
CASH = "BIL"
DATA_HISTORY_START = "2010-01-01"
WALKFORWARD_START = pd.Timestamp("2015-01-01")
EXPOSURE = {0: 1.0, 1: 1.0, 2: 0.0}
WINDOWS = {
    "expanding (live)": ("expanding",),
    "rolling 5y": ("rolling", 5), "rolling 3y": ("rolling", 3), "rolling 2y": ("rolling", 2), "rolling 1y": ("rolling", 1),
    "recent 12m x2": ("recent", 12, 2), "recent 12m x4": ("recent", 12, 4),
    "decay half-life 3y": ("decay", 3, 8), "decay half-life 1y": ("decay", 1, 8),
}
BLOCKS = {"TRAIN 2015-19": ("2015-01-01", "2019-12-31"), "VALID 2020-22": ("2020-01-01", "2022-12-31"),
          "TEST 2023-now": ("2023-01-01", None), "FULL 2015-now": ("2015-01-01", None)}
CHOOSE_ON = ("2015-01-01", "2022-12-31")
BAND = 0.03 / len(ASSETS)


def live_model():
    model = GaussianHMM(n_components=3, covariance_type="diag", random_state=3, n_iter=200, tol=0.01, init_params="")
    model.startprob_ = np.array([0.34, 0.33, 0.33])
    model.transmat_ = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
    model.means_ = np.array([[0.0, 0.01], [0.001, 0.02], [-0.001, 0.03]])
    model.covars_ = np.array([[0.0001, 0.0001], [0.0001, 0.0001], [0.0001, 0.0001]])
    return model


def spy_features():
    import data_store
    close = data_store.prices("SPY", start=DATA_HISTORY_START)["SPY"]
    returns = np.log(close / close.shift(1)).dropna()
    out = pd.DataFrame({"returns": returns, "vol": returns.rolling(20).std()}).dropna()
    return out


def training_set(feats, current, spec):
    if spec[0] == "rolling":
        train = feats.loc[current - pd.DateOffset(years=spec[1]):current]
    else:
        train = feats.loc[:current]
    blocks = [train]
    if spec[0] == "recent":
        recent = train.loc[train.index > current - pd.DateOffset(months=spec[1])]
        blocks += [recent] * (spec[2] - 1)
    elif spec[0] == "decay":
        half_life, max_weight = spec[1], spec[2]
        age = 0
        while True:
            hi = current - pd.DateOffset(years=age)
            lo = current - pd.DateOffset(years=age + 1)
            if hi <= train.index[0]:
                break
            block = train.loc[(train.index > lo) & (train.index <= hi)]
            weight = max(1, int(round(max_weight * 0.5 ** (age / half_life))))
            blocks += [block] * (weight - 1)
            age += 1
    blocks = [b for b in blocks if len(b) >= 2]
    return train, np.vstack([b.to_numpy() for b in blocks]), [len(b) for b in blocks]


def live_replica(job):
    name, spec, feats = job
    labels = {}
    swapped = 0
    fits = 0
    broken = 0
    prev = None
    current = WALKFORWARD_START
    while current < feats.index[-1]:
        nxt = current + pd.DateOffset(months=1)
        train, X_train, lengths = training_set(feats, current, spec)
        test = feats.loc[current:nxt]
        if len(train) < 100 or len(test) == 0:
            current = nxt
            continue
        model = live_model()
        try:
            model.fit(X_train, lengths)
            ok = all(np.all(np.isfinite(x)) for x in (model.startprob_, model.transmat_, model.means_, model.covars_))
        except Exception:
            ok = False
        fits += 1
        if not ok:
            broken += 1
            if prev is None:
                current = nxt
                continue
            model = prev
        prev = model
        if not np.all(np.diff(model.means_[:, 1]) > 0):
            swapped += 1
        X = test.to_numpy()
        for i, d in enumerate(test.index):
            if d not in labels:
                labels[d] = int(model.predict(X[:i + 1])[-1])
        current = nxt
    return name, pd.Series(labels).sort_index(), fits, swapped, broken


def main():
    pd.options.display.width = 220
    feats = spy_features()
    px, rets, tbill = v5.load_data()
    rf = rets[CASH]
    borrow = (tbill + v5.BORROW_SPREAD / 252)

    jobs = [(name, spec, feats) for name, spec in WINDOWS.items()]
    with Pool(min(len(jobs), os.cpu_count() or 4)) as pool:
        results = pool.map(live_replica, jobs)

    idx = rets.loc["2015-01-01":].index
    corr = rets["SPY"].rolling(v3.CORR_WINDOW).corr(rets["TLT"])
    bonds_ok = (corr < 0).reindex(idx).fillna(False)
    R = rets.reindex(idx)[ASSETS + [CASH]].to_numpy()
    B = borrow.reindex(idx).to_numpy()

    series, labels_all, info = {}, {}, {}
    for name, labels, fits, swapped, broken in results:
        lab = labels.reindex(idx).ffill().fillna(0).astype(int)
        labels_all[name] = lab
        e = lab.map(EXPOSURE)
        W = pd.DataFrame({a: e / len(ASSETS) for a in ASSETS}, index=idx)
        W.loc[~bonds_ok, "TLT"] = 0.0
        r, to, ex = v5.simulate(W.to_numpy(), R, B, BAND)
        d = idx[1:]
        series[name] = (pd.Series(r, d), pd.Series(to, d), pd.Series(ex, d))
        info[name] = (fits, swapped, broken)
    bh = rets.loc[idx[1:], ASSETS].mean(axis=1)

    base = labels_all["expanding (live)"]
    print("=== Regime labels, 2015-now ===")
    rows = {}
    for name, lab in labels_all.items():
        switches = (lab != lab.shift(1)).iloc[1:].sum()
        years = (lab.index[-1] - lab.index[0]).days / 365.25
        stress_runs = ((lab == 2) & (lab.shift(1) != 2)).sum()
        rows[name] = {"calm": (lab == 0).mean(), "moderate": (lab == 1).mean(), "stress": (lab == 2).mean(),
                      "switches/yr": switches / years, "stress spells": stress_runs,
                      "differs from live": (lab != base).mean(),
                      "states out of vol order": f"{info[name][1]}/{info[name][0]}",
                      "broken fits (reused last month)": f"{info[name][2]}/{info[name][0]}"}
    print(pd.DataFrame(rows).T.to_string(formatters={c: (lambda x: f"{x:.1%}") for c in ["calm", "moderate", "stress", "differs from live"]}
                                         | {"switches/yr": lambda x: f"{x:.1f}"}))

    for bname, period in BLOCKS.items():
        t = {name: v5.stats_row(*s, rf, period) for name, s in series.items()}
        t["EW buy & hold"] = v5.stats_row(bh, None, None, rf, period)
        print(f"\n--- {bname} ---")
        print(pd.DataFrame(t).T.to_string(float_format=lambda x: f"{x:,.3f}"))

    choose = {name: v3.stats(v3.window(s[0], CHOOSE_ON), rf)["Sharpe"] for name, s in series.items()}
    best = max(choose, key=choose.get)
    print(f"\nBest on TRAIN+VALID (2015-2022) by Sharpe: {best} ({choose[best]:.3f}); live expanding {choose['expanding (live)']:.3f}")

    print(f"\nBlock bootstrap of the Sharpe difference ({v3.N_BOOT} paths, {v3.BLOCK}-day blocks):")
    ex_base = series["expanding (live)"][0] - rf.reindex(series["expanding (live)"][0].index)
    for name, s in series.items():
        if name == "expanding (live)":
            continue
        ex = s[0] - rf.reindex(s[0].index)
        for pname, period in [("2015-2022", CHOOSE_ON), ("TEST 2023-now", BLOCKS["TEST 2023-now"])]:
            v3.print_bootstrap(f"{name} minus expanding, {pname}", v3.window(ex, period), v3.window(ex_base, period))

    pd.DataFrame(labels_all).to_csv(os.path.join(v3.OUT_DIR, "regime_window_labels.csv"))


if __name__ == "__main__":
    main()
