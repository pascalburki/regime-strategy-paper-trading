import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v3 as v3
import backtest_v4 as v4
import backtest_v5 as v5
import regime_window_test as rw
from exposure_map_check import MAPS, run

warnings.filterwarnings("ignore")

NAMES = {0: "calm", 1: "moderate", 2: "stress"}


def decode(feats, carry):
    labels = {}
    current = rw.WALKFORWARD_START
    while current < feats.index[-1]:
        nxt = current + pd.DateOffset(months=1)
        train = feats.loc[:current]
        test = feats.loc[current:nxt]
        if len(train) < 100 or len(test) == 0:
            current = nxt
            continue
        model = rw.live_model()
        model.fit(train)
        if carry:
            before = feats.loc[feats.index < test.index[0]].to_numpy()
            last = v4.filtered_probs(model, before)[-1]
            prior = last @ model.transmat_
            model.startprob_ = prior / prior.sum()
        X = test.to_numpy()
        for i, d in enumerate(test.index):
            if d not in labels:
                labels[d] = int(model.predict(X[:i + 1])[-1])
        current = nxt
    return pd.Series(labels).sort_index()


def describe(lab):
    years = (lab.index[-1] - lab.index[0]).days / 365.25
    first = lab.groupby(lab.index.to_period("M")).head(1)
    return {"calm": (lab == 0).mean(), "moderate": (lab == 1).mean(), "stress": (lab == 2).mean(),
            "switches/yr": (lab != lab.shift(1)).iloc[1:].sum() / years,
            "stress spells": int(((lab == 2) & (lab.shift(1) != 2)).sum()),
            "1st day of month = moderate": (first == 1).mean()}


def main():
    pd.options.display.width = 220
    feats = rw.spy_features()
    px, rets, tbill = v5.load_data()
    rf = rets[rw.CASH]
    idx = rets.loc["2015-01-01":].index
    labels = {"live (start = fitted startprob)": decode(feats, False),
              "carry last month's probabilities": decode(feats, True)}
    labels = {k: s.reindex(idx).ffill().fillna(0).astype(int) for k, s in labels.items()}
    old, new = labels.values()

    print("=== Labels 2015-now ===")
    print(pd.DataFrame({k: describe(s) for k, s in labels.items()}).T.to_string(
        formatters={"calm": "{:.1%}".format, "moderate": "{:.1%}".format, "stress": "{:.1%}".format,
                    "switches/yr": "{:.1f}".format, "1st day of month = moderate": "{:.0%}".format}))
    diff = old != new
    dom = pd.Series(idx.day, index=idx)
    first7 = idx.to_series().groupby(idx.to_period("M")).cumcount() < 7
    print(f"\nDays where the labels differ: {diff.mean():.1%} overall; first 7 trading days of a month {diff[first7].mean():.1%}, "
          f"rest {diff[~first7].mean():.1%}")
    print("How they differ (rows = live, columns = carry):")
    print(pd.crosstab(old.map(NAMES), new.map(NAMES)).to_string())
    for name, s in labels.items():
        runs_ = (s == 2).astype(int).diff().fillna(0)
        print(f"Stress spells, {name}: " + ", ".join(f"{a.date()}..{b.date()}" for a, b in
              zip(s.index[runs_ == 1], list(s.index[runs_ == -1]) + [s.index[-1]] * 3)))

    corr = rets["SPY"].rolling(v3.CORR_WINDOW).corr(rets["TLT"])
    bonds_ok = (corr < 0).reindex(idx).fillna(False)
    R = rets.reindex(idx)[rw.ASSETS + [rw.CASH]].to_numpy()
    B = (tbill + v5.BORROW_SPREAD / 252).reindex(idx).to_numpy()
    sh0 = lambda x: x.mean() / x.std() * np.sqrt(252)
    series = {}
    for mname, mapping in MAPS.items():
        for lname, lab in labels.items():
            series[f"{mname} | {lname}"] = run(lab, mapping, idx, bonds_ok, R, B)
    for bname, period in rw.BLOCKS.items():
        t = {}
        for name, (r, to, ex) in series.items():
            s = v5.stats_row(r, to, ex, rf, period)
            s["Sharpe rf=0"] = sh0(v3.window(r, period))
            t[name] = s
        print(f"\n--- {bname} ---")
        print(pd.DataFrame(t).T.to_string(float_format=lambda x: f"{x:,.3f}"))

    print(f"\nBlock bootstrap, carry minus live ({v3.N_BOOT} paths, {v3.BLOCK}-day blocks), Sharpe over T-bills:")
    ex = lambda r: r - rf.reindex(r.index)
    for mname in MAPS:
        a = series[f"{mname} | carry last month's probabilities"][0]
        b = series[f"{mname} | live (start = fitted startprob)"][0]
        for pname, period in [("2015-2022", rw.CHOOSE_ON), ("TEST 2023-now", rw.BLOCKS["TEST 2023-now"]), ("FULL", rw.BLOCKS["FULL 2015-now"])]:
            v3.print_bootstrap(f"{mname}, {pname}", v3.window(ex(a), period), v3.window(ex(b), period))
    pd.DataFrame(labels).to_csv(os.path.join(v3.OUT_DIR, "month_start_labels.csv"))


if __name__ == "__main__":
    main()
