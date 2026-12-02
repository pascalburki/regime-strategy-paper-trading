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
HORIZONS = (5, 20, 60)


def drawdown_episodes(r, exposure, labels, top=6):
    curve = (1 + r).cumprod()
    peak = curve.cummax()
    dd = curve / peak - 1
    episodes, in_dd, start = [], False, None
    for d, v in dd.items():
        if v < 0 and not in_dd:
            in_dd, start = True, d
        elif v == 0 and in_dd:
            episodes.append((start, d))
            in_dd = False
    if in_dd:
        episodes.append((start, None))
    rows = []
    for s, e in episodes:
        seg = dd.loc[s:e] if e is not None else dd.loc[s:]
        trough = seg.idxmin()
        fall = slice(s, trough)
        lab = labels.reindex(dd.loc[fall].index)
        rows.append({"peak": (s - pd.Timedelta(days=1)).date(), "trough": trough.date(),
                     "recovered": e.date() if e is not None else "not yet", "depth": seg.min(),
                     "days down": len(dd.loc[fall]),
                     "avg exposure while falling": exposure.reindex(dd.loc[fall].index).mean(),
                     "calm/mod/stress while falling": "/".join(f"{(lab == k).mean():.0%}" for k in (0, 1, 2))})
    return pd.DataFrame(rows).sort_values("depth").head(top)


def hmm_forecasts(feats):
    out = []
    current = rw.WALKFORWARD_START
    while current < feats.index[-1]:
        nxt = current + pd.DateOffset(months=1)
        train = feats.loc[:current]
        test = feats.loc[current:nxt]
        if len(train) >= 100 and len(test):
            m = rw.live_model()
            m.fit(train)
            hist = feats.loc[:test.index[-1]]
            p = v4.filtered_probs(m, hist.to_numpy())[-len(test):]
            nxt_p = p @ m.transmat_
            out.append(pd.DataFrame({"forecast_ret_1d": nxt_p @ m.means_[:, 0],
                                     "forecast_vol_1d": nxt_p @ m.means_[:, 1]}, index=test.index))
        current = nxt
    f = pd.concat(out)
    return f[~f.index.duplicated(keep="first")]


def main():
    pd.options.display.width = 220
    px, rets, tbill = v5.load_data()
    idx = rets.loc["2015-01-01":].index
    labels = pd.read_csv(os.path.join(v3.OUT_DIR, "month_start_labels.csv"), index_col=0,
                         parse_dates=True)["carry last month's probabilities"].reindex(idx).ffill().astype(int)
    corr = rets["SPY"].rolling(v3.CORR_WINDOW).corr(rets["TLT"])
    bonds_ok = (corr < 0).reindex(idx).fillna(False)
    R = rets.reindex(idx)[rw.ASSETS + [rw.CASH]].to_numpy()
    B = (tbill + v5.BORROW_SPREAD / 252).reindex(idx).to_numpy()
    r, to, ex = run(labels, MAPS["new 1.5/1.0/0.5"], idx, bonds_ok, R, B)
    bh = rets.loc[idx[1:], rw.ASSETS].mean(axis=1)

    fmt = {"depth": "{:.1%}".format, "avg exposure while falling": "{:.2f}x".format}
    print("=== 1. Worst drawdowns: strategy (1.5/1.0/0.5 + carry) ===")
    print(drawdown_episodes(r, ex, labels).to_string(index=False, formatters=fmt))
    print("\n=== Worst drawdowns: buy & hold 100% ===")
    print(drawdown_episodes(bh, pd.Series(1.0, bh.index), labels).to_string(index=False, formatters=fmt))

    spy = px["SPY"]
    spy_dd = spy / spy.rolling(252, min_periods=1).max() - 1
    ma200 = spy / spy.rolling(200).mean() - 1
    past20 = spy / spy.shift(20) - 1
    past60 = spy / spy.shift(60) - 1
    fwd = {h: spy.shift(-h) / spy - 1 for h in HORIZONS}
    df = pd.DataFrame({"label": labels.map(NAMES), "SPY below 1y high": spy_dd, "SPY vs 200d avg": ma200,
                       "SPY past 20d": past20, "SPY past 60d": past60,
                       **{f"fwd {h}d": fwd[h] for h in HORIZONS}}).loc[idx]

    print("\n=== 2. Where is SPY when the model says calm / moderate / stress? (averages, 2015-now) ===")
    state = df.groupby("label")[["SPY below 1y high", "SPY vs 200d avg", "SPY past 20d", "SPY past 60d"]].mean()
    state["share of days"] = df["label"].value_counts(normalize=True)
    print(state.reindex(["calm", "moderate", "stress"]).to_string(float_format=lambda x: f"{x:+.1%}"))

    print("\n=== 3. What happened next? SPY forward returns after each label (signal at close t, return from t) ===")
    rows = {}
    for lab_name, g in df.groupby("label"):
        row = {"days": len(g)}
        for h in HORIZONS:
            x = g[f"fwd {h}d"].dropna()
            row[f"avg {h}d"] = x.mean()
            row[f"{h}d up %"] = (x > 0).mean()
        rows[lab_name] = row
    allrow = {"days": len(df)}
    for h in HORIZONS:
        x = df[f"fwd {h}d"].dropna()
        allrow[f"avg {h}d"] = x.mean()
        allrow[f"{h}d up %"] = (x > 0).mean()
    rows["ALL DAYS"] = allrow
    t = pd.DataFrame(rows).T.reindex(["calm", "moderate", "stress", "ALL DAYS"])
    print(t.to_string(formatters={**{c: "{:+.2%}".format for c in t.columns if c.startswith("avg")},
                                  **{c: "{:.0%}".format for c in t.columns if c.endswith("up %")}, "days": "{:.0f}".format}))

    print("\n=== 4. Does buying when SPY is lower pay? SPY forward returns by distance below its 1-year high ===")
    buckets = pd.cut(-df["SPY below 1y high"], [-0.001, 0.02, 0.05, 0.10, 0.20, 1.0],
                     labels=["0-2% below", "2-5%", "5-10%", "10-20%", ">20%"])
    g = df.groupby(buckets)
    t = pd.DataFrame({"days": g.size(),
                      **{f"avg {h}d": g[f"fwd {h}d"].mean() for h in HORIZONS},
                      **{f"{h}d up %": g[f"fwd {h}d"].apply(lambda x: (x.dropna() > 0).mean()) for h in HORIZONS},
                      "model calm %": g["label"].apply(lambda x: (x == "calm").mean()),
                      "model stress %": g["label"].apply(lambda x: (x == "stress").mean()),
                      "strategy exposure": ex.reindex(df.index).groupby(buckets).mean()})
    print(t.to_string(formatters={**{c: "{:+.2%}".format for c in t.columns if c.startswith("avg")},
                                  **{c: "{:.0%}".format for c in t.columns if c.endswith("up %") or c.startswith("model")},
                                  "strategy exposure": "{:.2f}x".format, "days": "{:.0f}".format}))

    print("\n=== 5. The HMM's own forecast: expected next-day SPY return = P(tomorrow's state) x state mean ===")
    f = hmm_forecasts(rw.spy_features()).reindex(idx)
    f["realized 1d"] = spy.shift(-1).reindex(idx) / spy.reindex(idx) - 1
    f["realized 20d"] = df["fwd 20d"]
    f = f.dropna()
    print(f"Correlation of forecast with realized next-day return: {f['forecast_ret_1d'].corr(f['realized 1d']):+.3f}")
    print(f"Correlation of forecast with realized next-20-day return: {f['forecast_ret_1d'].corr(f['realized 20d']):+.3f}")
    fv = f["forecast_vol_1d"]
    realized_vol = np.log(spy / spy.shift(1)).rolling(20).std().shift(-20).reindex(f.index)
    print(f"Correlation of forecast vol with realized next-20-day vol: {fv.corr(realized_vol):+.3f}")
    q = pd.qcut(f["forecast_ret_1d"], 5, labels=["Q1 most bearish", "Q2", "Q3", "Q4", "Q5 most bullish"], duplicates="drop")
    t = f.groupby(q).agg(days=("realized 1d", "size"), forecast_ann=("forecast_ret_1d", lambda x: x.mean() * 252),
                         realized_1d_ann=("realized 1d", lambda x: x.mean() * 252),
                         realized_20d=("realized 20d", "mean"),
                         up_20d=("realized 20d", lambda x: (x > 0).mean()))
    print("By forecast quintile:")
    print(t.to_string(formatters={"forecast_ann": "{:+.0%}".format, "realized_1d_ann": "{:+.0%}".format,
                                  "realized_20d": "{:+.2%}".format, "up_20d": "{:.0%}".format}))


if __name__ == "__main__":
    main()
