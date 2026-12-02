import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v3 as v3
import regime_window_test as rw

warnings.filterwarnings("ignore")

NAMES = ["calm", "moderate", "stress"]


def stationary(A):
    vals, vecs = np.linalg.eig(A.T)
    v = np.real(vecs[:, np.argmin(np.abs(vals - 1))])
    return v / v.sum()


def main():
    pd.options.display.width = 200
    feats = rw.spy_features()
    rows, models = [], {}
    current = rw.WALKFORWARD_START
    while current < feats.index[-1]:
        nxt = current + pd.DateOffset(months=1)
        train = feats.loc[:current]
        if len(train) >= 100:
            m = rw.live_model()
            m.fit(train)
            models[current] = m
            A = m.transmat_
            vol = m.means_[:, 1] * np.sqrt(252)
            row = {"month": current.date()}
            for i, n in enumerate(NAMES):
                row[f"stay {n}"] = A[i, i]
                row[f"days {n}"] = 1 / (1 - A[i, i]) if A[i, i] < 1 else np.inf
                row[f"vol {n}"] = vol[i]
                row[f"ret {n}"] = m.means_[i, 0] * 252
                row[f"start {n}"] = m.startprob_[i]
            row["vol order ok"] = bool(np.all(np.diff(vol) > 0))
            rows.append(row)
        current = nxt
    hist = pd.DataFrame(rows).set_index("month")
    hist.to_csv(os.path.join(v3.OUT_DIR, "hmm_params_by_month.csv"))

    last_month = max(models)
    m = models[last_month]
    A = pd.DataFrame(m.transmat_, index=[f"from {n}" for n in NAMES], columns=[f"to {n}" for n in NAMES])
    print(f"=== Current live model: trained on SPY {feats.index[0].date()} to {last_month.date()} ({len(feats.loc[:last_month])} days) ===")
    print("\nTransition matrix (chance of tomorrow's state given today's):")
    print(A.to_string(float_format=lambda x: f"{x:.4f}"))
    st = stationary(m.transmat_)
    t = pd.DataFrame({
        "mean daily return": m.means_[:, 0],
        "annualized return": m.means_[:, 0] * 252,
        "mean 20d vol (daily)": m.means_[:, 1],
        "annualized vol": m.means_[:, 1] * np.sqrt(252),
        "expected stay (days)": 1 / (1 - np.diag(m.transmat_)),
        "long-run share of days": st,
        "start probability": m.startprob_,
    }, index=NAMES)
    print("\nWhat each state looks like:")
    print(t.to_string(formatters={
        "mean daily return": lambda x: f"{x:+.3%}", "annualized return": lambda x: f"{x:+.0%}",
        "mean 20d vol (daily)": lambda x: f"{x:.2%}", "annualized vol": lambda x: f"{x:.0%}",
        "expected stay (days)": lambda x: f"{x:.0f}", "long-run share of days": lambda x: f"{x:.0%}",
        "start probability": lambda x: f"{x:.2f}"}))

    month = feats.loc[last_month:]
    post = m.predict_proba(month.to_numpy())
    vit = m.predict(month.to_numpy())
    cur = pd.DataFrame(post, index=month.index.date, columns=[f"P({n})" for n in NAMES])
    cur["live label"] = [NAMES[i] for i in vit]
    cur["SPY 20d vol (ann.)"] = month["vol"].to_numpy() * np.sqrt(252)
    print(f"\nThis month's days ({last_month.date()} on), decoded as live does:")
    print(cur.tail(10).to_string(float_format=lambda x: f"{x:.2f}"))

    print("\n=== How the model has changed across the 143 monthly refits (2015-now) ===")
    yearly = hist.copy()
    yearly.index = pd.to_datetime(yearly.index)
    cols = ["stay calm", "stay moderate", "stay stress", "days stress", "vol calm", "vol moderate", "vol stress", "start calm", "start moderate", "start stress"]
    y = yearly[cols].groupby(yearly.index.year).mean()
    print(y.to_string(formatters={**{c: (lambda x: f"{x:.3f}") for c in cols if c.startswith("stay") or c.startswith("start")},
                                  **{c: (lambda x: f"{x:.0%}") for c in cols if c.startswith("vol")},
                                  "days stress": lambda x: f"{x:.0f}"}))
    bad = hist[~hist["vol order ok"]]
    print(f"\nRefits where states are NOT in volatility order (calm < moderate < stress): {len(bad)}/{len(hist)}; "
          f"by year: {bad.groupby(pd.to_datetime(bad.index).year).size().to_dict()}")


if __name__ == "__main__":
    main()
