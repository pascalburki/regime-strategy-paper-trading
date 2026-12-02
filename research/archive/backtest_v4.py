import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import logsumexp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v3 as v3

warnings.filterwarnings("ignore")

ASSETS = v3.ASSETS
CASH = v3.CASH
BOND = v3.BOND
TARGET_VOLS = (0.10, 0.125, 0.15)
MAX_EXPOSURE = 1.5
BORROW_SPREAD = 0.015
REENTRY_STEP = 0.25
SELECT = ("2008-01-01", "2020-12-31")
CHECK = v3.CHECK
YEAR_2022 = v3.YEAR_2022
PERIODS = [("2008-now", (None, None)), ("2022", YEAR_2022), ("2021-now", CHECK)]
HMM_FILE = os.path.join(v3.OUT_DIR, "v4_hmm.csv")


def load_data():
    import data_store
    px = data_store.prices(ASSETS + [CASH, v3.TBILL], start=v3.DATA_START)
    px = px.dropna(subset=ASSETS)
    tbill = (px[v3.TBILL].ffill() / 100 / 252).shift(1)
    rets = px[ASSETS] / px[ASSETS].shift(1) - 1
    rets[CASH] = (px[CASH] / px[CASH].shift(1) - 1).fillna(tbill)
    return px[ASSETS], rets.iloc[1:], tbill.iloc[1:].ffill().bfill()


def filtered_probs(model, X):
    var = np.array([np.diag(c) for c in model.covars_])
    mu = model.means_
    ll = -0.5 * (np.log(2 * np.pi * var).sum(1)[None, :] + (((X[:, None, :] - mu[None]) ** 2) / var[None]).sum(2))
    log_a = np.log(model.transmat_ + 1e-300)
    alpha = np.log(model.startprob_ + 1e-300) + ll[0]
    alpha -= logsumexp(alpha)
    out = np.empty((len(X), 3))
    out[0] = np.exp(alpha)
    for t in range(1, len(X)):
        alpha = logsumexp(alpha[:, None] + log_a, axis=0) + ll[t]
        alpha -= logsumexp(alpha)
        out[t] = np.exp(alpha)
    return out


def walkforward(job):
    asset, F = job
    res = pd.DataFrame(np.nan, index=F.index, columns=["p_calm", "p_moderate", "p_stress", "forecast_vol"])
    months = pd.date_range(F.index[0], F.index[-1], freq="MS")
    model = mu = sd = None
    for start in months:
        train = F.loc[F.index < start]
        if len(train) < v3.MIN_TRAIN_DAYS:
            continue
        end = start + pd.offsets.MonthBegin(1)
        test_mask = (F.index >= start) & (F.index < end)
        n_test = int(test_mask.sum())
        if n_test == 0:
            continue
        new_mu, new_sd = train.mean(), train.std()
        new_model = v3.fit_best(((train - new_mu) / new_sd).to_numpy())
        if new_model is not None:
            model, mu, sd = new_model, new_mu, new_sd
        if model is None:
            continue
        hist = F.loc[F.index < end]
        order = np.argsort(model.means_[:, v3.VOL_IDX])
        p = filtered_probs(model, ((hist - mu) / sd).to_numpy())[-n_test:][:, order]
        state_vol = np.clip(model.means_[order, v3.VOL_IDX] * sd["vol"] + mu["vol"], 1e-6, None) * np.sqrt(252)
        res.loc[test_mask] = np.column_stack([p, p @ state_vol])
    return asset, res


def hmm_forecasts(px, reuse):
    if reuse and os.path.isfile(HMM_FILE):
        print(f"Reusing HMM forecasts from {HMM_FILE}")
        wide = pd.read_csv(HMM_FILE, index_col=0, parse_dates=True)
    else:
        feats = v3.build_features(px)
        t0 = time.time()
        with Pool(len(ASSETS)) as pool:
            results = dict(pool.map(walkforward, [(a, feats[a]) for a in ASSETS]))
        print(f"Walk-forward HMMs fitted in {time.time() - t0:.0f}s")
        wide = pd.concat({a: results[a] for a in ASSETS}, axis=1).dropna()
        wide.columns = [f"{a}|{c}" for a, c in wide.columns]
        os.makedirs(v3.OUT_DIR, exist_ok=True)
        wide.to_csv(HMM_FILE)
    fvol = pd.DataFrame({a: wide[f"{a}|forecast_vol"] for a in ASSETS})
    probs = {a: wide[[f"{a}|p_calm", f"{a}|p_moderate", f"{a}|p_stress"]].to_numpy() for a in ASSETS}
    labels = pd.DataFrame({a: probs[a].argmax(axis=1) for a in ASSETS}, index=wide.index)
    return fvol, labels == v3.STRESS, labels


def naive_forecasts(px):
    logret = np.log(px / px.shift(1))
    trailing = logret.rolling(v3.FEATURE_WINDOW).std()
    hi = trailing.expanding(min_periods=252).quantile(2 / 3)
    return trailing * np.sqrt(252), (trailing > hi)


def exposure_path(fvol, stress, bonds_ok, target_vol):
    raw = (target_vol / fvol).clip(upper=MAX_EXPOSURE)
    raw[BOND] = raw[BOND].where(bonds_ok & ~stress[BOND], 0.0)
    E = raw[ASSETS].to_numpy()
    out = np.zeros_like(E)
    prev = np.zeros(E.shape[1])
    for i in range(len(E)):
        prev = np.where(E[i] > prev, prev + REENTRY_STEP * (E[i] - prev), E[i])
        out[i] = prev
    return pd.DataFrame(out, index=raw.index, columns=ASSETS)


def target_weights(exposure):
    w = exposure / len(ASSETS)
    w[CASH] = 1.0 - w[ASSETS].sum(axis=1)
    return w


def simulate(target, rets, borrow, band=v3.BAND):
    cols = ASSETS + [CASH]
    idx = target.index
    T = target[cols].to_numpy()
    R = rets.reindex(idx)[cols].to_numpy()
    B = borrow.reindex(idx).to_numpy()
    h = np.zeros(len(cols))
    h[-1] = 1.0
    out = np.zeros(len(T))
    turnover = np.zeros(len(T))
    exposure = np.zeros(len(T))
    for i in range(len(T)):
        if i > 0:
            exposure[i] = h[:-1].sum()
            r = R[i].copy()
            if h[-1] < 0:
                r[-1] = B[i]
            gross = h @ r
            h = h * (1 + r) / (1 + gross)
            out[i] = gross
        new = h.copy()
        trade = np.abs(T[i, :-1] - h[:-1]) > band
        new[:-1][trade] = T[i, :-1][trade]
        new[-1] = 1.0 - new[:-1].sum()
        turnover[i] = np.abs(new[:-1] - h[:-1]).sum() + abs(max(new[-1], 0.0) - max(h[-1], 0.0))
        out[i] -= turnover[i] * v3.COST_BPS / 1e4
        h = new
    return (pd.Series(out, index=idx).iloc[1:], pd.Series(turnover, index=idx).iloc[1:],
            pd.Series(exposure, index=idx).iloc[1:])


def full_stats(r, to, ex, rf, period):
    s = v3.stats(v3.window(r, period), rf)
    s["Avg exposure"] = v3.window(ex, period).mean() if ex is not None else 1.0
    s["Turnover/yr"] = v3.window(to, period).mean() * 252 if to is not None else np.nan
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-hmm", action="store_true")
    args = ap.parse_args()
    pd.options.display.float_format = "{:,.3f}".format
    pd.options.display.width = 220

    px, rets, tbill = load_data()
    rf = rets[CASH]
    borrow = tbill + BORROW_SPREAD / 252

    hmm_vol, hmm_stress, hmm_labels = hmm_forecasts(px, args.reuse_hmm)
    if os.path.isfile(v3.LABELS_FILE):
        old = pd.read_csv(v3.LABELS_FILE, index_col=0, parse_dates=True).reindex(hmm_labels.index)
        print(f"Check: v4 HMM's most likely state matches v3's saved labels on {(old.to_numpy() == hmm_labels.to_numpy()).mean():.2%} of asset-days")
    naive_vol, naive_stress = naive_forecasts(px)

    idx = hmm_vol.index.intersection(rets.index)
    corr = rets["SPY"].rolling(v3.CORR_WINDOW).corr(rets[BOND])
    bonds_ok = (corr < 0).reindex(idx).fillna(False)
    versions = {
        "HMM": (hmm_vol.loc[idx], hmm_stress.loc[idx]),
        "Naive": (naive_vol.reindex(idx), naive_stress.reindex(idx)),
    }
    print(f"Period {idx[1].date()} to {idx[-1].date()}\n")

    print("Average forecast volatility (annualized), 2008-now:")
    print(pd.DataFrame({k: fv.mean() for k, (fv, _) in versions.items()}).T.to_string(float_format=lambda x: f"{x:.1%}"))
    realized = np.log(px / px.shift(1)).rolling(v3.FEATURE_WINDOW).std().shift(-v3.FEATURE_WINDOW).reindex(idx) * np.sqrt(252)
    print("\nForecast error vs the next 20 days' realized volatility (mean absolute error, lower is better):")
    print(pd.DataFrame({k: (fv - realized).abs().mean() for k, (fv, _) in versions.items()}).T.to_string(float_format=lambda x: f"{x:.2%}"))
    print()

    bh = rets.loc[idx, ASSETS].mean(axis=1).iloc[1:]
    rows, runs = [], {}
    for name, (fv, st) in versions.items():
        for tv in TARGET_VOLS:
            r, to, ex = simulate(target_weights(exposure_path(fv, st, bonds_ok, tv)), rets, borrow)
            runs[(name, tv)] = (r, to, ex)
            for pname, period in [("2008-2020", SELECT), ("2021-now", CHECK), ("2008-now", (None, None)), ("2022", YEAR_2022)]:
                rows.append({"version": name, "target_vol": tv, "period": pname, **full_stats(r, to, ex, rf, period)})
    grid = pd.DataFrame(rows)
    grid.to_csv(os.path.join(v3.OUT_DIR, "v4_grid.csv"), index=False)

    print("=== Target-vol grid (Sharpe excess over T-bills; chosen on 2008-2020) ===")
    print(grid.pivot_table(index=["version", "target_vol"], columns="period",
                           values=["Sharpe", "CAGR", "MaxDD", "Avg exposure"])
          .reindex(columns=["2008-2020", "2021-now", "2008-now", "2022"], level=1).to_string())

    best = {}
    for name in versions:
        g = grid[(grid.version == name) & (grid.period == "2008-2020")]
        best[name] = g.sort_values("Sharpe", ascending=False).iloc[0].target_vol
    print("\nChosen on 2008-2020: " + ", ".join(f"{k} target vol {tv:.1%}" for k, tv in best.items()))

    for pname, period in PERIODS:
        table = {}
        for name in versions:
            r, to, ex = runs[(name, best[name])]
            table[f"{name} (target {best[name]:.1%})"] = full_stats(r, to, ex, rf, period)
        table["Equal-weight buy & hold"] = full_stats(bh, None, None, rf, period)
        print(f"\n=== {pname} ===")
        print(pd.DataFrame(table).T.to_string())

    print(f"\nBlock bootstrap of the Sharpe difference ({v3.N_BOOT} paths, {v3.BLOCK}-day blocks):")
    ex_bh = bh - rf.reindex(bh.index)
    ex = {name: runs[(name, best[name])][0] - rf.reindex(bh.index) for name in versions}
    for pname, period in [("2008-now", (None, None)), ("2021-now", CHECK)]:
        v3.print_bootstrap(f"HMM minus buy & hold, {pname}", v3.window(ex["HMM"], period), v3.window(ex_bh, period))
        v3.print_bootstrap(f"Naive minus buy & hold, {pname}", v3.window(ex["Naive"], period), v3.window(ex_bh, period))
        v3.print_bootstrap(f"HMM minus naive, {pname}", v3.window(ex["HMM"], period), v3.window(ex["Naive"], period))

    pd.DataFrame({"hmm": runs[("HMM", best["HMM"])][0], "naive": runs[("Naive", best["Naive"])][0],
                  "buy_hold": bh, "tbill": rf.reindex(bh.index)}).to_csv(os.path.join(v3.OUT_DIR, "v4_daily_returns.csv"))


if __name__ == "__main__":
    main()
