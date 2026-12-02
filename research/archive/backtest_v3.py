import argparse
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp

warnings.filterwarnings("ignore")

ASSETS = ["SPY", "QQQ", "GLD", "TLT", "XOM"]
CASH = "BIL"
TBILL = "^IRX"
BOND = "TLT"
DATA_START = "2007-01-01"
FEATURE_WINDOW = 20
CORR_WINDOW = 63
MIN_TRAIN_DAYS = 252
SEEDS = (0, 1, 2)
VOL_IDX = 1
COST_BPS = 5.0
BAND = 0.03 / len(ASSETS)
GRID = (0.5, 0.75, 1.0)
SELECT = ("2007-01-01", "2020-12-31")
CHECK = ("2021-01-01", None)
YEAR_2022 = ("2022-01-01", "2022-12-31")
BLOCK = 21
N_BOOT = 5000
CALM, MODERATE, STRESS = 0, 1, 2
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
LABELS_FILE = os.path.join(OUT_DIR, "v3_labels.csv")


def load_data():
    import data_store
    px = data_store.prices(ASSETS + [CASH, TBILL], start=DATA_START)
    px = px.dropna(subset=ASSETS)
    rets = px[ASSETS] / px[ASSETS].shift(1) - 1
    tbill_daily = (px[TBILL].ffill() / 100 / 252).shift(1)
    bil = px[CASH] / px[CASH].shift(1) - 1
    rets[CASH] = bil.fillna(tbill_daily)
    return px[ASSETS], rets.iloc[1:], bil.first_valid_index()


def build_features(px):
    logret = np.log(px / px.shift(1))
    feats = {}
    for a in ASSETS:
        others = [b for b in ASSETS if b != a]
        corr = pd.concat([logret[a].rolling(FEATURE_WINDOW).corr(logret[b]) for b in others], axis=1).mean(axis=1)
        feats[a] = pd.DataFrame({
            "ret": logret[a].rolling(FEATURE_WINDOW).sum(),
            "vol": logret[a].rolling(FEATURE_WINDOW).std(),
            "corr": corr,
        }).dropna()
    return feats


def fit_best(X):
    best, best_ll = None, -np.inf
    for seed in SEEDS:
        model = GaussianHMM(n_components=3, covariance_type="diag", n_iter=200, tol=1e-3, random_state=seed)
        try:
            model.fit(X)
            ll = model.score(X)
        except Exception:
            continue
        if np.isfinite(ll) and ll > best_ll:
            best, best_ll = model, ll
    return best


def filtered_states(model, X):
    var = np.array([np.diag(c) for c in model.covars_])
    mu = model.means_
    ll = -0.5 * (np.log(2 * np.pi * var).sum(1)[None, :] + (((X[:, None, :] - mu[None]) ** 2) / var[None]).sum(2))
    log_a = np.log(model.transmat_ + 1e-300)
    alpha = np.log(model.startprob_ + 1e-300) + ll[0]
    out = np.empty(len(X), dtype=int)
    out[0] = alpha.argmax()
    for t in range(1, len(X)):
        alpha = logsumexp(alpha[:, None] + log_a, axis=0) + ll[t]
        alpha -= alpha.max()
        out[t] = alpha.argmax()
    return out


def walkforward(job):
    asset, F = job
    labels = pd.Series(np.nan, index=F.index)
    months = pd.date_range(F.index[0], F.index[-1], freq="MS")
    model = mu = sd = None
    for start in months:
        train = F.loc[F.index < start]
        if len(train) < MIN_TRAIN_DAYS:
            continue
        end = start + pd.offsets.MonthBegin(1)
        test_mask = (F.index >= start) & (F.index < end)
        n_test = int(test_mask.sum())
        if n_test == 0:
            continue
        new_mu, new_sd = train.mean(), train.std()
        new_model = fit_best(((train - new_mu) / new_sd).to_numpy())
        if new_model is not None:
            model, mu, sd = new_model, new_mu, new_sd
        if model is None:
            continue
        hist = F.loc[F.index < end]
        states = filtered_states(model, ((hist - mu) / sd).to_numpy())
        rank = np.empty(3, dtype=int)
        rank[np.argsort(model.means_[:, VOL_IDX])] = np.arange(3)
        labels[test_mask] = rank[states[-n_test:]]
    return asset, labels


def regime_labels(px, reuse):
    if reuse and os.path.isfile(LABELS_FILE):
        print(f"Reusing regime labels from {LABELS_FILE}")
        return pd.read_csv(LABELS_FILE, index_col=0, parse_dates=True)
    feats = build_features(px)
    t0 = time.time()
    with Pool(len(ASSETS)) as pool:
        results = dict(pool.map(walkforward, [(a, feats[a]) for a in ASSETS]))
    print(f"Walk-forward HMMs fitted in {time.time() - t0:.0f}s")
    labels = pd.DataFrame(results)[ASSETS].dropna().astype(int)
    os.makedirs(OUT_DIR, exist_ok=True)
    labels.to_csv(LABELS_FILE)
    return labels


def target_weights(labels, bonds_ok, calm, moderate):
    expo = {CALM: calm, MODERATE: moderate, STRESS: 0.0}
    w = pd.DataFrame({a: labels[a].map(expo) / len(ASSETS) for a in ASSETS})
    w.loc[~bonds_ok, BOND] = 0.0
    w[CASH] = 1.0 - w[ASSETS].sum(axis=1)
    return w


def simulate(target, rets, band=BAND):
    cols = ASSETS + [CASH]
    T = target[cols].to_numpy()
    R = rets.reindex(target.index)[cols].to_numpy()
    h = np.zeros(len(cols))
    h[-1] = 1.0
    out = np.zeros(len(T))
    turnover = np.zeros(len(T))
    held = np.zeros_like(T)
    traded = np.zeros_like(T)
    for i in range(len(T)):
        if i > 0:
            held[i] = h
            gross = h @ R[i]
            h = h * (1 + R[i]) / (1 + gross)
            out[i] = gross
        new = h.copy()
        trade = np.abs(T[i, :-1] - h[:-1]) > band
        new[:-1][trade] = T[i, :-1][trade]
        new[-1] = 1.0 - new[:-1].sum()
        traded[i] = new - h
        turnover[i] = np.abs(traded[i]).sum()
        out[i] -= turnover[i] * COST_BPS / 1e4
        h = new
    idx = target.index
    return (pd.Series(out, index=idx), pd.Series(turnover, index=idx),
            pd.DataFrame(held, index=idx, columns=cols), pd.DataFrame(traded, index=idx, columns=cols))


def stats(r, rf):
    r, rf = r.dropna().align(rf, join="left")
    curve = (1 + r).cumprod()
    years = len(r) / 252
    cagr = curve.iloc[-1] ** (1 / years) - 1
    ex = r - rf
    mdd = (curve / curve.cummax() - 1).min()
    return {
        "CAGR": cagr,
        "Sharpe": ex.mean() / ex.std() * np.sqrt(252),
        "MaxDD": mdd,
        "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
    }


def window(s, period):
    return s.loc[period[0]:period[1]]


def sharpe(x):
    return x.mean() / x.std() * np.sqrt(252)


def block_bootstrap(a, b, seed=7):
    a, b = a.align(b, join="inner")
    x, y = a.to_numpy(), b.to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    per_path = int(np.ceil(n / BLOCK))
    diffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = (rng.integers(0, n - BLOCK, per_path)[:, None] + np.arange(BLOCK)).ravel()[:n]
        diffs[i] = sharpe(x[idx]) - sharpe(y[idx])
    return sharpe(x) - sharpe(y), diffs


def print_bootstrap(name, a, b):
    diff, diffs = block_bootstrap(a, b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"  {name}: measured {diff:+.3f}, 95% range {lo:+.3f} to {hi:+.3f}, "
          f"paths where the first is ahead {(diffs > 0).mean():.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-labels", action="store_true")
    args = ap.parse_args()

    pd.options.display.float_format = "{:,.3f}".format
    pd.options.display.width = 200

    px, rets, bil_start = load_data()
    print(f"Data {rets.index[0].date()} to {rets.index[-1].date()}; BIL from {bil_start.date()}, T-bill rate (^IRX) before that")

    labels = regime_labels(px, args.reuse_labels)
    spy_tlt_corr = rets["SPY"].rolling(CORR_WINDOW).corr(rets[BOND])
    bonds_ok = (spy_tlt_corr < 0).reindex(labels.index).fillna(False)
    idx = labels.index.intersection(rets.index)
    labels, bonds_ok = labels.loc[idx], bonds_ok.loc[idx]
    rf = rets[CASH]
    print(f"First regime label {idx[0].date()}; every number below covers {idx[1].date()} to {idx[-1].date()}\n")

    shares = pd.DataFrame({a: labels[a].value_counts(normalize=True).reindex([0, 1, 2]).fillna(0).to_numpy() for a in ASSETS},
                          index=["calm", "moderate", "stress"])
    print("Share of days in each regime (per-asset HMM):")
    print((shares * 100).round(0).astype(int).astype(str).add("%").to_string())
    tlt_held = (bonds_ok & (labels[BOND] != STRESS)).mean()
    print(f"\nTLT held on {tlt_held:.0%} of days (its HMM not in stress AND 63-day SPY/TLT correlation < 0)\n")

    bh = rets.loc[idx, ASSETS].mean(axis=1).iloc[1:]

    rows, series, turnovers = [], {}, {}
    for calm in GRID:
        for moderate in GRID:
            r, to, _, _ = simulate(target_weights(labels, bonds_ok, calm, moderate), rets)
            r = r.iloc[1:]
            series[(calm, moderate)] = r
            turnovers[(calm, moderate)] = to.iloc[1:]
            for pname, period in [("2007-2020", SELECT), ("2021-now", CHECK), ("Full", (None, None)), ("2022", YEAR_2022)]:
                rows.append({"calm": calm, "moderate": moderate, "period": pname, **stats(window(r, period), rf)})
    grid = pd.DataFrame(rows)
    grid.to_csv(os.path.join(OUT_DIR, "v3_grid.csv"), index=False)

    sel = grid[grid.period == "2007-2020"].sort_values("Sharpe", ascending=False).iloc[0]
    best = (sel.calm, sel.moderate)
    print(f"=== Exposure grid: Sharpe (excess over T-bills); rows = calm, columns = moderate, stress = 0 ===")
    for pname in ["2007-2020", "2021-now", "Full", "2022"]:
        print(f"\n{pname}" + ("  (selection period)" if pname == "2007-2020" else "  (check period)" if pname == "2021-now" else ""))
        print(grid[grid.period == pname].pivot(index="calm", columns="moderate", values="Sharpe").to_string())
    print("\nFull grid, all metrics:")
    print(grid.pivot_table(index=["calm", "moderate"], columns="period", values=["Sharpe", "CAGR", "MaxDD", "Calmar"])
          .reindex(columns=["2007-2020", "2021-now", "Full", "2022"], level=1).to_string())

    v3 = series[best]
    to = turnovers[best]
    print(f"\nChosen on 2007-2020 by Sharpe: calm {best[0]}, moderate {best[1]}, stress 0")
    print(f"Average turnover {to.mean() * 252:.1f}x per year, cost drag {to.mean() * 252 * COST_BPS / 1e4:.2%} per year, "
          f"trading on {(to > 0).mean():.0%} of days")

    for pname, period in [("2007-now", (None, None)), ("2022 alone", YEAR_2022),
                          ("2007-2020 (selection)", SELECT), ("2021-now (check)", CHECK)]:
        table = pd.DataFrame({
            f"v3 (calm {best[0]}, mod {best[1]})": stats(window(v3, period), rf),
            "Equal-weight buy & hold": stats(window(bh, period), rf),
        }).T
        print(f"\n=== {pname} ===")
        print(table.to_string())

    print(f"\nBlock bootstrap of the Sharpe difference, v3 minus buy & hold ({N_BOOT} paths, {BLOCK}-day blocks):")
    ex_v3, ex_bh = (v3 - rf).dropna(), (bh - rf).dropna()
    print_bootstrap("2007-now", ex_v3, ex_bh)
    print_bootstrap("2021-now (check)", window(ex_v3, CHECK), window(ex_bh, CHECK))

    pd.DataFrame({"v3": v3, "buy_hold": bh, "tbill": rf.reindex(v3.index)}).to_csv(os.path.join(OUT_DIR, "v3_daily_returns.csv"))


if __name__ == "__main__":
    main()
