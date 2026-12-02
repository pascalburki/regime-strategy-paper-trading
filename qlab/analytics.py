import numpy as np
import pandas as pd

N_BOOT = 5000
BLOCK = 21


def window(s, period):
    return s.loc[period[0]:period[1]]


def sharpe(x):
    return x.mean() / x.std() * np.sqrt(252)


def stats(r, rf):
    r, rf = r.dropna().align(rf, join="left")
    curve = (1 + r).cumprod()
    years = len(r) / 252
    cagr = curve.iloc[-1] ** (1 / years) - 1
    mdd = (curve / curve.cummax() - 1).min()
    return {"CAGR": cagr, "Sharpe": sharpe(r - rf), "Sharpe rf=0": sharpe(r), "MaxDD": mdd,
            "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan}


def summary(result, rf, period):
    s = stats(window(result.returns, period), rf)
    s["Avg exposure"] = window(result.exposure, period).mean()
    s["Turnover/yr"] = window(result.turnover, period).mean() * 252
    return s


def table(results, rf, period):
    return pd.DataFrame({name: summary(res, rf, period) for name, res in results.items()}).T


def block_bootstrap(a, b, n_boot=N_BOOT, block=BLOCK, seed=7):
    a, b = a.align(b, join="inner")
    x, y = a.to_numpy(), b.to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    per_path = int(np.ceil(n / block))
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = (rng.integers(0, n - block, per_path)[:, None] + np.arange(block)).ravel()[:n]
        diffs[i] = sharpe(x[idx]) - sharpe(y[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": sharpe(x) - sharpe(y), "lo": lo, "hi": hi, "ahead": (diffs > 0).mean()}


def compare(a, b, rf, period):
    ex = lambda r: window(r, period) - rf.reindex(window(r, period).index)
    return block_bootstrap(ex(a), ex(b))


def alpha_beta(r, bench, rf):
    y, x = r.align(bench, join="inner")
    rf = rf.reindex(y.index).fillna(0.0)
    y, x = (y - rf).to_numpy(), (x - rf).to_numpy()
    X = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    se = np.sqrt(resid.var(ddof=2) * np.linalg.inv(X.T @ X).diagonal())
    up, down = x > 0, x < 0
    return {"alpha/yr": coef[0] * 252, "alpha t": coef[0] / se[0], "beta": coef[1], "corr": np.corrcoef(x, y)[0, 1],
            "R2": 1 - resid.var() / y.var(), "up capture": y[up].mean() / x[up].mean(), "down capture": y[down].mean() / x[down].mean()}
