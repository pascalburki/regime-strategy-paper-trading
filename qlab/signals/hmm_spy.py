import logging

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp

from ..data import cache, store

logging.getLogger("hmmlearn").setLevel(logging.ERROR)

NAME = "hmm_spy"
VERSION = 2
DEFAULTS = {
    "symbol": "SPY",
    "data_start": "1993-01-01",
    "walkforward_start": "2007-01-01",
    "vol_window": 20,
    "n_states": 3,
    "random_state": 3,
    "n_iter": 200,
    "tol": 0.01,
    "startprob": [0.34, 0.33, 0.33],
    "transmat_diag": 0.9,
    "means": [[0.0, 0.01], [0.001, 0.02], [-0.001, 0.03]],
    "covar": 0.0001,
}


COLUMNS = ["fvol", "fret", "label", "p_calm", "p_moderate", "p_stress", "vol_calm", "vol_moderate", "vol_stress"]


def features(p, refresh=True):
    close = store.prices(p["symbol"], start=p["data_start"], refresh=refresh)[p["symbol"]]
    r = np.log(close / close.shift(1)).dropna()
    return pd.DataFrame({"returns": r, "vol": r.rolling(p["vol_window"]).std()}).dropna()


def model(p):
    k = p["n_states"]
    m = GaussianHMM(n_components=k, covariance_type="diag", random_state=p["random_state"],
                    n_iter=p["n_iter"], tol=p["tol"], init_params="")
    m.startprob_ = np.array(p["startprob"], dtype=float)
    trans = np.full((k, k), (1 - p["transmat_diag"]) / (k - 1))
    np.fill_diagonal(trans, p["transmat_diag"])
    m.transmat_ = trans
    m.means_ = np.array(p["means"], dtype=float)
    m.covars_ = np.full((k, 2), p["covar"])
    return m


def filtered_probs(m, X):
    var = np.array([np.diag(c) for c in m.covars_])
    mu = m.means_
    ll = -0.5 * (np.log(2 * np.pi * var).sum(1)[None, :] + (((X[:, None, :] - mu[None]) ** 2) / var[None]).sum(2))
    log_a = np.log(m.transmat_ + 1e-300)
    alpha = np.log(m.startprob_ + 1e-300) + ll[0]
    alpha -= logsumexp(alpha)
    out = np.empty((len(X), len(mu)))
    out[0] = np.exp(alpha)
    for t in range(1, len(X)):
        alpha = logsumexp(alpha[:, None] + log_a, axis=0) + ll[t]
        alpha -= logsumexp(alpha)
        out[t] = np.exp(alpha)
    return out


def month_starts(p, last_date):
    starts, current = [], pd.Timestamp(p["walkforward_start"])
    while current < last_date:
        starts.append(current)
        current = current + pd.DateOffset(months=1)
    return starts


def _finite(m):
    return all(np.all(np.isfinite(x)) for x in (m.startprob_, m.transmat_, m.means_, m.covars_))


def fit_month(feats, current, p):
    nxt = current + pd.DateOffset(months=1)
    train = feats.loc[:current]
    test = feats.loc[current:nxt]
    if len(test) == 0:
        return None
    m = model(p)
    m.fit(train.to_numpy())
    if not _finite(m):
        m = model(p)
        q = train["vol"].quantile([0.25, 0.6, 0.9]).to_numpy()
        m.means_ = np.column_stack([np.zeros(3), q])
        m.covars_ = np.column_stack([np.full(3, train["returns"].var()), np.full(3, train["vol"].var())])
        m.fit(train.to_numpy())
        if not _finite(m):
            raise RuntimeError(f"HMM fit failed for {p['symbol']} at {current.date()}")
    hist = feats.loc[:test.index[-1]]
    probs = filtered_probs(m, hist.to_numpy())
    n_before = int((hist.index < test.index[0]).sum())
    tomorrow = probs[-len(test):] @ m.transmat_
    prior = probs[n_before - 1] @ m.transmat_
    m.startprob_ = prior / prior.sum()
    X = test.to_numpy()
    labels = [int(m.predict(X[:i + 1])[-1]) for i in range(len(X))]
    order = np.argsort(m.means_[:, 1])
    return pd.DataFrame({"fvol": tomorrow @ m.means_[:, 1] * np.sqrt(252),
                         "fret": tomorrow @ m.means_[:, 0] * 252,
                         "label": labels,
                         "p_calm": tomorrow[:, order[0]], "p_moderate": tomorrow[:, order[1]],
                         "p_stress": tomorrow[:, order[2]],
                         "vol_calm": m.means_[order[0], 1] * np.sqrt(252),
                         "vol_moderate": m.means_[order[1], 1] * np.sqrt(252),
                         "vol_stress": m.means_[order[2], 1] * np.sqrt(252)}, index=test.index)


def compute(params=None, refresh=True, rebuild=False, verbose=True):
    p = DEFAULTS | (params or {}) | {"version": VERSION}
    feats = features(p, refresh)
    last = feats.index[-1]
    cached, meta = (None, {}) if rebuild else cache.load(NAME, p)
    if cached is not None and pd.Timestamp(meta.get("data_last", "1900-01-01")) >= last:
        return cached

    starts = month_starts(p, last)
    rows = {}
    if cached is not None and len(cached):
        resume = max(s for s in starts if s <= cached.index[-1])
        keep = cached.loc[:resume]
        rows = {d: r for d, r in zip(keep.index, keep.itertuples(index=False))}
        starts = [s for s in starts if s >= resume]
    if verbose:
        print(f"[{NAME}] fitting {len(starts)} month(s)...")
    for s in starts:
        out = fit_month(feats, s, p)
        if out is None:
            continue
        for d, r in zip(out.index, out.itertuples(index=False)):
            rows.setdefault(d, r)
    df = pd.DataFrame.from_dict(rows, orient="index", columns=COLUMNS).sort_index()
    df["label"] = df["label"].astype(int)
    df.index.name = "Date"
    cache.save(NAME, p, df, {"data_last": str(last.date())})
    return df
