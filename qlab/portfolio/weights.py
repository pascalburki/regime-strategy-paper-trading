import numpy as np
import pandas as pd


def _rebalance_days(index, freq, last_is_period_end=None):
    s = index.to_series()
    days = s.groupby(index.to_period(freq)).last().tolist()
    if last_is_period_end is False and days and days[-1] == index[-1]:
        days = days[:-1]
    return days


def _rolling(solver, ret, assets, lookback, freq, min_obs=None, last_is_period_end=None):
    min_obs = min_obs or lookback // 2
    rows = {}
    for d in _rebalance_days(ret.index, freq, last_is_period_end):
        window = ret[assets].loc[:d].tail(lookback).dropna()
        if len(window) >= min_obs:
            rows[d] = solver(window)
    W = pd.DataFrame(rows, index=assets).T.reindex(ret.index).ffill()
    return W.fillna(1.0 / len(assets))


def _inverse_vol(window):
    iv = 1.0 / window.std().clip(lower=1e-8)
    return iv / iv.sum()


def inverse_vol(ret, assets, lookback=63, freq="M", last_is_period_end=None, **_):
    return _rolling(_inverse_vol, ret, assets, lookback, freq, last_is_period_end=last_is_period_end)
