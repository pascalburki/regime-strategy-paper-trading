from dataclasses import dataclass

import numpy as np
import pandas as pd

EXECUTIONS = ("close", "next_close", "next_open")


@dataclass
class Result:
    returns: pd.Series
    turnover: pd.Series
    exposure: pd.Series
    holdings: pd.DataFrame
    trades: pd.DataFrame
    contrib: pd.DataFrame
    execution: str


def _trade(h, w, band):
    new = h.copy()
    if np.isnan(w).all():
        return new, 0.0
    w = np.nan_to_num(w)
    trade = np.abs(w - h[:-1]) > band
    new[:-1][trade] = w[trade]
    new[-1] = 1.0 - new[:-1].sum()
    turnover = np.abs(new[:-1] - h[:-1]).sum() + abs(max(new[-1], 0.0) - max(h[-1], 0.0))
    return new, turnover


def _drift(h, r):
    g = h @ r
    return h * (1 + r) / (1 + g), g


def run(targets, market, execution="close", band=0.006, cost_bps=5.0):
    if execution not in EXECUTIONS:
        raise ValueError(f"execution must be one of {EXECUTIONS}")
    idx = targets.index
    assets = list(targets.columns)
    W = targets.to_numpy(dtype=float)
    if execution == "next_close":
        W = np.vstack([np.full((1, W.shape[1]), np.nan), W[:-1]])
    cash = market.cash.reindex(idx).fillna(0.0).to_numpy()
    borrow = market.borrow.reindex(idx).ffill().to_numpy()
    cost = cost_bps / 1e4
    T, n = len(idx), len(assets)
    h = np.zeros(n + 1)
    h[-1] = 1.0
    out, turnover, exposure = np.zeros(T), np.zeros(T), np.zeros(T)
    held = np.zeros((T, n + 1))
    traded = np.zeros((T, n))
    contrib = np.zeros((T, n + 2))

    if execution in ("close", "next_close"):
        R = market.ret.reindex(idx)[assets].fillna(0.0).to_numpy()
        for i in range(T):
            if i > 0:
                exposure[i] = h[:-1].sum()
                r = np.append(R[i], borrow[i] if h[-1] < 0 else cash[i])
                contrib[i, :n + 1] = h * r
                h, out[i] = _drift(h, r)
            before = h[:-1].copy()
            h, turnover[i] = _trade(h, W[i], band)
            traded[i] = h[:-1] - before
            out[i] -= turnover[i] * cost
            contrib[i, -1] = -turnover[i] * cost
            held[i] = h
    else:
        O = market.overnight.reindex(idx)[assets].fillna(0.0).to_numpy()
        I = market.intraday.reindex(idx)[assets].fillna(0.0).to_numpy()
        held[0] = h
        for i in range(1, T):
            exposure[i] = h[:-1].sum()
            ro = np.append(O[i], borrow[i] if h[-1] < 0 else cash[i])
            contrib[i, :n + 1] = h * ro
            h, g1 = _drift(h, ro)
            before = h[:-1].copy()
            h, turnover[i] = _trade(h, W[i - 1], band)
            traded[i] = h[:-1] - before
            scale = (1 + g1) * (1 - turnover[i] * cost)
            contrib[i, :n] += scale * h[:-1] * I[i]
            contrib[i, -1] = -(1 + g1) * turnover[i] * cost
            h, g2 = _drift(h, np.append(I[i], 0.0))
            out[i] = (1 + g1) * (1 - turnover[i] * cost) * (1 + g2) - 1
            held[i] = h

    d = idx[1:]
    return Result(returns=pd.Series(out[1:], d), turnover=pd.Series(turnover[1:], d),
                  exposure=pd.Series(exposure[1:], d),
                  holdings=pd.DataFrame(held, index=idx, columns=assets + ["CASH"]),
                  trades=pd.DataFrame(traded, index=idx, columns=assets),
                  contrib=pd.DataFrame(contrib[1:], index=d, columns=assets + ["CASH", "COSTS"]),
                  execution=execution)
