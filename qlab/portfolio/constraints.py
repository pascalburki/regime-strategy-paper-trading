import numpy as np
import pandas as pd


def _redistribute(W, excess, receivers):
    held = W[receivers].clip(lower=0.0)
    total = held.sum(axis=1)
    share = held.div(total.where(total > 0), axis=0).fillna(0.0)
    W[receivers] = W[receivers] + share.mul(excess, axis=0)
    return W


def cap_weights(W, caps, base="nav"):
    W = W.copy()
    capped = [a for a in caps if a in W.columns]
    others = [c for c in W.columns if c not in capped]
    for asset in capped:
        ref = W.abs().sum(axis=1) if base == "gross" else pd.Series(1.0, index=W.index)
        excess = (W[asset] - caps[asset] * ref).clip(lower=0.0)
        W[asset] = W[asset] - excess
        W = _redistribute(W, excess, others)
    return W

