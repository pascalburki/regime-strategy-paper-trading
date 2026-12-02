import numpy as np
import pandas as pd


def realized_vol(direction, ret, lookback=63):
    R = ret[direction.columns].reindex(direction.index).fillna(0.0).to_numpy()
    W = direction.to_numpy()
    out = np.full(len(W), np.nan)
    for t in range(lookback - 1, len(W)):
        x = R[t - lookback + 1:t + 1] @ W[t]
        out[t] = x.std(ddof=1) * np.sqrt(252)
    return pd.Series(out, index=direction.index)

