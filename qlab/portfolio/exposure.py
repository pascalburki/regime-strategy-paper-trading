import numpy as np
import pandas as pd


def vol_regime(fvol, buy_line=0.20, cut_line=0.30, persist=1, cut_exit=None, min_cut_days=0,
               normal=1.0, buy=1.5, cut=0.5):
    cut_exit = cut_line if cut_exit is None else cut_exit
    in_band = (fvol >= buy_line) & (fvol <= cut_line)
    if persist > 1:
        in_band &= in_band.astype(int).rolling(persist).sum() == persist
    f, b = fvol.to_numpy(), in_band.to_numpy()
    out = np.empty(len(f))
    cutting, days = False, 0
    for i in range(len(f)):
        if not cutting and f[i] > cut_line:
            cutting, days = True, 0
        elif cutting and f[i] < cut_exit and days >= min_cut_days:
            cutting = False
        days += 1
        out[i] = cut if cutting else (buy if b[i] else normal)
    return pd.Series(out, index=fvol.index)
