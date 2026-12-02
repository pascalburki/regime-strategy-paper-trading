import numpy as np
import pandas as pd


def correlation(ret, bond="TLT", equity="SPY", window=63):
    return ret[equity].rolling(window).corr(ret[bond])


def compute(ret, bond="TLT", equity="SPY", window=63, enter=0.0, exit=0.0, persist=1, monthly=False):
    corr = correlation(ret, bond, equity, window)
    c = corr.to_numpy()
    on_ok = np.nan_to_num(c, nan=np.inf) < enter
    off_ok = ~(np.nan_to_num(c, nan=np.inf) < exit)
    out = np.zeros(len(c), dtype=bool)
    state, run_on, run_off = False, 0, 0
    month = corr.index.to_period("M")
    month_end = np.append(month[1:] != month[:-1], True)
    for i in range(len(c)):
        run_on = run_on + 1 if on_ok[i] else 0
        run_off = run_off + 1 if off_ok[i] else 0
        if not monthly or month_end[i]:
            if not state and run_on >= persist:
                state = True
            elif state and run_off >= persist:
                state = False
        out[i] = state
    return pd.Series(out, index=corr.index)
