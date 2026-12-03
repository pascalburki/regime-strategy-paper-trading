import itertools

import numpy as np
import pandas as pd

from .. import analytics, engine


def _neighbours(key, names, grid):
    out = []
    for pos, name in enumerate(names):
        values = grid[name]
        i = values.index(key[pos])
        for j in (i - 1, i + 1):
            if 0 <= j < len(values):
                k = list(key)
                k[pos] = values[j]
                out.append(tuple(k))
    return out


def walkforward(cfg, market, hmm, grid, build_targets, first_oos=2009, verbose=False):
    names = list(grid)
    keys = list(itertools.product(*grid.values()))
    band = cfg.band_pct / len(cfg.assets)
    targets, returns = {}, {}
    for k in keys:
        c = cfg.but(**dict(zip(names, k)))
        targets[k] = build_targets(c, market, hmm)
        returns[k] = engine.run(targets[k], market, cfg.execution, band, cfg.cost_bps).returns
    idx = targets[keys[0]].index
    years = sorted(set(idx.year))
    picks = {}
    for y in years:
        if y < first_oos:
            continue
        past = (cfg.start, f"{y - 1}-12-31")
        sharpe = {k: analytics.sharpe(analytics.window(returns[k], past)) for k in keys}
        island = {k: np.mean([sharpe[k]] + [sharpe[n] for n in _neighbours(k, names, grid)]) for k in keys}
        picks[y] = max(island, key=island.get)
        if verbose:
            print(f"[walk-forward] {y}: {dict(zip(names, picks[y]))}")
    parts = [targets[picks[max(y, first_oos)]][idx.year == y] for y in years]
    W = pd.concat(parts)
    result = engine.run(W, market, cfg.execution, band, cfg.cost_bps)
    table = pd.DataFrame([dict(zip(names, picks[y])) for y in picks], index=list(picks))
    return result, table
