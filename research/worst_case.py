import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")
CAPS = [1.0, 1.25, 1.5, 1.75, 2.0]
SCENARIOS = {
    "1987 crash (SPY -20%, QQQ -25%, XOM -20%, GLD 0, TLT +3%)": {"SPY": -0.20, "QQQ": -0.25, "XOM": -0.20, "GLD": 0.0, "TLT": 0.03},
    "Everything falls, March 2020 style (SPY -12%, QQQ -13%, XOM -15%, GLD -5%, TLT -7%)": {"SPY": -0.12, "QQQ": -0.13, "XOM": -0.15, "GLD": -0.05, "TLT": -0.07},
    "Beyond history (SPY -30%, QQQ -35%, XOM -30%, GLD -5%, TLT -5%)": {"SPY": -0.30, "QQQ": -0.35, "XOM": -0.30, "GLD": -0.05, "TLT": -0.05},
}
N, BLOCK = 20000, 21


def longest_underwater(r):
    c = (1 + r).cumprod()
    under = c < c.cummax()
    runs = under.groupby((~under).cumsum()).sum()
    return runs.max() / 252


def main():
    pd.options.display.width = 230
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    res = {c: vt.run(cfg.but(max_exposure=c), market, hmm) for c in CAPS}
    idx = res[1.5].returns.index
    spx = market.ret["SPY"].reindex(idx)
    series = {f"cap {c:g}x": res[c].returns for c in CAPS} | {"SPX": spx}

    print("=== 1. Worst outcomes that actually happened, 2007-now ===")
    rows = {}
    for n, r in series.items():
        c = (1 + r).cumprod()
        rows[n] = {"worst day": r.min(), "worst week": (c / c.shift(5) - 1).min(), "worst month": (c / c.shift(21) - 1).min(),
                   "worst 3 months": (c / c.shift(63) - 1).min(), "worst calendar year": ((1 + r).groupby(r.index.year).prod() - 1).min(),
                   "max drawdown": (c / c.cummax() - 1).min(), "longest time under water (years)": longest_underwater(r)}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.1%}" if abs(v) < 1 else f"{v:.1f}"))

    print(f"\n=== 2. Monte Carlo extremes: {N} simulated 10-year periods (21-day blocks from 2007-now) ===")
    rng = np.random.default_rng(13)
    X = pd.concat(series, axis=1).dropna().to_numpy().T
    H = 10 * 252
    starts = rng.integers(0, X.shape[1] - BLOCK, (N, int(np.ceil(H / BLOCK))))
    ix = (starts[:, :, None] + np.arange(BLOCK)).reshape(N, -1)[:, :H]
    rows = {}
    for i, n in enumerate(series):
        c = np.cumprod(1 + X[i][ix], axis=1)
        dd = (c / np.maximum.accumulate(c, axis=1) - 1).min(axis=1)
        rows[n] = {"drawdown 1 in 100": np.percentile(dd, 1), "drawdown 1 in 1000": np.percentile(dd, 0.1), "worst of all paths": dd.min(),
                   "$100k after 10y, 1 in 100": 100000 * np.percentile(c[:, -1], 1), "$100k after 10y, worst path": 100000 * c[:, -1].min()}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"${v:,.0f}" if abs(v) > 2 else f"{v:.1%}"))

    print("\n=== 3. Sudden overnight shock applied on the worst possible day (the day with the riskiest holdings) ===")
    rows = {}
    for c in CAPS:
        h = res[c].holdings.reindex(idx)
        row = {"highest exposure": h.drop(columns="CASH").sum(axis=1).max(), "highest SPY+QQQ+XOM": (h["SPY"] + h["QQQ"] + h["XOM"]).max()}
        for s, g in SCENARIOS.items():
            loss = sum(h[a] * x for a, x in g.items())
            row[s.split(" (")[0]] = loss.min()
        rows[f"cap {c:g}x"] = row
    rows["SPX"] = {"highest exposure": 1.0, "highest SPY+QQQ+XOM": 1.0} | {s.split(" (")[0]: g["SPY"] for s, g in SCENARIOS.items()}
    print("\n".join(f"  {s}" for s in SCENARIOS))
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.2f}" if v > 0.5 else f"{v:.1%}"))

    print("\n=== 4. How far the market would have to fall in one go, at full exposure, before... ===")
    rows = {}
    for c in CAPS:
        margin = (1 - 0.25) / (c * (1 - 0.25)) if c > 1 else np.nan
        d_call = (1 - 0.25 * c) / (c * (1 - 0.25)) if c > 1 else np.nan
        rows[f"cap {c:g}x"] = {"a margin call (25% maintenance)": -d_call if c > 1 else np.nan, "the account is wiped out": -1 / c}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: "never (no borrowing)" if pd.isna(v) else f"{v:.0%}"))
    print("  (the whole portfolio, not one asset; at full exposure; V7 is at its cap on 3-18% of days and much lower in stress)")


if __name__ == "__main__":
    main()
