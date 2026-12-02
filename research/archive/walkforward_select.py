import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v3 as v3
import backtest_v5 as v5
import contrarian_test as ct
import entry_timing_test as et
import hmm_only_test as ho
import inverse_forecast_test as inv

warnings.filterwarnings("ignore")
ho.CAP_MODE = "nav"

LOWS = [0.15, 0.20, 0.25]
HIGHS = [0.30, 0.35, 0.40]
FIRST_OOS_YEAR = 2009
OOS = (f"{FIRST_OOS_YEAR}-01-01", None)


def exposure(fvol, realized, peak, variant, lo, hi):
    kind, arg = variant
    buy = (fvol >= lo) & (fvol <= hi)
    if kind == "realized":
        buy &= realized >= lo
    elif kind == "faded":
        buy &= (realized >= lo) & (realized <= peak * (1 - arg))
    elif kind == "persist":
        buy &= buy.astype(int).rolling(arg).sum() == arg
    return pd.Series(np.where(fvol > hi, 0.5, np.where(buy, 1.5, 1.0)), index=fvol.index)


def setup():
    px, rets, tbill = v5.load_data()
    idx = rets.loc[ct.START:].index
    spy = px["SPY"]
    corr = rets["SPY"].rolling(v3.CORR_WINDOW).corr(rets["TLT"])
    bonds_ok = (corr < 0).reindex(idx).fillna(False)
    R = rets.reindex(idx)[ct.ASSETS + [ct.CASH]].fillna(0.0).to_numpy()
    B = (tbill + v5.BORROW_SPREAD / 252).reindex(idx).ffill().to_numpy()
    sig = pd.read_csv(inv.CACHE, index_col=0, parse_dates=True).reindex(idx).ffill()
    realized = (np.log(spy / spy.shift(1)).rolling(20).std() * np.sqrt(252)).reindex(idx)
    peak = realized.rolling(et.PEAK_WINDOW).max()
    return rets, idx, bonds_ok, R, B, sig["fvol"], realized, peak




def sharpe(r, rf):
    x = r - rf.reindex(r.index)
    return x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan


def island(scores, vname):
    out = {}
    for lo, hi in itertools.product(LOWS, HIGHS):
        i, j = LOWS.index(lo), HIGHS.index(hi)
        nb = [(LOWS[i + a], HIGHS[j + b]) for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1))
              if 0 <= i + a < len(LOWS) and 0 <= j + b < len(HIGHS)]
        out[(vname, lo, hi)] = np.mean([scores[(vname, lo, hi)]] + [scores[(vname,) + n] for n in nb])
    return out


def main():
    pd.options.display.width = 230
    rets, idx, bonds_ok, R, B, fvol, realized, peak = setup()
    rf = rets[ct.CASH]
    jobs = [(v, lo, hi) for v in et.VARIANTS for lo in LOWS for hi in HIGHS]
    exps, rets_by = {}, {}
    for vname, lo, hi in jobs:
        e = exposure(fvol, realized, peak, et.VARIANTS[vname], lo, hi)
        exps[(vname, lo, hi)] = e
        rets_by[(vname, lo, hi)] = ho.sim(e, idx, bonds_ok, R, B)[0]

    years = sorted(set(idx.year))
    oos_years = [y for y in years if y >= FIRST_OOS_YEAR]
    picks = {v: {} for v in list(et.VARIANTS) + ["META (picks rule + lines)"]}
    for y in oos_years:
        past = (ct.START, f"{y - 1}-12-31")
        scores = {k: sharpe(v3.window(r, past), rf) for k, r in rets_by.items()}
        best_overall, best_overall_score = None, -np.inf
        for v in et.VARIANTS:
            isl = island(scores, v)
            k = max(isl, key=isl.get)
            picks[v][y] = k
            if isl[k] > best_overall_score:
                best_overall, best_overall_score = k, isl[k]
        picks["META (picks rule + lines)"][y] = best_overall

    def stitched(pmap):
        e = pd.Series(1.0, index=idx)
        first = pmap[oos_years[0]]
        e.loc[: f"{oos_years[0] - 1}-12-31"] = exps[first].loc[: f"{oos_years[0] - 1}-12-31"]
        for y, k in pmap.items():
            m = idx.year == y
            e[m] = exps[k][m]
        return e

    runs = {}
    for name, pmap in picks.items():
        runs[f"WF: {name}"] = ho.sim(stitched(pmap), idx, bonds_ok, R, B)
    runs["Fixed 20/30, rule A (chosen once on 2007-2020)"] = ho.sim(exps[("A. buy on forecast (current)", 0.20, 0.30)], idx, bonds_ok, R, B)
    runs["Fixed 20/30, rule G (chosen once on 2007-2020)"] = ho.sim(exps[("G. forecast in band 10 days running", 0.20, 0.30)], idx, bonds_ok, R, B)
    runs["Buy & hold 100% (capped)"] = ho.sim(pd.Series(1.0, index=idx), idx, pd.Series(True, index=idx), R, B)

    print(f"=== Walk-forward: each January, pick the buy/cut lines (island Sharpe on all data so far), trade that year. Out-of-sample {FIRST_OOS_YEAR}-now ===")
    rows = {}
    for name, (r, to, ex) in runs.items():
        row = {}
        for pname, period in [(f"OOS {FIRST_OOS_YEAR}-now", OOS), ("2009-2020", (OOS[0], "2020-12-31")), ("2021-now", ct.CHECK)]:
            s = v5.stats_row(r, to, ex, rf, period)
            row[f"Sharpe {pname}"] = s["Sharpe"]
        s = v5.stats_row(r, to, ex, rf, OOS)
        row["CAGR"] = s["CAGR"]
        row["MaxDD"] = s["MaxDD"]
        row["Avg exp"] = s["Avg exposure"]
        row["Turnover/yr"] = s["Turnover/yr"]
        for y in ("2020", "2022"):
            row[y] = (1 + v3.window(r, (f"{y}-01-01", f"{y}-12-31"))).prod() - 1
        rows[name] = row
    print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x:.3f}"))

    print("\n=== Lines picked each year (buy line / cut line) ===")
    tbl = pd.DataFrame({name[:2] if not name.startswith("META") else "META":
                        {y: (f"{k[0][:2]} " if name.startswith("META") else "") + f"{k[1]:.0%}/{k[2]:.0%}" for y, k in pmap.items()}
                        for name, pmap in picks.items()})
    print(tbl.to_string())

    print(f"\nBlock bootstrap of the Sharpe difference, OOS {FIRST_OOS_YEAR}-now ({v3.N_BOOT} paths, {v3.BLOCK}-day blocks):")
    ex_ = lambda r: r - rf.reindex(r.index)
    bh = runs["Buy & hold 100% (capped)"][0]
    for name in [n for n in runs if n.startswith("WF")]:
        v3.print_bootstrap(f"{name} minus buy & hold", v3.window(ex_(runs[name][0]), OOS), v3.window(ex_(bh), OOS))

    curves = pd.DataFrame({k: v[0] for k, v in runs.items()}).loc[OOS[0]:]
    eq = (100000 * (1 + curves).cumprod()).resample("M").last()
    eq.index = eq.index.strftime("%Y-%m-%d")
    eq.round(0).to_csv(os.path.join(v3.OUT_DIR, "walkforward_select_equity_monthly.csv"))


if __name__ == "__main__":
    main()
