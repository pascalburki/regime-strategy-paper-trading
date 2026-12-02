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
import inverse_forecast_test as inv

warnings.filterwarnings("ignore")

LOWS = [0.15, 0.20, 0.25]
HIGHS = [0.30, 0.35, 0.40]
CAP_MODE = "nav" if "--cap-nav" in sys.argv else ("gross" if "--cap" in sys.argv else None)
SUFFIX = {None: "", "gross": "_cap_gross", "nav": "_cap_nav"}[CAP_MODE]


def cap_stock(W, cols, cap=v5.STOCK_CAP):
    W = np.array(W, dtype=float, copy=True)
    other = [k for k in range(W.shape[1]) if cols[k] not in v5.STOCKS]
    for j in [cols.index(s) for s in v5.STOCKS if s in cols]:
        base = np.abs(W).sum(axis=1) if CAP_MODE == "gross" else np.ones(len(W))
        excess = np.clip(W[:, j] - cap * base, 0.0, None)
        W[:, j] -= excess
        held = np.clip(W[:, other], 0.0, None)
        total = held.sum(axis=1)
        share = np.divide(held, total[:, None], out=np.zeros_like(held), where=total[:, None] > 0)
        W[:, other] += share * excess[:, None]
    return W


def sim(e, idx, bonds_ok, R, B):
    if CAP_MODE is None:
        return ct.simulate_exposure(e, idx, bonds_ok, R, B)
    W = pd.DataFrame({a: e / len(ct.ASSETS) for a in ct.ASSETS}, index=idx)
    W.loc[~bonds_ok, "TLT"] = 0.0
    r, to, ex = v5.simulate(cap_stock(W.to_numpy(), ct.ASSETS), R, B, ct.BAND)
    d = idx[1:]
    return pd.Series(r, d), pd.Series(to, d), pd.Series(ex, d)


def band_exposure(fvol, lo, hi):
    return pd.Series(np.where(fvol > hi, 0.5, np.where(fvol >= lo, 1.5, 1.0)), index=fvol.index)


def main():
    pd.options.display.width = 230
    px, rets, tbill = v5.load_data()
    rf = rets[ct.CASH]
    idx = rets.loc[ct.START:].index
    spy = px["SPY"]
    corr = rets["SPY"].rolling(v3.CORR_WINDOW).corr(rets["TLT"])
    bonds_ok = (corr < 0).reindex(idx).fillna(False)
    R = rets.reindex(idx)[ct.ASSETS + [ct.CASH]].fillna(0.0).to_numpy()
    B = (tbill + v5.BORROW_SPREAD / 252).reindex(idx).ffill().to_numpy()

    sig = pd.read_csv(inv.CACHE, index_col=0, parse_dates=True).reindex(idx).ffill()
    sig["label"] = sig["label"].fillna(1).astype(int)
    fvol = sig["fvol"]

    runs = {(lo, hi): sim(band_exposure(fvol, lo, hi), idx, bonds_ok, R, B)
            for lo, hi in itertools.product(LOWS, HIGHS)}
    sharpe = {k: v3.stats(v3.window(s[0], ct.SELECT), rf)["Sharpe"] for k, s in runs.items()}
    grid = pd.DataFrame(index=[f"1.5x from {lo:.0%}" for lo in LOWS], columns=[f"0.5x above {hi:.0%}" for hi in HIGHS], dtype=float)
    for (lo, hi), v in sharpe.items():
        grid.loc[f"1.5x from {lo:.0%}", f"0.5x above {hi:.0%}"] = v

    def neighbours(k):
        i, j = LOWS.index(k[0]), HIGHS.index(k[1])
        return [(LOWS[i + a], HIGHS[j + b]) for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= i + a < len(LOWS) and 0 <= j + b < len(HIGHS)]

    score = {k: np.mean([sharpe[k]] + [sharpe[n] for n in neighbours(k)]) for k in sharpe}
    best = max(score, key=score.get)
    print("=== HMM vol-forecast bands: 1.0x below the low line, 1.5x between, 0.5x above the high line ===")
    print("Sharpe 2007-2020 (over T-bills):")
    print(grid.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"-> chosen by island: 1.5x from {best[0]:.0%}, 0.5x above {best[1]:.0%} "
          f"(Sharpe {sharpe[best]:.3f}, island {score[best]:.3f})")
    for lo, hi in [best]:
        e = band_exposure(fvol, lo, hi)
        print(f"Share of days: 1.0x {(e == 1.0).mean():.1%}, 1.5x {(e == 1.5).mean():.1%}, 0.5x {(e == 0.5).mean():.1%}")

    e_lab = sig["label"].map({0: 1.0, 1: 1.0, 2: 1.5})
    e_lab = e_lab.where(fvol <= 0.30, np.minimum(e_lab, 0.5))
    labels_run = sim(e_lab, idx, bonds_ok, R, B)
    bands_run = runs[best]

    dd = (spy / spy.rolling(ct.HIGH_WINDOW, min_periods=20).max() - 1).reindex(idx)
    e_con = ct.base_exposure(dd, "ramp to -10%")
    e_con = e_con.where(fvol <= 0.30, np.minimum(e_con, 0.5))
    contrarian = sim(e_con, idx, bonds_ok, R, B)
    original = sim(sig["label"].map(ct.HMM_MAP), idx, bonds_ok, R, B)
    avg_exp = v3.window(bands_run[2], ct.SELECT).mean()
    lev = sim(pd.Series(avg_exp, index=idx), idx, pd.Series(True, index=idx), R, B)
    if CAP_MODE is None:
        bh = rets.loc[idx[1:], ct.ASSETS].mean(axis=1)
    else:
        bh = sim(pd.Series(1.0, index=idx), idx, pd.Series(True, index=idx), R, B)[0]
        e_chk = band_exposure(fvol, *best)
        Wc = pd.DataFrame({a: e_chk / len(ct.ASSETS) for a in ct.ASSETS}, index=idx)
        Wc.loc[~bonds_ok, "TLT"] = 0.0
        Wc = pd.DataFrame(cap_stock(Wc.to_numpy(), ct.ASSETS), index=idx, columns=ct.ASSETS)
        print(f"\nCap mode: {CAP_MODE}. Chosen rule's target weights (share of equity), average / max:")
        print(pd.DataFrame({"avg": Wc.mean(), "max": Wc.max()}).T.to_string(float_format=lambda x: f"{x:.1%}"))

    table_runs = {f"HMM only: vol bands {best[0]:.0%}/{best[1]:.0%}": bands_run,
                  "HMM only: stress 1.5x, halve if vol>30%": labels_run,
                  "Contrarian (price ramp + HMM guard)": contrarian,
                  "Original HMM 1.5/1.0/0.5 + carry": original,
                  f"Buy & hold levered {avg_exp:.2f}x": lev,
                  "Buy & hold 100%": (bh, None, None)}
    for pname, period in ct.PERIODS:
        t = {}
        for name, (r, to, ex) in table_runs.items():
            s = v5.stats_row(r, to, ex, rf, period)
            s["Total"] = (1 + v3.window(r, period)).prod() - 1
            t[name] = s
        print(f"\n--- {pname} ---")
        print(pd.DataFrame(t).T.to_string(float_format=lambda x: f"{x:,.3f}"))

    print(f"\nBlock bootstrap of the Sharpe difference ({v3.N_BOOT} paths, {v3.BLOCK}-day blocks), over T-bills:")
    ex = lambda r: r - rf.reindex(r.index)
    for mine in list(table_runs)[:2]:
        for other in ["Buy & hold 100%", "Contrarian (price ramp + HMM guard)"]:
            for pname, period in [("2007-2020", ct.SELECT), ("2021-now", ct.CHECK)]:
                v3.print_bootstrap(f"{mine} minus {other}, {pname}", v3.window(ex(table_runs[mine][0]), period),
                                   v3.window(ex(table_runs[other][0]), period))

    print(f"\nCorrelation of daily exposure with the contrarian rule: bands {bands_run[2].corr(contrarian[2]):+.3f}, "
          f"labels {labels_run[2].corr(contrarian[2]):+.3f}")
    curves = pd.DataFrame({k: v[0] for k, v in table_runs.items()})
    eq = (100000 * (1 + curves).cumprod()).resample("M").last()
    eq.index = eq.index.strftime("%Y-%m-%d")
    eq.round(0).to_csv(os.path.join(v3.OUT_DIR, f"hmm_only_equity_monthly{SUFFIX}.csv"))


if __name__ == "__main__":
    main()
