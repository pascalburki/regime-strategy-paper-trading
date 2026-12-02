import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v3 as v3
import backtest_v4 as v4
import backtest_v5 as v5
import regime_window_test as rw
import contrarian_test as ct

warnings.filterwarnings("ignore")

CACHE = os.path.join(v3.OUT_DIR, "inverse_hmm_signals.csv")
RULES = ["labels 0.5/1.0/1.5", "labels 1.0/1.0/1.5", "rank 0.5-1.5", "rank 1.0-1.5"]
RANK_WINDOW = 252


def hmm_signals(feats):
    fvol, fret, labels = {}, {}, {}
    current = ct.WALKFORWARD_START
    while current < feats.index[-1]:
        nxt = current + pd.DateOffset(months=1)
        train = feats.loc[:current]
        test = feats.loc[current:nxt]
        if len(test) == 0:
            current = nxt
            continue
        m = rw.live_model()
        m.fit(train)
        hist = feats.loc[:test.index[-1]]
        p = v4.filtered_probs(m, hist.to_numpy())
        n_before = int((hist.index < test.index[0]).sum())
        tomorrow = p[-len(test):] @ m.transmat_
        for d, v, r in zip(test.index, tomorrow @ m.means_[:, 1] * np.sqrt(252), tomorrow @ m.means_[:, 0] * 252):
            fvol.setdefault(d, v)
            fret.setdefault(d, r)
        prior = p[n_before - 1] @ m.transmat_
        m.startprob_ = prior / prior.sum()
        X = test.to_numpy()
        for i, d in enumerate(test.index):
            if d not in labels:
                labels[d] = int(m.predict(X[:i + 1])[-1])
        current = nxt
    return pd.DataFrame({"fvol": pd.Series(fvol), "fret": pd.Series(fret), "label": pd.Series(labels)}).sort_index()


def rule_exposure(rule, sig):
    if rule.startswith("labels"):
        lo, mid, hi = (float(x) for x in rule.split()[1].split("/"))
        return sig["label"].map({0: lo, 1: mid, 2: hi})
    rank = sig["fret"].rolling(RANK_WINDOW, min_periods=60).rank(pct=True).fillna(0.5)
    lo = 0.5 if rule == "rank 0.5-1.5" else 1.0
    return 1.5 - (1.5 - lo) * rank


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

    if "--reuse-hmm" in sys.argv and os.path.exists(CACHE):
        sig = pd.read_csv(CACHE, index_col=0, parse_dates=True)
    else:
        print("Fitting the live-style HMM monthly from 2007 (trained on SPY since 1993)...")
        sig = hmm_signals(ct.spy_features())
        sig.to_csv(CACHE)
    sig = sig.reindex(idx).ffill()
    sig["label"] = sig["label"].fillna(1).astype(int)

    logr = np.log(spy / spy.shift(1))
    fwd_ret = (logr.rolling(20).sum().shift(-20) * 252 / 20).reindex(idx)
    fwd_vol = (logr.rolling(20).std().shift(-20) * np.sqrt(252)).reindex(idx)
    trailing = (logr.rolling(20).std() * np.sqrt(252)).reindex(idx)
    ok = fwd_ret.notna()
    print("\n=== What the HMM forecasts are worth (2007-now, next 20 trading days) ===")
    print(f"return forecast vs realized return:  {sig['fret'][ok].corr(fwd_ret[ok]):+.3f}  "
          f"(rank corr {sig['fret'][ok].corr(fwd_ret[ok], method='spearman'):+.3f})")
    print(f"vol forecast vs realized vol:        {sig['fvol'][ok].corr(fwd_vol[ok]):+.3f}")
    print(f"today's 20d vol vs realized vol:     {trailing[ok].corr(fwd_vol[ok]):+.3f}")
    print(f"HMM vol forecast vs today's 20d vol: {sig['fvol'].corr(trailing):+.3f}")
    print(f"return forecast vs vol forecast:     {sig['fret'].corr(sig['fvol']):+.3f}")
    q = pd.qcut(sig["fret"][ok], 5, labels=["Q1 most negative", "Q2", "Q3", "Q4", "Q5 most positive"])
    print("\nNext-20-day SPY return (annualized) by HMM return-forecast quintile:")
    print(fwd_ret[ok].groupby(q).agg(["mean", "count"]).to_string(float_format=lambda x: f"{x:.3f}"))

    runs = {}
    for rule, (gname, thr, cap) in itertools.product(RULES, ct.GUARDS):
        e = rule_exposure(rule, sig)
        if thr is not None:
            e = e.where(sig["fvol"] <= thr, np.minimum(e, cap))
        runs[(rule, gname)] = ct.simulate_exposure(e, idx, bonds_ok, R, B)

    gnames = [g[0] for g in ct.GUARDS]
    sharpe = {k: v3.stats(v3.window(s[0], ct.SELECT), rf)["Sharpe"] for k, s in runs.items()}
    grid = pd.DataFrame(index=RULES, columns=gnames, dtype=float)
    for (rule, g), v in sharpe.items():
        grid.loc[rule, g] = v

    def neighbours(k):
        j = gnames.index(k[1])
        return [(k[0], gnames[j + dj]) for dj in (-1, 1) if 0 <= j + dj < len(gnames)]

    score = {k: np.mean([sharpe[k]] + [sharpe[n] for n in neighbours(k)]) for k in sharpe}
    best = max(score, key=score.get)
    print("\n=== Sharpe 2007-2020 (over T-bills); rows = inverted rule, columns = HMM vol guard ===")
    print(grid.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"-> chosen (island along the guard axis): {best[0]}, {best[1]} (Sharpe {sharpe[best]:.3f}, island {score[best]:.3f})")

    chosen = runs[best]
    dd = (spy / spy.rolling(ct.HIGH_WINDOW, min_periods=20).max() - 1).reindex(idx)
    e_con = ct.base_exposure(dd, "ramp to -10%")
    e_con = e_con.where(sig["fvol"] <= 0.30, np.minimum(e_con, 0.5))
    contrarian = ct.simulate_exposure(e_con, idx, bonds_ok, R, B)
    original = ct.simulate_exposure(sig["label"].map(ct.HMM_MAP), idx, bonds_ok, R, B)
    avg_exp = v3.window(chosen[2], ct.SELECT).mean()
    lev = ct.simulate_exposure(pd.Series(avg_exp, index=idx), idx, pd.Series(True, index=idx), R, B)
    bh = rets.loc[idx[1:], ct.ASSETS].mean(axis=1)
    table_runs = {f"Inverted: {best[0]}, {best[1]}": chosen,
                  f"Inverted: {best[0]}, no guard": runs[(best[0], "none")],
                  "Original HMM 1.5/1.0/0.5 + carry": original,
                  "Contrarian ramp -10%, guard 0.5>30%": contrarian,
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
    for other in ["Buy & hold 100%", "Original HMM 1.5/1.0/0.5 + carry", "Contrarian ramp -10%, guard 0.5>30%"]:
        for pname, period in [("2007-2020", ct.SELECT), ("2021-now", ct.CHECK)]:
            v3.print_bootstrap(f"inverted minus {other}, {pname}", v3.window(ex(chosen[0]), period),
                               v3.window(ex(table_runs[other][0]), period))

    print(f"\nCorrelation of daily exposure, inverted vs contrarian: {chosen[2].corr(contrarian[2]):+.3f}")
    curves = pd.DataFrame({k: v[0] for k, v in table_runs.items()})
    eq = (100000 * (1 + curves).cumprod()).resample("M").last()
    eq.index = eq.index.strftime("%Y-%m-%d")
    eq.round(0).to_csv(os.path.join(v3.OUT_DIR, "inverse_equity_monthly.csv"))


if __name__ == "__main__":
    main()
