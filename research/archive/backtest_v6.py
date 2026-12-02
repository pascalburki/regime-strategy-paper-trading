import argparse
import itertools
import math
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v3 as v3
import backtest_v5 as v5

warnings.filterwarnings("ignore")

TIERS = [
    ["SPY", "QQQ", "GLD", "TLT", "XOM"],
    ["EFA", "EEM", "VNQ", "DBC", "IEF"],
    ["IWM", "EWJ", "LQD", "TIP", "XLE"],
    ["HYG", "SLV", "DBA", "UUP", "XLV"],
]
UNIVERSES = {5 * (i + 1): sum(TIERS[:i + 1], []) for i in range(len(TIERS))}
ALL = UNIVERSES[20]
CASH = "BIL"
TBILL = "^IRX"
BOND = "TLT"
START = "2008-02-01"
SELECT = (START, "2020-12-31")
YEAR_2022 = ("2022-01-01", "2022-12-31")
CHECK = ("2021-01-01", None)
FREQS = ("monthly", "weekly")
LOOKBACKS = (3, 6, 12)
TOPS = {"top half": 1 / 2, "top third": 1 / 3}
ALARMS = {"off": 1.0, "halve": 0.5}
HMM_FEATURES = ["ret", "vol", "corr"]
MONTH = 21
VOL_WINDOW = 20
BAND_PCT = 0.03
BORROW_SPREAD = 0.015
OUT = v3.OUT_DIR
HMM_FILE = os.path.join(OUT, "v6_hmm.csv")


def load_data():
    import data_store
    px = data_store.prices(ALL + [CASH, TBILL], start=v3.DATA_START)
    px = px.dropna(subset=["SPY"]).ffill()
    tbill = (px[TBILL] / 100 / 252).shift(1)
    rets = px[ALL] / px[ALL].shift(1) - 1
    rets[CASH] = (px[CASH] / px[CASH].shift(1) - 1).fillna(tbill)
    first = {a: px[a].first_valid_index() for a in ALL}
    return px[ALL], rets.iloc[1:], tbill.iloc[1:].ffill().bfill(), first


def hmm_flags(px, reuse):
    if reuse and os.path.isfile(HMM_FILE):
        print(f"Reusing HMM stress flags from {HMM_FILE}")
        wide = pd.read_csv(HMM_FILE, index_col=0, parse_dates=True)
    else:
        jobs = []
        for n, universe in UNIVERSES.items():
            feats = v5.build_features(px, universe)
            jobs += [(a, str(n), feats[a][HMM_FEATURES]) for a in universe]
        t0 = time.time()
        with Pool(os.cpu_count() or 4) as pool:
            results = pool.map(v5.hmm_stress, jobs)
        print(f"Fitted {len(jobs)} walk-forward HMM series (one per asset per universe; the correlation feature "
              f"depends on the universe) in {time.time() - t0:.0f}s")
        wide = pd.DataFrame({f"{n}|{a}": s for a, n, s in results})
        os.makedirs(OUT, exist_ok=True)
        wide.to_csv(HMM_FILE)
    return {n: (pd.DataFrame({a: wide[f"{n}|{a}"] for a in u}).fillna(0) > 0.5) for n, u in UNIVERSES.items()}


def rebalance_dates(index, freq):
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period("M" if freq == "monthly" else "W")).max().values)


def momentum_weights(px, rets, universe, freq, lookback, top):
    p = px[universe]
    mom = p / p.shift(lookback * MONTH) - 1
    vol = rets[universe].rolling(VOL_WINDOW).std()
    rows = {}
    for d in rebalance_dates(rets.index, freq):
        m, v = mom.loc[d], vol.loc[d]
        ok = m.notna() & v.notna() & (v > 0)
        if ok.sum() == 0:
            continue
        k = math.ceil(TOPS[top] * ok.sum())
        held = m[ok].sort_values(ascending=False).index[:k]
        inv = 1.0 / v[held]
        rows[d] = (inv / inv.sum()).reindex(universe).fillna(0.0)
    return pd.DataFrame(rows).T.reindex(rets.index).ffill().fillna(0.0)


class Lab:
    def __init__(self, px, rets, tbill, reuse):
        self.px, self.rets = px, rets
        self.idx = rets.loc[START:].index
        self.rf = rets[CASH]
        self.borrow = (tbill + BORROW_SPREAD / 252).reindex(self.idx).to_numpy()
        self.stress = hmm_flags(px, reuse)
        corr = rets["SPY"].rolling(v3.CORR_WINDOW).corr(rets[BOND])
        self.bonds_neg = (corr < 0).reindex(self.idx).fillna(False)
        self.base_cache = {}
        self.cache = {}

    def run(self, n, freq, lookback, top, alarm, stock_cap=False):
        key = (n, freq, lookback, top, alarm, stock_cap)
        if key in self.cache:
            return self.cache[key]
        universe = UNIVERSES[n]
        bkey = (n, freq, lookback, top)
        if bkey not in self.base_cache:
            self.base_cache[bkey] = momentum_weights(self.px, self.rets, universe, freq, lookback, top).reindex(self.idx)
        W = self.base_cache[bkey].copy()
        stress = self.stress[n].reindex(self.idx).fillna(False)
        if ALARMS[alarm] < 1.0:
            W = W.where(~stress, W * ALARMS[alarm])
        W[BOND] = W[BOND].where(self.bonds_neg & ~stress[BOND], 0.0)
        if stock_cap:
            W = pd.DataFrame(v5.cap_stocks(W.to_numpy(), universe), index=W.index, columns=W.columns)
        R = self.rets.reindex(self.idx)[universe + [CASH]].fillna(0.0).to_numpy()
        band = BAND_PCT / math.ceil(TOPS[top] * n)
        r, to, ex = v5.simulate(W.to_numpy(), R, self.borrow, band)
        d = self.idx[1:]
        self.cache[key] = (pd.Series(r, d), pd.Series(to, d), pd.Series(ex, d))
        return self.cache[key]

    def sharpe(self, key, period):
        return v3.stats(v3.window(self.run(*key)[0], period), self.rf)["Sharpe"]

    def benchmarks(self, n, exposure):
        universe = UNIVERSES[n]
        d = self.idx[1:]
        R = self.rets.reindex(self.idx)[universe]
        bh = R.loc[d].mean(axis=1)
        avail = R.notna()
        W = avail.div(avail.sum(axis=1), axis=0).fillna(0.0) * exposure
        Rm = self.rets.reindex(self.idx)[universe + [CASH]].fillna(0.0).to_numpy()
        r, to, ex = v5.simulate(W.to_numpy(), Rm, self.borrow, 0.0)
        return bh, (pd.Series(r, d), pd.Series(to, d), pd.Series(ex, d))


def grid_keys():
    return list(itertools.product(FREQS, LOOKBACKS, TOPS, ALARMS))


def neighbours(cell):
    freq, lb, top, alarm = cell
    out = []
    i = LOOKBACKS.index(lb)
    for j in (i - 1, i + 1):
        if 0 <= j < len(LOOKBACKS):
            out.append((freq, LOOKBACKS[j], top, alarm))
    out.append(([f for f in FREQS if f != freq][0], lb, top, alarm))
    out.append((freq, lb, [t for t in TOPS if t != top][0], alarm))
    out.append((freq, lb, top, [a for a in ALARMS if a != alarm][0]))
    return out


def choose(lab, n):
    sharpe = {c: lab.sharpe((n, *c), SELECT) for c in grid_keys()}
    score = {c: np.mean([sharpe[c]] + [sharpe[x] for x in neighbours(c)]) for c in grid_keys()}
    best = max(score, key=score.get)

    def table(values):
        t = pd.DataFrame(index=pd.MultiIndex.from_product([FREQS, list(TOPS)], names=["rebalance", "hold"]),
                         columns=pd.MultiIndex.from_product([list(ALARMS), [f"{lb}m" for lb in LOOKBACKS]],
                                                            names=["HMM alarm", "lookback"]), dtype=float)
        for (freq, lb, top, alarm), val in values.items():
            t.loc[(freq, top), (alarm, f"{lb}m")] = val
        return t

    print(f"\n=== {n} assets: Sharpe 2008-2020 (excess over T-bills) ===")
    print(table(sharpe).to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"Island score (cell averaged with its {len(neighbours(best))} neighbours):")
    print(table(score).to_string(float_format=lambda x: f"{x:.3f}"))
    raw_best = max(sharpe, key=sharpe.get)
    print(f"-> chosen: {describe(best)}  (Sharpe {sharpe[best]:.3f}, island {score[best]:.3f}); "
          f"single best cell was {describe(raw_best)} at {sharpe[raw_best]:.3f}")
    return best, sharpe, score


def describe(cell):
    freq, lb, top, alarm = cell
    return f"{freq}, {lb}m lookback, {top}, alarm {alarm}"


def report(lab, n, cell):
    r, to, ex = lab.run(n, *cell)
    exposure = v3.window(ex, SELECT).mean()
    bh, mix = lab.benchmarks(n, exposure)
    print("\n" + "=" * 110)
    print(f"{n} ASSETS - chosen: {describe(cell)}; average invested share 2008-2020 {exposure:.1%} "
          f"(fixed mix = {exposure:.1%} EW + {1 - exposure:.1%} BIL)")
    print("=" * 110)
    rows = []
    for pname, period in [("2008-2020", SELECT), ("2022", YEAR_2022),
                          ("2021-now (already seen, weaker evidence)", CHECK)]:
        table = {"Momentum": v5.stats_row(r, to, ex, lab.rf, period),
                 f"Fixed mix {exposure:.0%} EW + BIL": v5.stats_row(*mix, lab.rf, period),
                 f"EW buy & hold ({n})": v5.stats_row(bh, None, None, lab.rf, period)}
        print(f"--- {pname} ---")
        print(pd.DataFrame(table).T.to_string(float_format=lambda x: f"{x:,.3f}"))
        for name, s in table.items():
            rows.append({"universe": n, "period": pname.split(" ")[0], "series": name.split(" (")[0].split(" 0")[0], **s})
    rf = lab.rf.reindex(r.index)
    for pname, period in [("2008-2020", SELECT), ("2021-now", CHECK)]:
        v3.print_bootstrap(f"Momentum minus EW buy & hold, {pname}", v3.window(r - rf, period), v3.window(bh - rf, period))
    return rows, r, bh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-hmm", action="store_true")
    args = ap.parse_args()
    pd.options.display.width = 220

    px, rets, tbill, first = load_data()
    late = {a: d for a, d in first.items() if d > pd.Timestamp("2007-01-10")}
    print(f"Data {rets.index[0].date()} to {rets.index[-1].date()}. All 20 ETFs have data from 2007; "
          f"late starters: " + ", ".join(f"{a} ({d.date()})" for a, d in late.items())
          + ". Each asset is only ranked once it has enough history, so no look-ahead.")

    lab = Lab(px, rets, tbill, args.reuse_hmm)
    chosen, all_rows, daily = {}, [], {}
    for n in UNIVERSES:
        chosen[n], _, _ = choose(lab, n)
    print(f"\nStrategies tested: {len(lab.cache)} momentum variants ({len(UNIVERSES)} universes x {len(grid_keys())} cells: "
          f"{len(FREQS)} rebalance x {len(LOOKBACKS)} lookbacks x {len(TOPS)} hold sizes x {len(ALARMS)} alarm settings)")
    for n, cell in chosen.items():
        rows, r, bh = report(lab, n, cell)
        all_rows += rows
        daily[f"momentum_{n}"] = r
        daily[f"buy_hold_{n}"] = bh
    pd.DataFrame(all_rows).to_csv(os.path.join(OUT, "v6_summary.csv"), index=False)
    pd.DataFrame(daily).to_csv(os.path.join(OUT, "v6_daily_returns.csv"))

    print("\n=== Summary: Sharpe over T-bills ===")
    s = pd.DataFrame(all_rows)
    print(s.pivot_table(index=["universe", "series"], columns="period", values="Sharpe", sort=False)
          [["2008-2020", "2022", "2021-now"]].to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
