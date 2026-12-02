import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v3 as v3
import backtest_v4 as v4

warnings.filterwarnings("ignore")

CORE = ["SPY", "QQQ", "GLD", "TLT", "XOM"]
EXTRA = ["EFA", "VNQ", "DBC", "LQD", "IEF"]
UNIVERSES = {"5 assets": CORE, "10 assets": CORE + EXTRA}
CASH = "BIL"
TBILL = "^IRX"
START = "2008-02-01"
SELECT = (START, "2020-12-31")
HALVES = [(START, "2014-12-31"), ("2015-01-01", "2020-12-31")]
CHECK = ("2021-01-01", None)
YEAR_2022 = ("2022-01-01", "2022-12-31")
VOL_WINDOW = 20
MONTH = 21
TREND_MONTHS = (3, 6, 9, 12)
TARGET_VOLS = (0.10, 0.125, 0.15, 0.175, 0.20)
ALARMS = {"cut 50%": 0.5, "cut to 0": 0.0}
FEATURE_SETS = {"vol": ["vol"], "vol+ret": ["ret", "vol"], "vol+ret+corr": ["ret", "vol", "corr"]}
MAX_ASSET_EXPOSURE = 1.5
MAX_TOTAL_EXPOSURE = 2.0
REENTRY_STEP = 0.25
BORROW_SPREAD = 0.015
COST_BPS = 5.0
BAND_PCT = 0.03
MIN_GAIN = 0.02
STOCKS = ("XOM",)
STOCK_CAP = 0.05
OUT = v3.OUT_DIR


def load_data():
    import data_store
    assets = CORE + EXTRA
    px = data_store.prices(assets + [CASH, TBILL], start=v3.DATA_START)
    px = px.dropna(subset=assets)
    tbill = (px[TBILL].ffill() / 100 / 252).shift(1)
    rets = px[assets] / px[assets].shift(1) - 1
    rets[CASH] = (px[CASH] / px[CASH].shift(1) - 1).fillna(tbill)
    return px[assets], rets.iloc[1:], tbill.iloc[1:].ffill().bfill()


def build_features(px, universe):
    logret = np.log(px[universe] / px[universe].shift(1))
    feats = {}
    for a in universe:
        others = [b for b in universe if b != a]
        corr = pd.concat([logret[a].rolling(VOL_WINDOW).corr(logret[b]) for b in others], axis=1).mean(axis=1)
        feats[a] = pd.DataFrame({
            "ret": logret[a].rolling(VOL_WINDOW).sum(),
            "vol": logret[a].rolling(VOL_WINDOW).std(),
            "corr": corr,
        }).dropna()
    return feats


def hmm_stress(job):
    asset, feat_name, F = job
    vol_idx = list(F.columns).index("vol")
    stress = pd.Series(np.nan, index=F.index)
    months = pd.date_range(F.index[0], F.index[-1], freq="MS")
    model = mu = sd = None
    for start in months:
        train = F.loc[F.index < start]
        if len(train) < v3.MIN_TRAIN_DAYS:
            continue
        end = start + pd.offsets.MonthBegin(1)
        test_mask = (F.index >= start) & (F.index < end)
        n_test = int(test_mask.sum())
        if n_test == 0:
            continue
        new_mu, new_sd = train.mean(), train.std()
        new_model = v3.fit_best(((train - new_mu) / new_sd).to_numpy())
        if new_model is not None:
            model, mu, sd = new_model, new_mu, new_sd
        if model is None:
            continue
        hist = F.loc[F.index < end]
        p = v4.filtered_probs(model, ((hist - mu) / sd).to_numpy())[-n_test:]
        stress_state = int(np.argmax(model.means_[:, vol_idx]))
        stress[test_mask] = (p.argmax(axis=1) == stress_state).astype(float)
    return asset, feat_name, stress


def hmm_signals(px, universe_name, reuse):
    universe = UNIVERSES[universe_name]
    path = os.path.join(OUT, f"v5_hmm_{universe_name.replace(' ', '')}.csv")
    if reuse and os.path.isfile(path):
        print(f"Reusing HMM stress flags from {path}")
        wide = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        feats = build_features(px, universe)
        jobs = [(a, fname, feats[a][cols]) for fname, cols in FEATURE_SETS.items() for a in universe]
        t0 = time.time()
        with Pool(min(len(jobs), os.cpu_count() or 4)) as pool:
            results = pool.map(hmm_stress, jobs)
        print(f"Fitted {len(jobs)} walk-forward HMM series ({len(universe)} assets x {len(FEATURE_SETS)} feature sets) "
              f"in {time.time() - t0:.0f}s")
        wide = pd.DataFrame({f"{fname}|{a}": s for a, fname, s in results})
        wide.to_csv(path)
    return {fname: (pd.DataFrame({a: wide[f"{fname}|{a}"] for a in universe}).fillna(0) > 0.5) for fname in FEATURE_SETS}


def signals(px, rets, universe_name, idx):
    universe = UNIVERSES[universe_name]
    r = rets[universe]
    cov = np.full((len(r), len(universe), len(universe)), np.nan)
    vals = r.to_numpy()
    for t in range(VOL_WINDOW - 1, len(r)):
        cov[t] = np.cov(vals[t - VOL_WINDOW + 1:t + 1].T)
    pos = r.index.get_indexer(idx)
    return {
        "universe": universe,
        "vol": (r.rolling(VOL_WINDOW).std() * np.sqrt(252)).reindex(idx),
        "trend": {m: (px[universe] / px[universe].shift(m * MONTH) - 1 > 0).reindex(idx) for m in TREND_MONTHS},
        "cov": cov[pos],
        "bonds_neg": (r["SPY"].rolling(v3.CORR_WINDOW).corr(r[v3.BOND]) < 0).reindex(idx).fillna(False),
        "hmm": None,
    }


def target_weights(cfg, sig, idx):
    universe = sig["universe"]
    n = len(universe)
    if cfg["sizing"] == "equal":
        base = pd.DataFrame(1.0 / n, index=idx, columns=universe)
    else:
        inv = 1.0 / sig["vol"]
        base = inv.div(inv.sum(axis=1), axis=0)
    if cfg["trend"]:
        base = base.where(sig["trend"][cfg["trend"]], 0.0)
    if cfg["alarm"] is not None:
        stress = sig["hmm"][cfg["features"]].reindex(idx).fillna(False)
        base = base.where(~stress, base * cfg["alarm"])
    if cfg.get("bond_rule"):
        tlt_stress = sig["hmm"]["vol+ret+corr"][v3.BOND].reindex(idx).fillna(False)
        base[v3.BOND] = base[v3.BOND].where(sig["bonds_neg"] & ~tlt_stress, 0.0)
    W = base.fillna(0.0).to_numpy()
    if cfg["target"]:
        pvol = np.sqrt(np.maximum(np.einsum("ti,tij,tj->t", W, sig["cov"], W), 0) * 252)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(pvol > 0, cfg["target"] / pvol, MAX_ASSET_EXPOSURE)
        s = np.minimum(s, MAX_ASSET_EXPOSURE)
        total = s * W.sum(axis=1)
        s = np.where(total > MAX_TOTAL_EXPOSURE, MAX_TOTAL_EXPOSURE / np.maximum(W.sum(axis=1), 1e-12), s)
        T = W * s[:, None]
        out = np.zeros_like(T)
        prev = np.zeros(n)
        for i in range(len(T)):
            prev = np.where(T[i] > prev, prev + REENTRY_STEP * (T[i] - prev), T[i])
            out[i] = prev
        W = out
    if cfg.get("stock_cap"):
        W = cap_stocks(W, universe)
    return W


def cap_stocks(W, cols, cap=STOCK_CAP):
    W = np.array(W, dtype=float, copy=True)
    stock_idx = [cols.index(s) for s in STOCKS if s in cols]
    other_idx = [k for k in range(W.shape[1]) if k not in stock_idx]
    for j in stock_idx:
        gross = np.abs(W).sum(axis=1)
        excess = np.clip(W[:, j] - cap * gross, 0.0, None)
        W[:, j] -= excess
        held = np.clip(W[:, other_idx], 0.0, None)
        total = held.sum(axis=1)
        share = np.divide(held, total[:, None], out=np.zeros_like(held), where=total[:, None] > 0)
        W[:, other_idx] += share * excess[:, None]
    return W


def simulate(W, R, B, band):
    n = W.shape[1]
    h = np.zeros(n + 1)
    h[-1] = 1.0
    T = len(W)
    out = np.zeros(T)
    turnover = np.zeros(T)
    exposure = np.zeros(T)
    for i in range(T):
        if i > 0:
            exposure[i] = h[:-1].sum()
            r = R[i].copy()
            if h[-1] < 0:
                r[-1] = B[i]
            gross = h @ r
            h = h * (1 + r) / (1 + gross)
            out[i] = gross
        new = h.copy()
        trade = np.abs(W[i] - h[:-1]) > band
        new[:-1][trade] = W[i][trade]
        new[-1] = 1.0 - new[:-1].sum()
        turnover[i] = np.abs(new[:-1] - h[:-1]).sum() + abs(max(new[-1], 0.0) - max(h[-1], 0.0))
        out[i] -= turnover[i] * COST_BPS / 1e4
        h = new
    return out[1:], turnover[1:], exposure[1:]


class Lab:
    def __init__(self, px, rets, tbill, reuse):
        self.px, self.rets, self.reuse = px, rets, reuse
        self.idx = rets.loc[START:].index
        self.rf = rets[CASH]
        self.borrow = (tbill + BORROW_SPREAD / 252).reindex(self.idx).to_numpy()
        self.sig = {}
        self.cache = {}

    def get_sig(self, universe_name, need_hmm=False):
        if universe_name not in self.sig:
            self.sig[universe_name] = signals(self.px, self.rets, universe_name, self.idx)
        s = self.sig[universe_name]
        if need_hmm and s["hmm"] is None:
            s["hmm"] = hmm_signals(self.px, universe_name, self.reuse)
        return s

    def run(self, cfg):
        key = tuple(sorted(cfg.items()))
        if key not in self.cache:
            sig = self.get_sig(cfg["universe"], cfg["alarm"] is not None or bool(cfg.get("bond_rule")))
            W = target_weights(cfg, sig, self.idx)
            R = self.rets.reindex(self.idx)[sig["universe"] + [CASH]].to_numpy()
            r, to, ex = simulate(W, R, self.borrow, BAND_PCT / len(sig["universe"]))
            d = self.idx[1:]
            self.cache[key] = (pd.Series(r, d), pd.Series(to, d), pd.Series(ex, d))
        return self.cache[key]

    def sharpe(self, cfg, period):
        return v3.stats(v3.window(self.run(cfg)[0], period), self.rf)["Sharpe"]


def layer_definitions():
    return [
        dict(name="1. Assets", shape=(1, 2), cells=[("5 assets", dict(universe="5 assets"), (0, 0)),
                                                       ("10 assets", dict(universe="10 assets"), (0, 1))],
             baseline="5 assets", neighbours={}),
        dict(name="2. Sizing", shape=(1, 2), cells=[("equal weight", dict(sizing="equal"), (0, 0)),
                                                      ("inverse vol", dict(sizing="inverse_vol"), (0, 1))],
             baseline="equal weight", neighbours={}),
        dict(name="3. Trend filter", shape=(1, 5),
             cells=[("off", dict(trend=0), (0, 0))] + [(f"{m}m", dict(trend=m), (0, i + 1)) for i, m in enumerate(TREND_MONTHS)],
             baseline="off",
             neighbours={f"{m}m": [f"{TREND_MONTHS[j]}m" for j in (i - 1, i + 1) if 0 <= j < len(TREND_MONTHS)]
                         for i, m in enumerate(TREND_MONTHS)}),
        dict(name="4. Portfolio vol target", shape=(1, 6),
             cells=[("off", dict(target=None), (0, 0))] + [(f"{tv:.1%}", dict(target=tv), (0, i + 1)) for i, tv in enumerate(TARGET_VOLS)],
             baseline="off",
             neighbours={f"{tv:.1%}": [f"{TARGET_VOLS[j]:.1%}" for j in (i - 1, i + 1) if 0 <= j < len(TARGET_VOLS)]
                         for i, tv in enumerate(TARGET_VOLS)}),
        dict(name="5. HMM crash alarm", shape=(3, 3), hmm=True,
             cells=[("off", dict(alarm=None, features=None), (0, 0))] +
                   [(f"{al} / {fn}", dict(alarm=ALARMS[al], features=fn), (r + 1, c))
                    for r, al in enumerate(ALARMS) for c, fn in enumerate(FEATURE_SETS)],
             baseline="off", neighbours=None),
    ]


def hmm_neighbours():
    alarms, feats = list(ALARMS), list(FEATURE_SETS)
    nb = {}
    for r, al in enumerate(alarms):
        for c, fn in enumerate(feats):
            nb[f"{al} / {fn}"] = [f"{alarms[rr]} / {feats[cc]}" for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                                  if 0 <= rr < len(alarms) and 0 <= cc < len(feats)]
    return nb


def run_layers(lab):
    cfg = dict(universe="5 assets", sizing="equal", trend=0, target=None, alarm=None, features=None)
    decisions = []
    for layer in layer_definitions():
        if layer["neighbours"] is None:
            layer["neighbours"] = hmm_neighbours()
        rows = {}
        for label, change, pos in layer["cells"]:
            c = {**cfg, **change}
            rows[label] = {"pos": pos, "cfg": c, "Sharpe": lab.sharpe(c, SELECT),
                           "H1": lab.sharpe(c, HALVES[0]), "H2": lab.sharpe(c, HALVES[1])}
        base = rows[layer["baseline"]]
        for label, row in rows.items():
            if label == layer["baseline"]:
                row.update(gain=0.0, a=None, b=None, c=None, score=row["Sharpe"], ok=False)
                continue
            nbs = layer["neighbours"].get(label, [])
            row["gain"] = row["Sharpe"] - base["Sharpe"]
            row["a"] = row["gain"] >= MIN_GAIN
            row["b"] = row["H1"] > base["H1"] and row["H2"] > base["H2"]
            row["c"] = all(rows[n]["Sharpe"] > base["Sharpe"] for n in nbs)
            row["score"] = np.mean([row["Sharpe"]] + [rows[n]["Sharpe"] for n in nbs])
            row["ok"] = row["a"] and row["b"] and row["c"]
        passing = [l for l, r in rows.items() if r["ok"]]
        chosen = max(passing, key=lambda l: rows[l]["score"]) if passing else layer["baseline"]
        cfg = rows[chosen]["cfg"]
        decisions.append((layer, rows, chosen))
        print_layer(layer, rows, chosen)
    return cfg, decisions


def print_layer(layer, rows, chosen):
    print(f"\n=== {layer['name']}  (Sharpe 2008-2020, excess over T-bills) ===")
    t = pd.DataFrame({l: {"Sharpe 08-20": r["Sharpe"], "08-14": r["H1"], "15-20": r["H2"], "vs baseline": r["gain"],
                          "(a) +0.02": r["a"], "(b) both halves": r["b"], "(c) island": r["c"],
                          "island avg": r["score"]} for l, r in rows.items()}).T
    fmt = {c: (lambda x: f"{x:+.3f}") for c in ["vs baseline"]}
    for c in ["Sharpe 08-20", "08-14", "15-20", "island avg"]:
        fmt[c] = lambda x: f"{x:.3f}"
    for c in ["(a) +0.02", "(b) both halves", "(c) island"]:
        fmt[c] = lambda x: "-" if x is None else ("yes" if x else "no")
    print(t.to_string(formatters=fmt))
    if layer["shape"][0] > 1:
        grid = pd.DataFrame(index=list(ALARMS), columns=list(FEATURE_SETS), dtype=float)
        for l, r in rows.items():
            if l != "off":
                al, fn = l.split(" / ")
                grid.loc[al, fn] = r["Sharpe"]
        print(f"\nGrid (alarm off = {rows['off']['Sharpe']:.3f}):")
        print(grid.to_string(float_format=lambda x: f"{x:.3f}"))
    kept = chosen != layer["baseline"]
    print(f"-> {'KEEP: ' + chosen if kept else 'NOT KEPT (stay with ' + chosen + ')'}")


def heatmaps(decisions, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    heights = [d[0]["shape"][0] for d in decisions]
    fig, axes = plt.subplots(len(decisions), 1, figsize=(11, 1.6 * sum(heights) + 1.4 * len(decisions)),
                             gridspec_kw={"height_ratios": heights})
    for ax, (layer, rows, chosen) in zip(axes, decisions):
        nr, nc = layer["shape"]
        base = rows[layer["baseline"]]["Sharpe"]
        span = max(0.05, max(abs(r["Sharpe"] - base) for r in rows.values()))
        vals = np.full((nr, nc), np.nan)
        labels = [["" for _ in range(nc)] for _ in range(nr)]
        for l, r in rows.items():
            i, j = r["pos"]
            vals[i, j] = r["Sharpe"]
            labels[i][j] = l
        ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, norm=TwoSlopeNorm(vcenter=base, vmin=base - span, vmax=base + span),
                  aspect="auto")
        for l, r in rows.items():
            i, j = r["pos"]
            diff = r["Sharpe"] - base
            inten = abs(diff) / span
            color = "#ffffff" if inten > 0.65 else "#191919"
            tag = "baseline" if l == layer["baseline"] else f"{diff:+.3f}"
            ax.text(j, i, f"{l}\n{r['Sharpe']:.3f}\n{tag}", ha="center", va="center", fontsize=9, color=color)
            if l == chosen:
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#191919", linewidth=2.5))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        kept = chosen != layer["baseline"]
        ax.set_title(f"{layer['name']}: {'kept ' + chosen if kept else 'not kept'}", loc="left", fontsize=11,
                     color="#191919", pad=6)
    fig.suptitle("v5 layer tests: Sharpe 2008-2020 (blue = better than baseline, red = worse, outlined = choice)",
                 fontsize=12, color="#191919", x=0.01, ha="left")
    fig.patch.set_facecolor("#ffffff")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def describe(cfg):
    parts = [cfg["universe"], "equal weight" if cfg["sizing"] == "equal" else "inverse-vol weight",
             f"trend {cfg['trend']}m" if cfg["trend"] else "no trend filter",
             f"portfolio vol target {cfg['target']:.1%}" if cfg["target"] else "no vol target",
             f"HMM alarm {cfg['alarm']:.0%} of weight kept in stress, features {cfg['features']}" if cfg["alarm"] is not None else "no HMM alarm"]
    return ", ".join(parts)


def stats_row(r, to, ex, rf, period):
    s = v3.stats(v3.window(r, period), rf)
    s["Avg exposure"] = v3.window(ex, period).mean() if ex is not None else 1.0
    s["Turnover/yr"] = v3.window(to, period).mean() * 252 if to is not None else np.nan
    return s


def final_report(lab, cfg):
    universe = UNIVERSES[cfg["universe"]]
    r, to, ex = lab.run(cfg)
    avg_exp = v3.window(ex, SELECT).mean()

    W = np.full((len(lab.idx), len(universe)), avg_exp / len(universe))
    R = lab.rets.reindex(lab.idx)[universe + [CASH]].to_numpy()
    mr, mto, mex = simulate(W, R, lab.borrow, 0.0)
    d = lab.idx[1:]
    mix = (pd.Series(mr, d), pd.Series(mto, d), pd.Series(mex, d))

    bench = {f"EW buy & hold ({cfg['universe']})": lab.rets.loc[d, universe].mean(axis=1)}
    if cfg["universe"] != "5 assets":
        bench["EW buy & hold (5 assets, live benchmark)"] = lab.rets.loc[d, CORE].mean(axis=1)

    print("\n" + "=" * 110)
    print(f"FINAL CHOICE: {describe(cfg)}")
    print(f"Average invested share 2008-2020: {avg_exp:.1%}  ->  fixed mix = {avg_exp:.1%} EW {cfg['universe']} + "
          f"{1 - avg_exp:.1%} BIL, rebalanced daily, same costs")
    print(f"Days with total exposure above 1.0x (borrowing): {(ex > 1.0 + 1e-9).mean():.1%}; "
          f"max total exposure {ex.max():.2f}x (cap {MAX_TOTAL_EXPOSURE}x)")
    print("=" * 110)
    for pname, period in [("2008-2020 (selection)", SELECT), ("2022", YEAR_2022), ("2021-now (first and only look)", CHECK)]:
        table = {"v5": stats_row(r, to, ex, lab.rf, period),
                 f"Fixed mix {avg_exp:.0%} EW + BIL": stats_row(*mix, lab.rf, period)}
        for name, b in bench.items():
            table[name] = stats_row(b, None, None, lab.rf, period)
        print(f"\n--- {pname} ---")
        print(pd.DataFrame(table).T.to_string(float_format=lambda x: f"{x:,.3f}"))

    print(f"\nBlock bootstrap of the Sharpe difference ({v3.N_BOOT} paths, {v3.BLOCK}-day blocks), excess over T-bills:")
    rf = lab.rf.reindex(d)
    first_bench = next(iter(bench))
    for pname, period in [("2008-2020", SELECT), ("2021-now", CHECK)]:
        v3.print_bootstrap(f"v5 minus {first_bench}, {pname}", v3.window(r - rf, period), v3.window(bench[first_bench] - rf, period))
        v3.print_bootstrap(f"v5 minus fixed mix, {pname}", v3.window(r - rf, period), v3.window(mix[0] - rf, period))
    pd.DataFrame({"v5": r, "fixed_mix": mix[0], **{k: b for k, b in bench.items()}, "tbill": rf}).to_csv(
        os.path.join(OUT, "v5_daily_returns.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-hmm", action="store_true")
    args = ap.parse_args()
    pd.options.display.width = 220

    px, rets, tbill = load_data()
    lab = Lab(px, rets, tbill, args.reuse_hmm)
    print(f"Data {rets.index[0].date()} to {rets.index[-1].date()}; tests run on {lab.idx[1].date()} onward; "
          f"choices use {SELECT[0]} to {SELECT[1]} only")
    print(f"Keep rule: (a) Sharpe >= baseline + {MIN_GAIN}, (b) better than baseline in both 2008-2014 and 2015-2020, "
          f"(c) neighbouring settings also beat baseline; among passing settings pick the best neighbour-averaged Sharpe")

    cfg, decisions = run_layers(lab)
    heatmaps(decisions, os.path.join(OUT, "v5_layers.png"))
    n_cells = sum(len(rows) for _, rows, _ in decisions)
    print(f"\nCombinations: {n_cells} grid cells shown across 5 layers, {len(lab.cache)} distinct strategies simulated "
          f"(baselines repeat between layers). The full factorial would be 2 x 2 x 5 x 6 x 7 = 840.")
    print(f"Heatmaps saved to {os.path.join(OUT, 'v5_layers.png')}")
    final_report(lab, cfg)


if __name__ == "__main__":
    main()
