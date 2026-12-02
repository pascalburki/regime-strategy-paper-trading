import itertools
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics, engine
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")

PERIODS = [("FULL", ("2007-02-01", None)), ("2007-2019", ("2007-02-01", "2019-12-31")),
           ("2020-now", ("2020-01-01", None)), ("OOS 2009-now", ("2009-01-01", None))]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"


def metrics(r, per):
    x = analytics.window(r, per)
    st = analytics.stats(x, x * 0)
    return {"Sharpe": st["Sharpe rf=0"], "MaxDD": st["MaxDD"], "Calmar": st["Calmar"], "CAGR": st["CAGR"]}


def row_for(r, res=None):
    row = {}
    for p, per in PERIODS:
        m = metrics(r, per)
        row |= {f"Sharpe {p}": m["Sharpe"], f"MaxDD {p}": m["MaxDD"], f"Calmar {p}": m["Calmar"]}
    row["CAGR FULL"] = metrics(r, PERIODS[0][1])["CAGR"]
    if res is not None:
        row |= {"avg exposure": res.exposure.mean(), "turnover/yr": res.turnover.mean() * 252}
    return row


def main():
    pd.options.display.width = 260
    base = vt.Config(reentry=False)
    v4 = base.but(reentry=True)
    ctrl = base.but(reentry=True, reentry_source="vol20")
    market, hmm = vt.load(v4, refresh=False)
    cache = {}

    def run(cfg):
        key = repr(cfg)
        if key not in cache:
            cache[key] = engine.run(vt.build_targets(cfg, market, hmm), market, cfg.execution, cfg.band_pct / len(cfg.assets), cfg.cost_bps)
        return cache[key]

    print("=== 1. Fixed settings and walk-forward (Sharpe rf = 0, next open, costs + borrowing) ===")
    runs, rows = {}, {}
    for name, c in [("Current (fixed)", base), ("Variant 4: HMM re-entry (fixed)", v4), ("Control: 20d SPY vol re-entry, no HMM (fixed)", ctrl)]:
        runs[name] = run(c)
    grid = vt.WALKFORWARD_GRID
    wfs = {
        "Current (walk-forward)": (base, grid),
        "Variant 4 (walk-forward, re-entry always on)": (v4, grid),
        "Variant 4 (walk-forward, re-entry on/off chosen yearly)": (base, grid | {"reentry": [False, True]}),
        "Control: 20d vol re-entry (walk-forward)": (ctrl, grid),
    }
    picks = {}
    for name, (c, g) in wfs.items():
        res, picks[name] = vt.run_walkforward(c, market, hmm, grid=g)
        runs[name] = res
    idx = runs["Current (fixed)"].returns.index
    spx = market.ret["SPY"].reindex(idx)
    for name, res in runs.items():
        rows[name] = row_for(res.returns, res)
    rows["SPX buy & hold"] = row_for(spx)
    tab = pd.DataFrame(rows).T
    print(tab.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nWalk-forward picks, variant 4 with re-entry always on:")
    print(picks["Variant 4 (walk-forward, re-entry always on)"].to_string())
    ch = picks["Variant 4 (walk-forward, re-entry on/off chosen yearly)"]
    print(f"\nWhen the walk-forward may choose: re-entry switched on in {ch['reentry'].sum()} of {len(ch)} years "
          f"({', '.join(str(y) for y in ch.index[ch['reentry']])})")

    print("\nBootstrap of the Sharpe difference (share of 5000 paths ahead):")
    pairs = [("Variant 4 (walk-forward, re-entry always on)", "Current (walk-forward)"),
             ("Variant 4 (walk-forward, re-entry on/off chosen yearly)", "Current (walk-forward)"),
             ("Variant 4 (walk-forward, re-entry always on)", "Control: 20d vol re-entry (walk-forward)"),
             ("Variant 4: HMM re-entry (fixed)", "Current (fixed)")]
    for a, b in pairs:
        ra, rb = runs[a].returns, runs[b].returns
        parts = [f"{p}: {analytics.compare(ra, rb, ra * 0, per)['diff']:+.3f} ({analytics.compare(ra, rb, ra * 0, per)['ahead']:.0%})" for p, per in PERIODS[1:]]
        print(f"  {a} minus {b}:\n      " + " | ".join(parts))

    print("\n=== 2. Stability of variant 4: two settings at a time, others at the default ===")
    slices = {
        "re-entry window x floor": ("reentry_window", [21, 42, 63, 126, 252], "reentry_floor", [0.0, 0.5, 0.7, 0.85]),
        "target vol x re-entry window": ("target_vol", [0.04, 0.05, 0.06, 0.08, 0.10], "reentry_window", [42, 63, 126]),
        "vol lookback x re-entry window": ("vol_lookback", [20, 42, 63, 126], "reentry_window", [42, 63, 126]),
        "brake on x brake off": ("brake_on", [0.3, 0.4, 0.5, 0.6, 0.7], "brake_off", [0.02, 0.04, 0.10, 0.25]),
    }
    fig, axes = plt.subplots(len(slices) + 1, 3, figsize=(18, 4.0 * (len(slices) + 1)))
    for row_i, (title, (a, av, b, bv)) in enumerate(slices.items()):
        mats = {m: pd.DataFrame(index=av, columns=bv, dtype=float) for m in ("Sharpe", "Calmar", "MaxDD")}
        for x, y in itertools.product(av, bv):
            s = metrics(run(v4.but(**{a: x, b: y})).returns, PERIODS[0][1])
            for m in mats:
                mats[m].loc[x, y] = s[m]
        dflt = (getattr(v4, a), getattr(v4, b))
        i, j = av.index(dflt[0]), bv.index(dflt[1])
        print(f"\n--- {title} (rows = {a}, columns = {b}; default {dflt}) ---")
        for m, mat in mats.items():
            print(f"{m}:")
            print(mat.to_string(float_format=(lambda v: f"{v:.1%}") if m == "MaxDD" else (lambda v: f"{v:.3f}")))
        for col_i, (m, cmap) in enumerate([("Sharpe", "Greens"), ("Calmar", "Blues"), ("MaxDD", "Oranges_r")]):
            ax = axes[row_i, col_i]
            mat = mats[m].to_numpy(dtype=float)
            ax.imshow(mat, cmap=cmap, aspect="auto")
            ax.set_xticks(range(len(bv)), [str(v) for v in bv], fontsize=8)
            ax.set_yticks(range(len(av)), [str(v) for v in av], fontsize=8)
            ax.set_xlabel(b, fontsize=9, color=MUTED)
            ax.set_ylabel(a, fontsize=9, color=MUTED)
            for (ii, jj), v in np.ndenumerate(mat):
                ax.text(jj, ii, f"{v:.0%}" if m == "MaxDD" else f"{v:.2f}", ha="center", va="center", fontsize=7.5, color=INK)
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
            ax.set_title(f"Variant 4, {title}: {m}", loc="left", fontsize=10, color=INK)

    print("\n--- Does re-entry help across the grid? Variant 4 minus current, same settings (target vol x vol lookback) ---")
    av, bv = [0.04, 0.05, 0.06, 0.08, 0.10], [20, 42, 63, 126]
    diffs = {m: pd.DataFrame(index=av, columns=bv, dtype=float) for m in ("Sharpe", "Calmar", "MaxDD")}
    for x, y in itertools.product(av, bv):
        on = metrics(run(v4.but(target_vol=x, vol_lookback=y)).returns, PERIODS[0][1])
        off = metrics(run(base.but(target_vol=x, vol_lookback=y)).returns, PERIODS[0][1])
        for m in diffs:
            diffs[m].loc[x, y] = on[m] - off[m]
    for col_i, (m, mat) in enumerate(diffs.items()):
        print(f"{m} change:")
        print(mat.to_string(float_format=lambda v: f"{v:+.3f}"))
        ax = axes[-1, col_i]
        arr = mat.to_numpy(dtype=float)
        lim = np.abs(arr).max()
        ax.imshow(arr, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(bv)), [str(v) for v in bv], fontsize=8)
        ax.set_yticks(range(len(av)), [str(v) for v in av], fontsize=8)
        ax.set_xlabel("vol_lookback", fontsize=9, color=MUTED)
        ax.set_ylabel("target_vol", fontsize=9, color=MUTED)
        for (ii, jj), v in np.ndenumerate(arr):
            ax.text(jj, ii, f"{v:+.1%}" if m == "MaxDD" else f"{v:+.2f}", ha="center", va="center", fontsize=7.5, color=INK)
        ax.add_patch(plt.Rectangle((bv.index(63) - 0.5, av.index(0.06) - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
        ax.set_title(f"Re-entry on minus off: {m} change (blue = better)" if m != "MaxDD" else "Re-entry on minus off: MaxDD change (blue = smaller DD)",
                     loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "reentry_stability.png"), dpi=110, facecolor="white")

    W0, s0, _ = vt.build_targets(base, market, hmm, return_parts=True)
    W4, s4, _ = vt.build_targets(v4, market, hmm, return_parts=True)
    ratio = vt.reentry_ratio(v4, market, hmm, s4.index)
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(14, 11), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1], "hspace": 0.12})
    show = {"Variant 4 (walk-forward, re-entry always on)": ("#1a7f37", "-"), "Current (walk-forward)": ("#2f6fdb", "-")}
    for n, (col, ls) in show.items():
        r = runs[n].returns
        c = 100000 * (1 + r).cumprod()
        m = metrics(r, (None, None))
        a1.plot(c.index, c, color=col, ls=ls, lw=1.4, label=f"{n}: Sharpe {m['Sharpe']:.2f}, max DD {m['MaxDD']:.0%}, Calmar {m['Calmar']:.2f}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
    c = 100000 * (1 + spx).cumprod()
    m = metrics(spx, (None, None))
    a1.plot(c.index, c, color=MUTED, lw=1.1, label=f"SPX: Sharpe {m['Sharpe']:.2f}, max DD {m['MaxDD']:.0%}, Calmar {m['Calmar']:.2f}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    a1.set_title("Variant 4 (HMM 'storm is over' re-entry) vs current, walk-forward; Sharpe rf = 0", loc="left", color=INK, fontsize=12)
    a2.plot(s4.index, s4, color="#1a7f37", lw=0.8, label="variant 4 exposure")
    a2.plot(s0.index, s0, color="#2f6fdb", lw=0.8, alpha=0.8, label="current exposure")
    a2.set_title("Portfolio exposure (x), fixed default settings", loc="left", color=INK, fontsize=11)
    a2.legend(frameon=False, fontsize=9, loc="upper right")
    a3.plot(ratio.index, ratio, color="#8250df", lw=0.8)
    a3.set_title("Re-entry multiplier on the vol estimate: min(1, HMM forecast / SPY 63d realized vol)", loc="left", color=INK, fontsize=11)
    for ax in (a1, a2, a3):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.axvline(pd.Timestamp("2020-01-01"), color=INK, lw=0.8, ls=":")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    a3.xaxis.set_major_locator(mdates.YearLocator(2))
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(os.path.join(ROOT, "results", "reentry_walkforward.png"), dpi=120, bbox_inches="tight", facecolor="white")
    tab.to_csv(os.path.join(ROOT, "results", "reentry_walkforward.csv"))
    print(f"\nRe-entry multiplier below 1 on {(ratio < 0.999).mean():.0%} of days, median when below 1: {ratio[ratio < 0.999].median():.2f}")
    print(f"Average exposure: current {s0.mean():.2f}, variant 4 {s4.mean():.2f}; days at the 1.5x cap: {(s0 >= 1.499).mean():.1%} vs {(s4 >= 1.499).mean():.1%}")
    print("Charts: results/reentry_walkforward.png, results/reentry_stability.png")


if __name__ == "__main__":
    main()
