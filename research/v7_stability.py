import itertools
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics, engine
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")
INK, MUTED = "#1f2328", "#6e7781"
SLICES = {
    "vol lookback x weight lookback": ("vol_lookback", [20, 42, 63, 126], "weight_lookback", [21, 42, 63, 126, 252]),
    "brake on x brake off": ("brake_on", [0.3, 0.4, 0.5, 0.6, 0.7], "brake_off", [0.02, 0.04, 0.06, 0.10, 0.25]),
    "brake strength x max exposure": ("brake_factor", [0.25, 0.4, 0.5, 0.6, 0.75], "max_exposure", [1.5, 1.75, 2.0, 2.5]),
    "bond threshold x bond window": ("bond_enter", [0.0, -0.1, -0.15, -0.2, -0.25, -0.3, -0.35, -0.4], "bond_window", [42, 63, 126]),
    "re-entry window x floor": ("reentry_window", [42, 63, 126], "reentry_floor", [0.0, 0.5, 0.7]),
}


def metrics(r):
    s = analytics.stats(r, r * 0)
    return {"Sharpe": s["Sharpe rf=0"], "Calmar": s["Calmar"], "MaxDD": s["MaxDD"], "CAGR": s["CAGR"]}


def main():
    pd.options.display.width = 220
    base = vt.Config()
    market, hmm = vt.load(base, refresh=False)
    summary = {}
    for target in (0.09,):
        cfg = base.but(target_vol=target)
        cache = {}

        def run(**kw):
            c = cfg.but(**kw)
            k = repr(c)
            if k not in cache:
                cache[k] = metrics(engine.run(vt.build_targets(c, market, hmm), market, c.execution, c.band_pct / len(c.assets), c.cost_bps).returns)
            return cache[k]

        d0 = run()
        print(f"\n######## V7 at {target:.1%}: default Sharpe {d0['Sharpe']:.3f}, Calmar {d0['Calmar']:.3f}, MaxDD {d0['MaxDD']:.1%}, CAGR {d0['CAGR']:.1%} ########")
        fig, axes = plt.subplots(len(SLICES), 4, figsize=(22, 4.0 * len(SLICES)))
        all_cells = []
        for row_i, (title, (a, av, b, bv)) in enumerate(SLICES.items()):
            mats = {m: pd.DataFrame(index=av, columns=bv, dtype=float) for m in ("Sharpe", "Calmar", "MaxDD", "CAGR")}
            for x, y in itertools.product(av, bv):
                s = run(**{a: x, b: y})
                all_cells.append(s)
                for m in mats:
                    mats[m].loc[x, y] = s[m]
            dflt = (getattr(cfg, a), getattr(cfg, b))
            i, j = av.index(dflt[0]), bv.index(dflt[1])
            nb = [(ii, jj) for ii in range(max(0, i - 1), min(len(av), i + 2)) for jj in range(max(0, j - 1), min(len(bv), j + 2))]
            print(f"\n--- {title} (rows = {a}, columns = {b}; default {a}={dflt[0]}, {b}={dflt[1]}) ---")
            for m in ("Sharpe", "Calmar", "MaxDD"):
                print(f"{m}:")
                print(mats[m].to_string(float_format=(lambda v: f"{v:.1%}") if m == "MaxDD" else (lambda v: f"{v:.3f}")))
            for m in ("Sharpe", "Calmar", "MaxDD"):
                v = [mats[m].iloc[ii, jj] for ii, jj in nb]
                fmt = (lambda z: f"{z:.1%}") if m == "MaxDD" else (lambda z: f"{z:.3f}")
                print(f"  {m}: default {fmt(mats[m].iloc[i, j])}, neighbours {fmt(min(v))} to {fmt(max(v))}, whole slice {fmt(mats[m].min().min())} to {fmt(mats[m].max().max())}")
            for col_i, (m, cmap) in enumerate([("Sharpe", "Greens"), ("Calmar", "Blues"), ("MaxDD", "Oranges_r"), ("CAGR", "Purples")]):
                ax = axes[row_i, col_i]
                arr = mats[m].to_numpy(dtype=float)
                ax.imshow(arr, cmap=cmap, aspect="auto")
                ax.set_xticks(range(len(bv)), [str(v) for v in bv], fontsize=8)
                ax.set_yticks(range(len(av)), [str(v) for v in av], fontsize=8)
                ax.set_xlabel(b, fontsize=9, color=MUTED)
                ax.set_ylabel(a, fontsize=9, color=MUTED)
                for (ii, jj), v in np.ndenumerate(arr):
                    ax.text(jj, ii, f"{v:.1%}" if m in ("MaxDD", "CAGR") else f"{v:.2f}", ha="center", va="center", fontsize=7.5, color=INK,
                            fontweight="bold" if (ii, jj) == (i, j) else "normal")
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.8))
                ax.set_title(f"{title}: {m}", loc="left", fontsize=9.5, color=INK)
        fig.suptitle(f"V7 at {target:.1%} vol target: stability (default boxed, full sample 2007-now, Sharpe rf = 0)", x=0.01, ha="left", fontsize=13, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        out = os.path.join(ROOT, "results", f"V7_{target * 100:g}pct_stability.png")
        fig.savefig(out, dpi=100, facecolor="white")
        plt.close(fig)
        cells = pd.DataFrame(all_cells)
        summary[f"{target:.1%}"] = {
            "default Sharpe": d0["Sharpe"], "default Calmar": d0["Calmar"], "default MaxDD": d0["MaxDD"], "cells tested": len(cells),
            "Sharpe within 0.05 of default": (cells["Sharpe"] >= d0["Sharpe"] - 0.05).mean(),
            "Calmar within 10% of default": (cells["Calmar"] >= d0["Calmar"] * 0.9).mean(),
            "MaxDD within 2 pts of default": (cells["MaxDD"] >= d0["MaxDD"] - 0.02).mean(),
            "worst Sharpe in any slice": cells["Sharpe"].min(), "worst Calmar": cells["Calmar"].min(), "worst MaxDD": cells["MaxDD"].min(),
            "best Sharpe": cells["Sharpe"].max(), "best Calmar": cells["Calmar"].max()}
        print(f"Chart: {out}")
    print("\n=== Summary across all tested cells ===")
    print(pd.DataFrame(summary).to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
