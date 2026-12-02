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

FULL = ("2007-02-01", None)
BEFORE = ("2007-02-01", "2019-12-31")
AFTER = ("2020-01-01", None)
INK, MUTED = "#1f2328", "#6e7781"


def metrics(r, per=FULL):
    x = analytics.window(r, per)
    st = analytics.stats(x, x * 0)
    return {"Sharpe": st["Sharpe rf=0"], "MaxDD": st["MaxDD"], "Calmar": st["Calmar"], "CAGR": st["CAGR"]}


def main():
    pd.options.display.width = 250
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=False)
    cache = {}

    def run(**kw):
        key = tuple(sorted(kw.items()))
        if key not in cache:
            c = cfg.but(**kw)
            cache[key] = engine.run(vt.build_targets(c, market, hmm), market, c.execution, c.band_pct / len(c.assets), c.cost_bps).returns
        return cache[key]

    print("=== 1. Full sample 2007-now: best fixed settings (chosen on the full sample) vs default vs walk-forward ===")
    grid = vt.WALKFORWARD_GRID
    names = list(grid)
    full = {}
    for k in itertools.product(*grid.values()):
        full[k] = metrics(run(**dict(zip(names, k))))
    tab = pd.DataFrame(full).T
    tab.index.names = names
    best_sh = tab["Sharpe"].idxmax()
    best_cal = tab["Calmar"].idxmax()
    best_dd = tab["MaxDD"].idxmax()
    default = tuple(getattr(cfg, n) for n in names)
    wf, _ = vt.run_walkforward(cfg, market, hmm)
    spx = market.ret["SPY"].reindex(wf.returns.index)
    rows = {}
    for label, k in [("Best fixed by Sharpe (in-sample)", best_sh), ("Best fixed by Calmar (in-sample)", best_cal),
                     ("Best fixed by MaxDD (in-sample)", best_dd), ("Default fixed (6%, 63d, 63d, 50%/4%)", default)]:
        r = run(**dict(zip(names, k)))
        rows[f"{label}: " + ", ".join(f"{n}={v}" for n, v in zip(names, k))] = \
            {f"{m} {p}": metrics(r, per)[m] for p, per in [("FULL", FULL), ("before", BEFORE), ("after", AFTER)] for m in ("Sharpe", "MaxDD", "Calmar")} | {"CAGR": metrics(r)["CAGR"]}
    for label, r in [("Walk-forward (out of sample from 2009)", wf.returns), ("SPX buy & hold", spx)]:
        rows[label] = {f"{m} {p}": metrics(r, per)[m] for p, per in [("FULL", FULL), ("before", BEFORE), ("after", AFTER)] for m in ("Sharpe", "MaxDD", "Calmar")} | {"CAGR": metrics(r)["CAGR"]}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))
    rank = tab.rank(ascending=False)
    print(f"\nWhere the default sits among {len(tab)} grid cells (full sample): Sharpe rank {int(rank.loc[default, 'Sharpe'])}, "
          f"Calmar rank {int(rank.loc[default, 'Calmar'])}, MaxDD rank {int(rank.loc[default, 'MaxDD'])}")
    print("Spread across all grid cells (full sample): " + ", ".join(
        f"{m} {tab[m].min():.3f} to {tab[m].max():.3f} (median {tab[m].median():.3f})" for m in ("Sharpe", "MaxDD", "Calmar")))

    print("\n=== 2. Stability: finer grids, two settings at a time, others at the default ===")
    slices = {
        "target vol x vol lookback": ("target_vol", [0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12], "vol_lookback", [20, 42, 63, 126]),
        "brake on x brake off": ("brake_on", [0.3, 0.4, 0.5, 0.6, 0.7, 0.9], "brake_off", [0.02, 0.04, 0.06, 0.10, 0.25]),
        "target vol x weight lookback": ("target_vol", [0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12], "weight_lookback", [21, 42, 63, 126, 252]),
        "brake factor x max exposure": ("brake_factor", [0.0, 0.25, 0.5, 0.75, 1.0], "max_exposure", [1.0, 1.25, 1.5, 2.0]),
    }
    fig, axes = plt.subplots(len(slices), 3, figsize=(18, 4.2 * len(slices)))
    for row_i, (title, (a, av, b, bv)) in enumerate(slices.items()):
        mats = {m: pd.DataFrame(index=av, columns=bv, dtype=float) for m in ("Sharpe", "Calmar", "MaxDD")}
        for x, y in itertools.product(av, bv):
            s = metrics(run(**{a: x, b: y}))
            for m in mats:
                mats[m].loc[x, y] = s[m]
        d = (getattr(cfg, a), getattr(cfg, b))
        print(f"\n--- {title} (rows = {a}, columns = {b}; default {a}={d[0]}, {b}={d[1]}) ---")
        for m, mat in mats.items():
            fmt = (lambda v: f"{v:.1%}") if m == "MaxDD" else (lambda v: f"{v:.3f}")
            print(f"{m}:")
            print(mat.to_string(float_format=fmt))
        sh = mats["Sharpe"]
        i, j = av.index(d[0]), bv.index(d[1])
        nb = [sh.iloc[ii, jj] for ii in range(max(0, i - 1), min(len(av), i + 2)) for jj in range(max(0, j - 1), min(len(bv), j + 2))]
        print(f"Default Sharpe {sh.iloc[i, j]:.3f}; its 3x3 neighbourhood {min(nb):.3f} to {max(nb):.3f}; "
              f"whole slice {sh.min().min():.3f} to {sh.max().max():.3f}")
        for col_i, (m, cmap) in enumerate([("Sharpe", "Greens"), ("Calmar", "Blues"), ("MaxDD", "Oranges_r")]):
            ax = axes[row_i, col_i]
            mat = mats[m].astype(float)
            im = ax.imshow(mat.to_numpy(), cmap=cmap, aspect="auto")
            ax.set_xticks(range(len(bv)), [str(v) for v in bv], fontsize=8)
            ax.set_yticks(range(len(av)), [str(v) for v in av], fontsize=8)
            ax.set_xlabel(b, fontsize=9, color=MUTED)
            ax.set_ylabel(a, fontsize=9, color=MUTED)
            for (ii, jj), v in np.ndenumerate(mat.to_numpy()):
                ax.text(jj, ii, f"{v:.0%}" if m == "MaxDD" else f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color=INK, fontweight="bold" if (ii, jj) == (i, j) else "normal")
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
            ax.set_title(f"{title}: {m} (full sample)", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    out = os.path.join(ROOT, "results", "vol_target_stability.png")
    fig.savefig(out, dpi=110, facecolor="white")
    tab.to_csv(os.path.join(ROOT, "results", "vol_target_grid_full_sample.csv"))
    print(f"\nHeatmaps (default boxed): {out}")


if __name__ == "__main__":
    main()
