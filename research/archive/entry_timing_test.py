import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v3 as v3
import backtest_v5 as v5
import contrarian_test as ct
import hmm_only_test as ho
import inverse_forecast_test as inv

warnings.filterwarnings("ignore")
ho.CAP_MODE = "nav"

LO, HI = 0.20, 0.30
PEAK_WINDOW = 20


def exposure(fvol, realized, peak, variant):
    kind, arg = variant
    buy = (fvol >= LO) & (fvol <= HI)
    if kind == "realized":
        buy &= realized >= LO
    elif kind == "faded":
        buy &= (realized >= LO) & (realized <= peak * (1 - arg))
    elif kind == "persist":
        buy &= buy.astype(int).rolling(arg).sum() == arg
    e = pd.Series(np.where(fvol > HI, 0.5, np.where(buy, 1.5, 1.0)), index=fvol.index)
    return e


VARIANTS = {
    "A. buy on forecast (current)": ("none", None),
    "B. forecast + realized vol >= 20%": ("realized", None),
    "C. B + realized vol 10% off its 20d peak": ("faded", 0.10),
    "D. B + realized vol 20% off its 20d peak": ("faded", 0.20),
    "E. B + realized vol 30% off its 20d peak": ("faded", 0.30),
    "F. forecast in band 5 days running": ("persist", 5),
    "G. forecast in band 10 days running": ("persist", 10),
}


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
    fvol = sig["fvol"]
    logr = np.log(spy / spy.shift(1))
    realized = (logr.rolling(20).std() * np.sqrt(252)).reindex(idx)
    peak = realized.rolling(PEAK_WINDOW).max()
    fwd_r = (spy.shift(-20) / spy - 1).reindex(idx)
    fwd_min = (spy.rolling(20).min().shift(-20) / spy - 1).reindex(idx)

    print("=== Is buying before the vol shows up worse than buying into it? SPY over the next 20 trading days, 2007-now ===")
    state = pd.Series("", index=idx)
    state[(fvol < LO)] = "1 forecast < 20% (normal)"
    state[(fvol >= LO) & (fvol <= HI) & (realized < LO)] = "2 forecast 20-30%, realized < 20% (BEFORE the vol)"
    state[(fvol >= LO) & (fvol <= HI) & (realized >= LO) & (realized > peak * 0.9)] = "3 forecast 20-30%, realized >= 20%, near peak (IN the vol)"
    state[(fvol >= LO) & (fvol <= HI) & (realized >= LO) & (realized <= peak * 0.9)] = "4 forecast 20-30%, realized >= 20%, fading (AFTER the peak)"
    state[fvol > HI] = "5 forecast > 30% (crisis)"
    ok = fwd_r.notna() & (state != "")
    tab = pd.DataFrame({"days": state[ok].value_counts(),
                        "avg 20d return": fwd_r[ok].groupby(state[ok]).mean(),
                        "share of 20d losses": (fwd_r[ok] < 0).groupby(state[ok]).mean(),
                        "avg worst dip in next 20d": fwd_min[ok].groupby(state[ok]).mean(),
                        "worst 5% of dips": fwd_min[ok].groupby(state[ok]).quantile(0.05)}).sort_index()
    tab["return / risk"] = (fwd_r[ok].groupby(state[ok]).mean() / fwd_r[ok].groupby(state[ok]).std())
    print(tab.to_string(float_format=lambda x: f"{x:.3f}"))

    runs, exps = {}, {}
    for name, var in VARIANTS.items():
        e = exposure(fvol, realized, peak, var)
        exps[name] = e
        runs[name] = ho.sim(e, idx, bonds_ok, R, B)
    bh = ho.sim(pd.Series(1.0, index=idx), idx, pd.Series(True, index=idx), R, B)

    rows = {}
    for name, (r, to, ex) in list(runs.items()) + [("Buy & hold 100% (capped)", bh)]:
        row = {}
        for pname, period in [("Sharpe 2007-20", ct.SELECT), ("Sharpe 2021-now", ct.CHECK), ("Sharpe FULL", (ct.START, None))]:
            row[pname] = v3.stats(v3.window(r, period), rf)["Sharpe"]
        full = v5.stats_row(r, to, ex, rf, (ct.START, None))
        row["CAGR FULL"] = full["CAGR"]
        row["MaxDD FULL"] = full["MaxDD"]
        for y in ("2008", "2020", "2022"):
            row[y] = (1 + v3.window(r, (f"{y}-01-01", f"{y}-12-31"))).prod() - 1
        if name in exps:
            e = exps[name]
            row["days at 1.5x"] = int((e == 1.5).sum())
            row["entries to 1.5x"] = int(((e == 1.5) & (e.shift(1) != 1.5)).sum())
        rows[name] = row
    table = pd.DataFrame(rows).T
    print("\n=== Entry-timing variants (XOM <= 5% of equity; 0.5x if forecast > 30% in all) ===")
    print(table.to_string(float_format=lambda x: f"{x:.3f}"))
    best = table.loc[list(VARIANTS), "Sharpe 2007-20"].idxmax()
    print(f"-> best on 2007-2020: {best}")

    print(f"\nBlock bootstrap of the Sharpe difference ({v3.N_BOOT} paths, {v3.BLOCK}-day blocks):")
    ex_ = lambda r: r - rf.reindex(r.index)
    base = "A. buy on forecast (current)"
    for name in VARIANTS:
        if name == base:
            continue
        for pname, period in [("2007-2020", ct.SELECT), ("2021-now", ct.CHECK)]:
            v3.print_bootstrap(f"{name[:2]} minus A, {pname}", v3.window(ex_(runs[name][0]), period),
                               v3.window(ex_(runs[base][0]), period))

    plot(spy.reindex(idx), exps[base], exps[best], best, realized, fvol)


def marks(e):
    up = e.index[(e == 1.5) & (e.shift(1) != 1.5)]
    cut = e.index[(e == 0.5) & (e.shift(1) != 0.5)]
    return up, cut


def plot(spy, e_a, e_b, name_b, realized, fvol):
    ink, muted, grid = "#1f2328", "#6e7781", "#d0d7de"
    c_line, c_buy, c_cut, c_buy2 = "#57606a", "#1a7f37", "#cf222e", "#0969da"
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.3, 1, 0.8], hspace=0.38, wspace=0.18)

    def panel(ax, lo, hi, show_b, legend):
        s = spy.loc[lo:hi]
        ax.plot(s.index, s.values, color=c_line, lw=1.2, label="SPY")
        for e, col, mk, lab, off in ([(e_a, c_buy, "^", "A: to 1.5x (buy on forecast)", 0.0)] +
                                     ([(e_b, c_buy2, "^", f"{name_b[:1]}: to 1.5x (wait)", 0.0)] if show_b else [])):
            up, _ = marks(e.loc[lo:hi])
            ax.scatter(up, s.reindex(up) * (0.97 if col == c_buy2 else 1.0), marker=mk, s=55, color=col,
                       edgecolor="white", linewidth=0.8, zorder=3, label=lab)
        _, cut = marks(e_a.loc[lo:hi])
        ax.scatter(cut, s.reindex(cut), marker="v", s=55, color=c_cut, edgecolor="white", linewidth=0.8, zorder=3,
                   label="cut to 0.5x (forecast > 30%)")
        ax.grid(axis="y", color=grid, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=muted, labelsize=9)
        if legend:
            ax.legend(frameon=False, fontsize=9, loc="upper left")

    ax0 = fig.add_subplot(gs[0, :])
    panel(ax0, None, None, True, True)
    ax0.set_yscale("log")
    ax0.set_title("SPY with the HMM-only entries, 2007-now (log scale)", loc="left", color=ink, fontsize=12)
    for j, (lo, hi, t) in enumerate([("2008-01-01", "2009-12-31", "2008-09"), ("2020-01-01", "2020-12-31", "2020"),
                                     ("2022-01-01", "2022-12-31", "2022")]):
        ax = fig.add_subplot(gs[1, j])
        panel(ax, lo, hi, True, False)
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %y"))
        ax.set_title(t, loc="left", color=ink, fontsize=11)
    ax2 = fig.add_subplot(gs[2, :])
    ax2.plot(fvol.index, fvol.values, color="#8250df", lw=1.0, label="HMM forecast vol")
    ax2.plot(realized.index, realized.values, color=c_line, lw=1.0, label="realized 20-day vol")
    ax2.axhline(LO, color=muted, lw=0.8, ls="--")
    ax2.axhline(HI, color=c_cut, lw=0.8, ls="--")
    ax2.set_ylim(0, 0.9)
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax2.set_title("Forecast vs realized SPY volatility (dashed: 20% buy line, 30% cut line)", loc="left", color=ink, fontsize=11)
    ax2.legend(frameon=False, fontsize=9, loc="upper right")
    ax2.grid(axis="y", color=grid, lw=0.6)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    ax2.tick_params(colors=muted, labelsize=9)
    out = os.path.join(v3.OUT_DIR, "spy_entry_points.png")
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    print(f"\nChart saved: {out}")


if __name__ == "__main__":
    main()
