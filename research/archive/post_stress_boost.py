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
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=False)
    cache = {}

    def run(c):
        key = repr(c)
        if key not in cache:
            cache[key] = engine.run(vt.build_targets(c, market, hmm), market, c.execution, c.band_pct / len(c.assets), c.cost_bps)
        return cache[key]

    base = run(cfg)
    idx = base.returns.index
    spy = market.ret["SPY"].reindex(idx)
    braking = vt.brake_state(cfg, hmm, idx)
    starts = idx[braking & ~braking.shift(1, fill_value=False)]
    exits = idx[~braking & braking.shift(1, fill_value=False)]

    print("=== 1. Event study: what happens after the HMM brake switches off? ===")
    ev = []
    for s in starts:
        e = exits[exits > s]
        e = e[0] if len(e) else None
        row = {"brake on": s.date(), "brake off": e.date() if e is not None else "still on", "days braked": int(braking.loc[s:e].sum()),
               "SPY during brake": (1 + spy.loc[s:e].iloc[:-1]).prod() - 1 if e is not None else (1 + spy.loc[s:]).prod() - 1,
               "strategy during brake": (1 + base.returns.loc[s:e].iloc[:-1]).prod() - 1 if e is not None else (1 + base.returns.loc[s:]).prod() - 1}
        if e is not None:
            pos = idx.get_loc(e)
            for h in (21, 63, 126):
                seg = slice(pos, min(pos + h, len(idx)))
                row[f"SPY next {h}d"] = (1 + spy.iloc[seg]).prod() - 1
                row[f"rebraked within {h}d"] = bool(braking.iloc[seg].any())
            row["strategy next 63d"] = (1 + base.returns.iloc[pos:pos + 63]).prod() - 1
            row["strategy exposure next 63d"] = base.exposure.iloc[pos:pos + 63].mean()
        ev.append(row)
    ev = pd.DataFrame(ev)
    print(ev.to_string(float_format=lambda v: f"{v:+.1%}", index=False))
    roll = {h: ((1 + spy).rolling(h).apply(np.prod, raw=True) - 1).shift(-h + 1) for h in (21, 63, 126)}
    print("\nAverage SPY return over the next N days:")
    for h in (21, 63, 126):
        done = ev.dropna(subset=[f"SPY next {h}d"])
        any_day = roll[h].dropna()
        print(f"  {h:3d}d: after brake off {done[f'SPY next {h}d'].mean():+.1%} (median {done[f'SPY next {h}d'].median():+.1%}, "
              f"positive {(done[f'SPY next {h}d'] > 0).mean():.0%} of {len(done)}) vs any day {any_day.mean():+.1%} "
              f"(positive {(any_day > 0).mean():.0%}); re-braked within {h}d in {done[f'rebraked within {h}d'].mean():.0%} of episodes")
    post = vt.boost_state(braking, 63)
    calm = ~braking & ~post
    for name, mask in [("during brake", braking), ("first 63d after brake off", post), ("all other days", calm)]:
        x = spy[mask]
        print(f"  SPY {name:26s}: {mask.sum():4d} days, annualized return {x.mean() * 252:+.1%}, vol {x.std() * np.sqrt(252):.1%}, Sharpe {x.mean() / x.std() * np.sqrt(252):.2f}")

    print("\n=== 2. Boost grid: target x boost for N days after the brake switches off (other settings default) ===")
    boosts, days = [1.0, 1.25, 1.5, 2.0, 2.5], [21, 42, 63, 126]
    rows = {}
    for b, d in itertools.product(boosts, days):
        if b == 1.0 and d != 63:
            continue
        rows[(b, d)] = row_for(run(cfg.but(boost=b, boost_days=d)).returns, run(cfg.but(boost=b, boost_days=d)))
    g = pd.DataFrame(rows).T
    g.index.names = ["boost", "boost_days"]
    print(g[[c for c in g.columns if c.startswith(("Sharpe", "Calmar", "MaxDD")) and "OOS" not in c] + ["CAGR FULL", "avg exposure"]]
          .to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n=== 3. Walk-forward: boost chosen each January from past data only ===")
    small = {"target_vol": [0.06, 0.08], "weight_lookback": [63, 126], "brake_off": [0.04, 0.10]}
    wf_runs, picks = {}, {}
    wf_runs["Default, walk-forward (full grid)"], _ = vt.run_walkforward(cfg, market, hmm)
    wf_runs["Default, walk-forward (small grid, no boost)"], _ = vt.run_walkforward(cfg, market, hmm, grid=small)
    wf_runs["Boost, walk-forward (small grid + boost 1/1.25/1.5/2 x 21/63/126d)"], picks["boost"] = vt.run_walkforward(
        cfg, market, hmm, grid=small | {"boost": [1.0, 1.25, 1.5, 2.0], "boost_days": [21, 63, 126]})
    rows = {"Default, fixed (re-entry on)": row_for(base.returns, base)}
    for n, res in wf_runs.items():
        rows[n] = row_for(res.returns, res)
    rows["SPX buy & hold"] = row_for(spy)
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nBoost picks by year:")
    print(picks["boost"].to_string())
    a, b = wf_runs["Boost, walk-forward (small grid + boost 1/1.25/1.5/2 x 21/63/126d)"].returns, wf_runs["Default, walk-forward (small grid, no boost)"].returns
    print("Bootstrap, boost WF minus no-boost WF (same small grid): " + " | ".join(
        f"{p}: {analytics.compare(a, b, a * 0, per)['diff']:+.3f} ({analytics.compare(a, b, a * 0, per)['ahead']:.0%})" for p, per in PERIODS[1:]))

    best = g["Calmar FULL"].idxmax()
    bcfg = cfg.but(boost=best[0], boost_days=best[1])
    bres = run(bcfg)
    W, scale, _ = vt.build_targets(cfg, market, hmm, return_parts=True)
    _, bscale, _ = vt.build_targets(bcfg, market, hmm, return_parts=True)
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(14, 12), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1.1], "hspace": 0.12})
    lines = [("Default: vol target 6% + HMM brake + HMM re-entry (fixed)", base.returns, "#1a7f37", "-"),
             ("Default (walk-forward)", wf_runs["Default, walk-forward (full grid)"].returns, "#1a7f37", ":"),
             (f"With post-stress boost {best[0]}x for {best[1]}d (fixed, best in-sample)", bres.returns, "#e4572e", "-"),
             ("SPX buy & hold", spy, MUTED, "-")]
    for n, r, col, ls in lines:
        c = 100000 * (1 + r).cumprod()
        m = metrics(r, (None, None))
        a1.plot(c.index, c, color=col, ls=ls, lw=1.4 if ls == "-" else 1.6,
                label=f"{n}: Sharpe {m['Sharpe']:.2f}, max DD {m['MaxDD']:.0%}, Calmar {m['Calmar']:.2f}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
        a2.plot(c.index, c / c.cummax() - 1, color=col, ls=ls, lw=0.9)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.legend(frameon=False, fontsize=8.5, loc="upper left")
    a1.set_title("Strategy equity (Sharpe rf = 0, next-open execution, costs and borrowing included)", loc="left", color=INK, fontsize=12)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.set_title("Drawdown from previous peak", loc="left", color=INK, fontsize=11)
    a3.plot(scale.index, scale, color="#1a7f37", lw=0.8, label="exposure, default")
    a3.plot(bscale.index, bscale, color="#e4572e", lw=0.7, alpha=0.8, label=f"exposure, with boost {best[0]}x / {best[1]}d")
    a3.fill_between(idx, 0, 1.6, where=braking.to_numpy(), color="#cf222e", alpha=0.15, lw=0, label="HMM brake on (target 3%)")
    a3.fill_between(idx, 0, 1.6, where=vt.boost_state(braking, best[1]).to_numpy(), color="#e4572e", alpha=0.08, lw=0, label="boost window")
    a3.set_ylim(0, 1.6)
    a3.set_title("Exposure (x)", loc="left", color=INK, fontsize=11)
    a3.legend(frameon=False, fontsize=8, loc="upper left", ncol=4)
    for ax in (a1, a2, a3):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.axvline(pd.Timestamp("2020-01-01"), color=INK, lw=0.8, ls=":")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    a3.xaxis.set_major_locator(mdates.YearLocator(2))
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    out = os.path.join(ROOT, "results", "strategy_default_reentry.png")
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor="white")
    g.to_csv(os.path.join(ROOT, "results", "post_stress_boost_grid.csv"))
    ev.to_csv(os.path.join(ROOT, "results", "post_stress_events.csv"), index=False)
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
