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
from qlab import analytics, signals
from qlab.portfolio.scaling import realized_vol
from qlab.strategies import catalog
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")

PERIODS = [("FULL", ("2007-02-01", None)), ("2007-2019", ("2007-02-01", "2019-12-31")),
           ("2020-now", ("2020-01-01", None)), ("OOS 2009-now", ("2009-01-01", None))]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
STRAT_COLOR = {"V7": "#1a7f37", "V6": "#8250df"}
ASSET_COLOR = {"SPY": "#2f6fdb", "QQQ": "#8ab4f8", "GLD": "#bf8700", "TLT": "#1a7f37", "XOM": "#cf222e", "CASH": "#d0d7de"}
BUY, CUT = "#1a7f37", "#cf222e"
MOVE = 0.10


def exposure_on(res):
    h = res.holdings
    return h.drop(columns="CASH").sum(axis=1).reindex(res.returns.index)


def stats_row(r, market, res=None):
    rf, spx = market.cash, market.ret["SPY"]
    row = {}
    for p, per in PERIODS:
        x = analytics.window(r, per)
        st = analytics.stats(x, x * 0)
        row |= {f"Sharpe {p}": st["Sharpe rf=0"], f"MaxDD {p}": st["MaxDD"], f"Calmar {p}": st["Calmar"], f"CAGR {p}": st["CAGR"]}
    x = analytics.window(r, PERIODS[0][1])
    ab = analytics.alpha_beta(x, spx, rf)
    row |= {"Vol": x.std() * np.sqrt(252), "Sharpe xs T-bill": analytics.sharpe(x - rf.reindex(x.index).fillna(0.0)),
            "alpha/yr": ab["alpha/yr"], "alpha t": ab["alpha t"], "beta": ab["beta"], "corr SPX": ab["corr"],
            "up capture": ab["up capture"], "down capture": ab["down capture"], "$100k ->": 100000 * (1 + x).prod(),
            "best year": (1 + x).groupby(x.index.year).prod().max() - 1, "worst year": (1 + x).groupby(x.index.year).prod().min() - 1}
    if res is not None:
        e = exposure_on(res)
        d = e.diff()
        row |= {"avg exposure": e.mean(), "days above 1x": (e > 1.0).mean(),
                "buys/yr (exposure +10pts in a day)": (d >= MOVE).sum() / (len(d) / 252),
                "cuts/yr (exposure -10pts in a day)": (d <= -MOVE).sum() / (len(d) / 252), "turnover/yr": res.turnover.mean() * 252}
    return row


def parts(name, cfg, market, hmm, idx):
    d = vt.direction(cfg, market).reindex(idx)
    base = vt.base_target(cfg, market, realized_vol(d, market.ret, cfg.vol_lookback)).reindex(idx)
    out = {"target": base.copy(), "dir_vol": realized_vol(d, market.ret, cfg.vol_lookback).reindex(idx)}
    if cfg.brake_mode == "smooth":
        f = vt.smooth_brake(cfg, hmm, idx)
        out["target"] = base * f
        out["risk_off"] = f < 0.75
        out["factor"] = f
        out["factor_label"] = "smooth brake: median HMM vol / HMM vol (floor 0.25)"
    else:
        b = vt.brake_state(cfg, hmm, idx)
        out["target"] = base.where(~b, base * cfg.brake_factor)
        out["risk_off"] = b
        out["factor"] = vt.reentry_ratio(cfg, market, hmm, idx) if cfg.reentry else pd.Series(1.0, index=idx)
        out["factor_label"] = "re-entry multiplier on vol estimate: min(1, HMM forecast / SPY 63d vol)"
    return out


def style(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.axvline(pd.Timestamp("2020-01-01"), color=INK, lw=0.7, ls=":")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def shade(ax, idx, mask, color="#cf222e", alpha=0.12):
    ax.fill_between(idx, 0, 1, where=mask.to_numpy(), transform=ax.get_xaxis_transform(), color=color, alpha=alpha, lw=0)


def dashboard(name, desc, res, row, p, market, hmm, spx, out, cap=1.5):
    idx = res.returns.index
    eq = 100000 * (1 + res.returns).cumprod()
    sp = 100000 * (1 + spx).cumprod()
    expo = exposure_on(res)
    dexp = expo.diff()
    buys, cuts = dexp[dexp >= MOVE].index, dexp[dexp <= -MOVE].index
    fig, axes = plt.subplots(6, 1, figsize=(15, 24), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1, 1.3, 1.2, 1.4, 0.9], "hspace": 0.16})
    a = axes[0]
    a.plot(idx, eq, color=STRAT_COLOR[name], lw=1.4, label=f"{name}: Sharpe {row['Sharpe FULL']:.2f}, max DD {row['MaxDD FULL']:.0%}, Calmar {row['Calmar FULL']:.2f}, CAGR {row['CAGR FULL']:.1%}, \\$100k → \\${eq.iloc[-1] / 1000:,.0f}k")
    a.plot(idx, sp, color=MUTED, lw=1.1, label=f"SPX: Sharpe 0.61, max DD -55%, Calmar 0.19, CAGR 10.5%, \\$100k → \\${sp.iloc[-1] / 1000:,.0f}k")
    a.scatter(buys, eq.reindex(buys), marker="^", s=22, color=BUY, zorder=3, label=f"buy: exposure up ≥10 pts in a day ({len(buys)})")
    a.scatter(cuts, eq.reindex(cuts), marker="v", s=22, color=CUT, zorder=3, label=f"cut: exposure down ≥10 pts in a day ({len(cuts)})")
    shade(a, idx, p["risk_off"])
    a.set_yscale("log")
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(a, f"{name} — {desc}\nEquity (log), red shading = HMM risk-off; Sharpe rf = 0, next-open execution, costs and borrowing included")

    a = axes[1]
    a.plot(idx, eq / eq.cummax() - 1, color=STRAT_COLOR[name], lw=0.9, label=name)
    a.plot(idx, sp / sp.cummax() - 1, color=MUTED, lw=0.8, label="SPX")
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.legend(frameon=False, fontsize=8.5, loc="lower left")
    style(a, "Drawdown from previous peak")

    a = axes[2]
    spy_vol = signals.realized_vol.compute(market.close["SPY"], 63).reindex(idx)
    strat_vol = res.returns.rolling(63).std() * np.sqrt(252)
    a.plot(idx, spy_vol, color=MUTED, lw=0.8, label="SPY realized vol (63d)")
    a.plot(idx, hmm["fvol"].reindex(idx).ffill(), color="#bf8700", lw=0.8, label="HMM vol forecast for SPY")
    a.plot(idx, p["dir_vol"], color="#2f6fdb", lw=0.8, label="5-asset mix realized vol (63d, before scaling)")
    a.plot(idx, strat_vol, color=STRAT_COLOR[name], lw=1.1, label=f"{name} realized vol (63d), avg {row['Vol']:.1%}")
    a.plot(idx, p["target"], color=INK, lw=0.9, ls="--", label="vol target after brake")
    a.set_ylim(0, 0.6)
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    style(a, "Volatility: market, HMM forecast, the mix, the strategy and its target")

    a = axes[3]
    a.plot(idx, expo, color=STRAT_COLOR[name], lw=0.9, label=f"total exposure (avg {row['avg exposure']:.2f}x)")
    a.plot(idx, p["factor"], color="#bf8700", lw=0.7, alpha=0.9, label=p["factor_label"])
    a.scatter(buys, expo.reindex(buys), marker="^", s=14, color=BUY, zorder=3)
    a.scatter(cuts, expo.reindex(cuts), marker="v", s=14, color=CUT, zorder=3)
    a.axhline(1.0, color=MUTED, lw=0.7, ls="--")
    a.axhline(cap, color=MUTED, lw=0.7, ls=":")
    shade(a, idx, p["risk_off"])
    a.set_ylim(0, cap + 0.1)
    a.legend(frameon=False, fontsize=8, loc="upper left")
    style(a, "Exposure (x): buys ▲ / cuts ▼; red shading = HMM risk-off")

    a = axes[4]
    h = res.holdings.reindex(idx)
    assets = [c for c in h.columns if c != "CASH"]
    pos = [h[c].clip(lower=0) for c in assets] + [h["CASH"].clip(lower=0)]
    a.stackplot(idx, *pos, colors=[ASSET_COLOR[c] for c in assets] + [ASSET_COLOR["CASH"]],
                labels=[f"{c} (avg {h[c].mean():.0%})" for c in assets] + [f"T-bills / cash (avg {h['CASH'].clip(lower=0).mean():.0%})"], lw=0)
    a.fill_between(idx, 0, h["CASH"].clip(upper=0), color="#82071e", alpha=0.7, lw=0, label="borrowed")
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.legend(frameon=False, fontsize=8, loc="upper left", ncol=4)
    style(a, "Holdings as share of portfolio (above 100% = borrowing)")

    a = axes[5]
    yr = (1 + res.returns).groupby(idx.year).prod() - 1
    ys = (1 + spx).groupby(idx.year).prod() - 1
    x = pd.to_datetime([f"{y}-07-01" for y in yr.index])
    a.bar(x - pd.Timedelta(days=80), yr.to_numpy(), width=150, color=STRAT_COLOR[name], label=name)
    a.bar(x + pd.Timedelta(days=80), ys.to_numpy(), width=150, color="#c9ccd1", label="SPX")
    for xi, v in zip(x, yr.to_numpy()):
        a.text(xi - pd.Timedelta(days=80), v + (0.01 if v >= 0 else -0.035), f"{v:.0%}", ha="center", fontsize=7, color=INK)
    a.axhline(0, color=INK, lw=0.7)
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.legend(frameon=False, fontsize=8.5, loc="lower left")
    style(a, "Calendar-year returns")
    a.xaxis.set_major_locator(mdates.YearLocator(1))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.setp(a.get_xticklabels(), rotation=0, fontsize=7.5)
    fig.savefig(out, dpi=105, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    pd.options.display.width = 260
    refresh = os.environ.get("DATA_OFFLINE") != "1"
    market, hmm = vt.load(vt.Config(), refresh=refresh)
    runs, rows, pp = {}, {}, {}
    for name, (module, cfg, desc) in catalog.STRATEGIES.items():
        runs[name] = module.run(cfg, market, hmm)
        rows[name] = stats_row(runs[name].returns, market, runs[name])
    wf = vt.run_walkforward(catalog.STRATEGIES["V7"][1], market, hmm)[0]
    rows["V7 (walk-forward)"] = stats_row(wf.returns, market, wf)
    idx = runs["V7"].returns.index
    spx = market.ret["SPY"].reindex(idx)
    rows["SPX buy & hold"] = stats_row(spx, market)
    tab = pd.DataFrame(rows).T
    for name, (_, _, desc) in catalog.STRATEGIES.items():
        print(f"{name}: {desc}")
    print(tab.T.to_string(float_format=lambda v: f"{v:,.3f}"))
    a, b = runs["V6"].returns, runs["V7"].returns
    print("\nBootstrap, V6 minus V7 Sharpe (share of 5000 paths ahead): " + " | ".join(
        f"{p}: {analytics.compare(a, b, a * 0, per)['diff']:+.3f} ({analytics.compare(a, b, a * 0, per)['ahead']:.0%})" for p, per in PERIODS[:3]))

    for name, (module, cfg, desc) in catalog.STRATEGIES.items():
        pp[name] = parts(name, cfg, market, hmm, idx)
        out = os.path.join(ROOT, "results", f"{name}_dashboard.png")
        dashboard(name, desc, runs[name], rows[name], pp[name], market, hmm, spx, out, cfg.max_exposure)
        e = exposure_on(runs[name])
        d = e.diff()
        ev = pd.DataFrame({"exposure before": e.shift(1), "exposure after": e, "change": d,
                           "risk-off": pp[name]["risk_off"], "HMM p_stress": hmm["p_stress"].reindex(idx).ffill(), "HMM vol forecast": hmm["fvol"].reindex(idx).ffill()})
        ev = ev[d.abs() >= MOVE]
        ev.insert(0, "action", np.where(ev["change"] > 0, "buy", "cut"))
        ev.to_csv(os.path.join(ROOT, "results", f"{name}_buys_cuts.csv"))
        print(f"\n{name}: {len(ev)} buys/cuts (exposure moved ≥10 pts in a day); last 6:")
        print(ev.tail(6).to_string(float_format=lambda v: f"{v:.2f}"))
        print(f"Chart: {out}")

    for t in [float(a) for a in sys.argv[1:]]:
        name = f"V7 at {t:.1%}"
        cfg = catalog.STRATEGIES["V7"][1].but(target_vol=t)
        res = vt.run(cfg, market, hmm)
        row = stats_row(res.returns, market, res)
        print(f"\n{name}: Sharpe {row['Sharpe FULL']:.3f}, MaxDD {row['MaxDD FULL']:.1%}, Calmar {row['Calmar FULL']:.3f}, CAGR {row['CAGR FULL']:.1%} "
              f"(after 2020 {row['CAGR 2020-now']:.1%}), alpha {row['alpha/yr']:.1%}, beta {row['beta']:.2f}, avg exposure {row['avg exposure']:.2f}x")
        STRAT_COLOR[name] = "#bf8700"
        out = os.path.join(ROOT, "results", f"V7_{t * 100:g}pct_dashboard.png")
        desc = catalog.STRATEGIES["V7"][2].replace("9% vol target", f"{t:.1%} vol target")
        dashboard(name, desc, res, row, parts(name, cfg, market, hmm, idx), market, hmm, spx, out, cfg.max_exposure)
        print(f"Chart: {out}")

    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(14, 12), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1], "hspace": 0.12})
    for name, res in runs.items():
        c = 100000 * (1 + res.returns).cumprod()
        r = rows[name]
        a1.plot(c.index, c, color=STRAT_COLOR[name], lw=1.4, label=f"{name}: Sharpe {r['Sharpe FULL']:.2f}, max DD {r['MaxDD FULL']:.0%}, Calmar {r['Calmar FULL']:.2f}, alpha {r['alpha/yr']:.1%}, beta {r['beta']:.2f}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
        a2.plot(c.index, c / c.cummax() - 1, color=STRAT_COLOR[name], lw=0.9)
        a3.plot(res.returns.index, exposure_on(res), color=STRAT_COLOR[name], lw=0.8, label=f"{name} exposure")
    c = 100000 * (1 + wf.returns).cumprod()
    a1.plot(c.index, c, color=STRAT_COLOR["V7"], ls=":", lw=1.6, label=f"V7 walk-forward: Sharpe {rows['V7 (walk-forward)']['Sharpe FULL']:.2f}, max DD {rows['V7 (walk-forward)']['MaxDD FULL']:.0%}, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
    c = 100000 * (1 + spx).cumprod()
    a1.plot(c.index, c, color=MUTED, lw=1.1, label=f"SPX: Sharpe 0.61, max DD -55%, \\$100k → \\${c.iloc[-1] / 1000:,.0f}k")
    a2.plot(c.index, c / c.cummax() - 1, color=MUTED, lw=0.8)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.legend(frameon=False, fontsize=8.5, loc="upper left")
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a3.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(a1, "V7 (best) vs V6 (second best) vs SPX (Sharpe rf = 0)")
    style(a2, "Drawdown from previous peak")
    style(a3, "Exposure (x)")
    a3.xaxis.set_major_locator(mdates.YearLocator(2))
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    out = os.path.join(ROOT, "results", "strategies.png")
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor="white")
    tab.to_csv(os.path.join(ROOT, "results", "strategies.csv"))
    print(f"\nComparison chart: {out}")


if __name__ == "__main__":
    main()
