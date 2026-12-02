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
from qlab.strategies import hmm_vol_bands as strat

warnings.filterwarnings("ignore")

BIG = 0.05
COLORS = {"SPY": "#2f6fdb", "QQQ": "#7a5af8", "GLD": "#c99a06", "TLT": "#1f9e89", "XOM": "#e4572e"}
INK, MUTED, GRID, BUY, SELL = "#1f2328", "#6e7781", "#d8dee4", "#1a7f37", "#cf222e"


def attribution(res, market, cfg):
    c = res.contrib.copy()
    pos = res.holdings["CASH"].shift(1).reindex(c.index) >= 0
    c["Cash interest (BIL)"] = c["CASH"].where(pos, 0.0)
    c["Borrowing cost"] = c["CASH"].where(~pos, 0.0)
    c["Trading costs"] = c.pop("COSTS")
    c = c.drop(columns="CASH")
    gap = (res.returns - c.sum(axis=1)).abs().max()
    print(f"[check] daily contributions add up to the daily return: max gap {gap:.1e}")
    return c


def classify(res, exposure, bonds_ok):
    t = res.trades
    gross_change = exposure.diff().fillna(0) != 0
    bond_change = bonds_ok.astype(int).diff().fillna(0) != 0
    prev_gross = exposure.shift(1)
    rows = []
    for d in t.index[(t.abs() > 0).any(axis=1)]:
        lag = t.index.get_loc(d) - 1
        sig_day = t.index[lag] if lag >= 0 else d
        if gross_change.get(sig_day, False):
            reason = f"exposure {prev_gross[sig_day]:.1f}x -> {exposure[sig_day]:.1f}x"
        elif bond_change.get(sig_day, False):
            reason = "TLT bond rule " + ("on" if bonds_ok[sig_day] else "off")
        else:
            reason = "drift rebalance"
        before = res.holdings.loc[d, t.columns] - t.loc[d]
        after = res.holdings.loc[d, t.columns]
        for a in t.columns:
            if t.loc[d, a] != 0:
                rows.append({"date": d.date(), "asset": a, "reason": reason, "traded": t.loc[d, a],
                             "held before": before[a], "held after": after[a],
                             "gross after": after.sum()})
    return pd.DataFrame(rows)


def main():
    pd.options.display.width = 240
    cfg = strat.Config()
    market, hmm = strat.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    res = strat.run(cfg, market, hmm)
    W = strat.build_targets(cfg, market, hmm)
    idx = W.index
    assets = list(cfg.assets)
    exposure = W.sum(axis=1)
    target_exposure = pd.Series(np.select([exposure < 0.75, exposure > 1.2], [0.5, 1.5], 1.0), index=idx)
    bonds_ok = signals.bond_rule.compute(market.ret).reindex(idx).fillna(False)
    fvol = hmm["fvol"].reindex(idx).ffill()
    years = len(res.returns) / 252

    log = classify(res, target_exposure, bonds_ok)
    log.to_csv(os.path.join(ROOT, "results", "rule_g_trades.csv"), index=False)

    vol = signals.realized_vol.compute(market.close[assets]).reindex(idx)
    H = res.holdings
    t = res.trades
    summary = pd.DataFrame({
        "asset vol (ann.)": market.ret[assets].reindex(idx).std() * np.sqrt(252),
        "avg held": H[assets].mean(),
        "min held": H[assets].min(),
        "max held": H[assets].max(),
        "trades (all)": (t.abs() > 0).sum(),
        f"big trades (>= {BIG:.0%})": (t.abs() >= BIG).sum(),
        "buys": (t > 0).sum(), "sells": (t < 0).sum(),
        "traded per yr": t.abs().sum() / years,
    })
    print("=== Assets, volatility and trades, rule G 2007-now (next-open execution) ===")
    print(summary.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"Trades in total: {(t.abs() > 0).sum().sum()} on {(t.abs() > 0).any(axis=1).sum()} days; "
          f"big trades: {(t.abs() >= BIG).sum().sum()}")
    print("\nTrades by reason:")
    print(log.groupby("reason").agg(trades=("asset", "size"), days=("date", "nunique"),
                                    avg_size=("traded", lambda x: x.abs().mean())).sort_values("trades", ascending=False)
          .to_string(float_format=lambda x: f"{x:.3f}"))

    big = log[log["traded"].abs() >= BIG]
    events = big.pivot_table(index=["date", "reason"], columns="asset", values="held after", aggfunc="first")
    events = events.reindex(columns=assets)
    gross = big.groupby(["date", "reason"])["gross after"].first()
    events["gross after"] = gross
    print(f"\n=== Every big trade day: what we held right after the trade (share of equity; blank = asset not traded) ===")
    print(events.to_string(float_format=lambda x: f"{x:.1%}", na_rep=""))

    contrib = attribution(res, market, cfg)
    print("\n=== Return attribution: average contribution per year (percentage points of portfolio return) ===")
    ann = contrib.sum() / years
    print(ann.sort_values().to_string(float_format=lambda x: f"{x:+.2%}"))
    print(f"Sum: {ann.sum():+.2%} per year (simple average of daily returns); compounded CAGR "
          f"{analytics.stats(res.returns, res.returns * 0)['CAGR']:.2%} (gap = volatility drag from compounding)")

    by_year = contrib.groupby(contrib.index.year).sum()
    actual = (1 + res.returns).groupby(res.returns.index.year).prod() - 1
    by_year["TOTAL"] = by_year.sum(axis=1)
    by_year["actual return"] = actual
    print("\nContribution by year (percentage points):")
    print(by_year.to_string(float_format=lambda x: f"{x * 100:+.1f}"))

    print("\nWhat hurt most: the 10 worst calendar months and who caused them (pp):")
    m = contrib.groupby(contrib.index.to_period("M")).sum()
    m["TOTAL"] = m.sum(axis=1)
    worst = m.nsmallest(10, "TOTAL")
    print(worst.to_string(float_format=lambda x: f"{x * 100:+.1f}"))

    print("\nAsset return while held vs while not held, and in the strategy's drawdowns:")
    curve = (1 + res.returns).cumprod()
    in_dd = (curve / curve.cummax() - 1) < -0.08
    rows = {}
    for a in assets:
        c = contrib[a]
        rows[a] = {"contribution in DD > 8% (pp, total)": c[in_dd].sum(),
                   "contribution otherwise (pp, total)": c[~in_dd].sum(),
                   "worst year": str(by_year[a].idxmin()), "worst year pp": by_year[a].min()}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x * 100:+.1f}" if isinstance(x, float) else x))

    plot(market, res, fvol, vol, assets, cfg, big)


def plot(market, res, fvol, vol, assets, cfg, big):
    idx = res.holdings.index
    H = res.holdings
    t = res.trades
    gross = H[assets].sum(axis=1)
    fig, axes = plt.subplots(len(assets) + 1, 3, figsize=(20, 22), sharex=True,
                             gridspec_kw={"width_ratios": [1.3, 1, 1], "hspace": 0.28, "wspace": 0.14})
    a0, a1, a2 = axes[0]
    spy = market.close["SPY"].reindex(idx)
    a0.plot(idx, spy, color=INK, lw=1)
    a0.set_yscale("log")
    a0.fill_between(idx, spy.min() * 0.95, spy.max() * 1.05, where=gross > 1.2, color=BUY, alpha=0.15, lw=0, step="post")
    a0.fill_between(idx, spy.min() * 0.95, spy.max() * 1.05, where=gross < 0.75, color=SELL, alpha=0.13, lw=0, step="post")
    a0.set_title("SPX (SPY); green = 1.5x, red = 0.5x", loc="left", fontsize=11, color=INK)
    a1.step(idx, gross, color=INK, lw=1, where="post")
    a1.axhline(1, color=MUTED, ls="--", lw=0.8)
    a1.set_ylim(0, 1.6)
    a1.set_title("Portfolio gross exposure", loc="left", fontsize=11, color=INK)
    a2.plot(idx, fvol, color="#8250df", lw=1, label="HMM forecast (SPY)")
    a2.axhline(cfg.cut_line, color=SELL, ls="--", lw=0.8)
    a2.axhline(cfg.buy_line, color=MUTED, ls="--", lw=0.8)
    a2.set_ylim(0, 0.9)
    a2.set_title("HMM vol forecast; lines 20% / 30%", loc="left", fontsize=11, color=INK)

    for row, a in enumerate(assets, start=1):
        c = COLORS[a]
        px = market.close[a].reindex(idx)
        ax, axh, axv = axes[row]
        ax.plot(idx, px, color=c, lw=1)
        ax.set_yscale("log")
        small = t.index[(t[a].abs() > 0) & (t[a].abs() < BIG)]
        bb = t.index[(t[a] >= BIG)]
        bs = t.index[(t[a] <= -BIG)]
        ax.scatter(small, px.reindex(small), s=4, color=MUTED, alpha=0.5, lw=0, zorder=2, label="small rebalance")
        ax.scatter(bb, px.reindex(bb), marker="^", s=40, color=BUY, edgecolor="white", lw=0.6, zorder=3, label="big buy")
        ax.scatter(bs, px.reindex(bs), marker="v", s=40, color=SELL, edgecolor="white", lw=0.6, zorder=3, label="big sell")
        ax.set_title(f"{a}: price and trades", loc="left", fontsize=11, color=INK)
        axh.fill_between(idx, 0, H[a], color=c, alpha=0.35, lw=0, step="post")
        axh.step(idx, H[a], color=c, lw=0.9, where="post")
        axh.scatter(bb, H[a].reindex(bb), marker="^", s=30, color=BUY, edgecolor="white", lw=0.5, zorder=3)
        axh.scatter(bs, H[a].reindex(bs), marker="v", s=30, color=SELL, edgecolor="white", lw=0.5, zorder=3)
        axh.set_ylim(0, 0.42)
        axh.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        axh.set_title(f"{a}: held (share of equity), avg {H[a].mean():.0%}", loc="left", fontsize=11, color=INK)
        axv.plot(idx, vol[a], color=c, lw=0.9)
        axv.axhline(vol[a].mean(), color=MUTED, ls="--", lw=0.8)
        axv.set_ylim(0, min(1.0, vol[a].quantile(0.995) * 1.1))
        axv.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        axv.set_title(f"{a}: 20-day realized vol, avg {vol[a].mean():.0%}", loc="left", fontsize=11, color=INK)
        if row == 1:
            ax.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axes.ravel():
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(mdates.YearLocator(3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    out = os.path.join(ROOT, "results", "rule_g_assets_trades.png")
    fig.savefig(out, dpi=110, bbox_inches="tight", facecolor="white")
    print(f"\nChart: {out}\nTrade log: {os.path.join(ROOT, 'results', 'rule_g_trades.csv')}")


if __name__ == "__main__":
    main()
