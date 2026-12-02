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
from qlab.strategies import catalog
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")

SPLITS = [("2007-2015", ("2007-02-01", "2015-12-31")), ("2016-now", ("2016-01-01", None)),
          ("2007-2019", ("2007-02-01", "2019-12-31")), ("2020-now", ("2020-01-01", None)), ("FULL", ("2007-02-01", None))]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"


def st(r, per):
    x = analytics.window(r, per).dropna()
    s = analytics.stats(x, x * 0)
    return {"CAGR": s["CAGR"], "Sharpe": s["Sharpe rf=0"], "MaxDD": s["MaxDD"], "Calmar": s["Calmar"], "Vol": x.std() * np.sqrt(252)}


def main():
    pd.options.display.width = 260
    fmt = lambda v: f"{v:.3f}"
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=False)
    v7 = vt.run(cfg, market, hmm)
    v6 = catalog.run("V6", market, hmm)
    idx = v7.returns.index
    spx = market.ret["SPY"].reindex(idx)
    cash = market.cash.reindex(idx).fillna(0.0)
    w = v7.returns.std() / spx.std()
    spx_same_vol = w * spx + (1 - w) * cash
    mix = engine.run(vt.direction(cfg, market), market, cfg.execution, cfg.band_pct / len(cfg.assets), cfg.cost_bps).returns

    print("=== 1. Before vs after 2015: returns and risk-adjusted performance ===")
    series = {"V7": v7.returns, "V6": v6.returns, "SPX": spx,
              f"SPX at V7's risk ({w:.0%} SPX + {1 - w:.0%} T-bills)": spx_same_vol,
              "5-asset inverse-vol mix at 1x (no vol target, no HMM)": mix, "T-bills": cash}
    rows = {}
    for n, r in series.items():
        for p, per in SPLITS:
            rows[(n, p)] = st(r, per)
    print(pd.DataFrame(rows).T.unstack(1).swaplevel(axis=1).sort_index(axis=1, level=0)
          [[(p, m) for p, _ in SPLITS[:2] + SPLITS[3:4] for m in ("CAGR", "Sharpe", "MaxDD", "Vol")]].to_string(float_format=fmt))

    print("\n=== 2. Where V7's return comes from (average yearly contribution, % of portfolio) ===")
    c = v7.contrib.reindex(idx)
    att = {}
    for p, per in SPLITS[:2] + SPLITS[3:4]:
        x = analytics.window(c, per)
        att[p] = x.mean() * 252
    att = pd.DataFrame(att)
    att.loc["total"] = att.sum()
    print(att.to_string(float_format=lambda v: f"{v:+.2%}"))
    print("\nAverage holdings (share of portfolio):")
    h = v7.holdings.reindex(idx)
    print(pd.DataFrame({p: analytics.window(h, per).mean() for p, per in SPLITS[:2] + SPLITS[3:4]}).to_string(float_format=lambda v: f"{v:.0%}"))
    print("\nStand-alone yearly return of each asset (CAGR):")
    rows = {}
    for a in list(cfg.assets):
        rows[a] = {p: st(market.ret[a].reindex(idx), per)["CAGR"] for p, per in SPLITS[:2] + SPLITS[3:4]}
    rows["T-bills"] = {p: st(cash, per)["CAGR"] for p, per in SPLITS[:2] + SPLITS[3:4]}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.1%}"))
    e = v7.exposure.reindex(idx)
    print("\nExposure and brake:", " | ".join(f"{p}: avg exposure {analytics.window(e, per).mean():.2f}x, brake on {analytics.window(vt.brake_state(cfg, hmm, idx).astype(float), per).mean():.0%} of days"
                                          for p, per in SPLITS[:2] + SPLITS[3:4]))

    print("\n=== 3. TLT re-entry quirk: fixes tested on V7 ===")
    fixes = {
        "V7 (current)": cfg,
        "Bond rule switches only at month-end": cfg.but(bond_monthly=True),
        "Bond rule needs 5 days in a row": cfg.but(bond_persist=5),
        "Bond rule needs 10 days in a row": cfg.but(bond_persist=10),
        "No exposure increase while P(stress) > 10%": cfg.but(no_buy_pstress=0.10),
        "No exposure increase while P(stress) > 5%": cfg.but(no_buy_pstress=0.05),
        "No exposure increase while P(stress) > 25%": cfg.but(no_buy_pstress=0.25),
        "5-day bond rule + no increase while P(stress) > 10%": cfg.but(bond_persist=5, no_buy_pstress=0.10),
    }
    rows, runs = {}, {}
    for n, c_ in fixes.items():
        runs[n] = engine.run(vt.build_targets(c_, market, hmm), market, c_.execution, c_.band_pct / len(c_.assets), c_.cost_bps)
        row = {}
        for p, per in [SPLITS[4], SPLITS[2], SPLITS[3]]:
            s = st(runs[n].returns, per)
            row |= {f"Sharpe {p}": s["Sharpe"], f"MaxDD {p}": s["MaxDD"], f"Calmar {p}": s["Calmar"]}
        row |= {"CAGR": st(runs[n].returns, SPLITS[4][1])["CAGR"], "turnover/yr": runs[n].turnover.mean() * 252}
        rows[n] = row
    print(pd.DataFrame(rows).T.to_string(float_format=fmt))
    print("\nBootstrap vs current V7 (Sharpe difference, share of 5000 paths ahead):")
    b = runs["V7 (current)"].returns
    for n in list(fixes)[1:]:
        a = runs[n].returns
        print(f"  {n:52s} " + " | ".join(f"{p}: {analytics.compare(a, b, a * 0, per)['diff']:+.3f} ({analytics.compare(a, b, a * 0, per)['ahead']:.0%})" for p, per in [SPLITS[2], SPLITS[3], SPLITS[4]]))
    print("\nTLT switches per year:", {n: round(float(vt.direction(c_, market)["TLT"].gt(0).astype(int).diff().abs().sum() / (len(idx) / 252)), 1) for n, c_ in list(fixes.items())[:4]})

    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(14, 12), sharex=True, gridspec_kw={"height_ratios": [1.6, 1, 1], "hspace": 0.14})
    for n, r, col in [("V7", v7.returns, "#1a7f37"), ("SPX", spx, MUTED), (f"SPX at V7's risk ({w:.0%} SPX + T-bills)", spx_same_vol, "#2f6fdb")]:
        cum = 100000 * (1 + r).cumprod()
        a1.plot(cum.index, cum, color=col, lw=1.3, label=n)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    a1.set_title("V7 vs SPX vs SPX scaled down to V7's risk", loc="left", color=INK, fontsize=12)
    rel = (1 + v7.returns).cumprod() / (1 + spx).cumprod()
    rel2 = (1 + v7.returns).cumprod() / (1 + spx_same_vol).cumprod()
    a2.plot(rel.index, rel, color=MUTED, lw=1.1, label="V7 / SPX (rising = V7 ahead)")
    a2.plot(rel2.index, rel2, color="#2f6fdb", lw=1.1, label="V7 / SPX at the same risk")
    a2.axhline(1, color=INK, lw=0.7)
    a2.legend(frameon=False, fontsize=9, loc="upper left")
    a2.set_title("Relative performance (growth of V7 divided by growth of the benchmark)", loc="left", color=INK, fontsize=11)
    for n, r, col in [("V7", v7.returns, "#1a7f37"), ("SPX", spx, MUTED)]:
        a3.plot(r.index, r.rolling(756).mean() / r.rolling(756).std() * np.sqrt(252), color=col, lw=1.1, label=f"{n} rolling 3-year Sharpe")
    a3.legend(frameon=False, fontsize=9, loc="upper left")
    a3.set_title("Rolling 3-year Sharpe (rf = 0)", loc="left", color=INK, fontsize=11)
    for ax in (a1, a2, a3):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.axvline(pd.Timestamp("2016-01-01"), color=INK, lw=0.8, ls=":")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    a3.xaxis.set_major_locator(mdates.YearLocator(2))
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    out = os.path.join(ROOT, "results", "after_2015.png")
    fig.savefig(out, dpi=120, bbox_inches="tight", facecolor="white")
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
