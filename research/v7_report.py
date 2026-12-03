import base64
import io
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
from scipy import stats as sps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qlab import analytics, engine
from qlab.strategies import catalog
from qlab.strategies import vol_target as vt
import report_strategies as rs

warnings.filterwarnings("ignore")

PERIODS = [("2007-now", ("2007-02-01", None)), ("2007-2019", ("2007-02-01", "2019-12-31")), ("2020-now", ("2020-01-01", None))]
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
COL = {"V7": "#1a7f37", "V7 walk-forward": "#1a7f37", "V7 at 6%": "#2f6fdb", "V6": "#8250df", "SPX": MUTED}
SLICES = {
    "Vol lookback x weight lookback": ("vol_lookback", [20, 42, 63, 126], "weight_lookback", [21, 42, 63, 126, 252]),
    "Brake on x brake off": ("brake_on", [0.3, 0.4, 0.5, 0.6, 0.7], "brake_off", [0.02, 0.04, 0.06, 0.10, 0.25]),
    "Brake strength x max exposure": ("brake_factor", [0.25, 0.4, 0.5, 0.6, 0.75], "max_exposure", [1.5, 1.75, 2.0, 2.5]),
    "Bond threshold x bond window": ("bond_enter", [0.0, -0.1, -0.15, -0.2, -0.25, -0.3, -0.35, -0.4], "bond_window", [42, 63, 126]),
    "Re-entry window x floor": ("reentry_window", [42, 63, 126], "reentry_floor", [0.0, 0.5, 0.7]),
    "Vol target x vol lookback": ("target_vol", [0.06, 0.07, 0.08, 0.09, 0.10, 0.12], "vol_lookback", [42, 63, 126]),
}
N_MC, BLOCK = 5000, 21
SHOCK = {"SPY": 1.0, "QQQ": 1.25, "XOM": 1.0, "GLD": 0.0, "TLT": -0.15}


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return '<img src="data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode() + '">'


def style(ax, title=None):
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def pct(v, d=1):
    return "" if pd.isna(v) else f"{v * 100:.{d}f}%"


def table(df, fmt=None, index=True):
    fmt = fmt or {}
    head = "".join(f"<th>{c}</th>" for c in ([df.index.name or ""] if index else []) + list(df.columns))
    rows = []
    for i, r in df.iterrows():
        cells = [f"<td class='l'>{i}</td>"] if index else []
        for c, v in r.items():
            f = fmt.get(c, fmt.get("*"))
            cells.append(f"<td>{f(v) if (f and not (isinstance(v, float) and np.isnan(v))) else ('' if isinstance(v, float) and np.isnan(v) else v)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def period_stats(r, rf, spx):
    out = {}
    for p, per in PERIODS:
        x = analytics.window(r, per).dropna()
        s = analytics.stats(x, x * 0)
        out[p] = {"CAGR": s["CAGR"], "Sharpe": s["Sharpe rf=0"], "Max drawdown": s["MaxDD"], "Calmar": s["Calmar"],
                  "Volatility": x.std() * np.sqrt(252), "$100k became": 100000 * (1 + x).prod()}
    return out


def sharpe_tests(x, bench):
    x = x.dropna().to_numpy()
    n, sr = len(x), x.mean() / x.std(ddof=1)
    g3, g4 = sps.skew(x), sps.kurtosis(x, fisher=False)
    se = np.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) / (n - 1))
    t, p = sps.ttest_1samp(x, 0.0, alternative="greater")
    out = {"t-stat (mean return > 0)": t, "p-value": p, "Sharpe Z-score": sr / se,
           "Sharpe 95% range": f"{(sr - 1.96 * se) * np.sqrt(252):.2f} to {(sr + 1.96 * se) * np.sqrt(252):.2f}",
           "P(true Sharpe > 0)": sps.norm.cdf(sr / se)}
    if bench is not None:
        a, b = pd.Series(x), bench
        y = b.dropna().to_numpy()[-n:] if len(b.dropna()) >= n else None
        if y is not None:
            s2 = y.mean() / y.std(ddof=1)
            rho = np.corrcoef(x, y)[0, 1]
            v = (2 - 2 * rho + 0.5 * (sr ** 2 + s2 ** 2 - 2 * sr * s2 * rho ** 2)) / n
            z = (sr - s2) / np.sqrt(v)
            out |= {"Z-score, Sharpe vs SPX": z, "p-value vs SPX": 1 - sps.norm.cdf(z)}
    return out, sr, se


def main():
    pd.options.display.width = 220
    refresh = os.environ.get("DATA_OFFLINE") != "1"
    cfg = catalog.STRATEGIES["V7"][1]
    v6cfg = catalog.STRATEGIES["V6"][1]
    market, hmm = vt.load(cfg, refresh=refresh)
    rf = market.cash
    run = lambda c: engine.run(vt.build_targets(c, market, hmm), market, c.execution, c.band_pct / len(c.assets), c.cost_bps)

    print("running V7, V7 at 6%, V6, walk-forward ...")
    res = {"V7": run(cfg), "V7 at 6%": run(cfg.but(target_vol=0.06)), "V6": run(v6cfg)}
    wf_res, picks = vt.run_walkforward(cfg, market, hmm)
    idx = res["V7"].returns.index
    spx = market.ret["SPY"].reindex(idx)
    rets = {"V7": res["V7"].returns, "V7 walk-forward": wf_res.returns.reindex(idx).fillna(0.0), "V7 at 6%": res["V7 at 6%"].returns,
            "V6": res["V6"].returns, "SPX": spx}
    H = res["V7"].holdings.reindex(idx)
    expo = H.drop(columns="CASH").sum(axis=1)
    W, scale, vol = vt.build_targets(cfg, market, hmm, return_parts=True)
    sec = []

    # ---------- headline ----------
    ps = {n: period_stats(r, rf, spx) for n, r in rets.items()}
    head = pd.DataFrame({n: {"CAGR": ps[n]["2007-now"]["CAGR"], "Sharpe (rf = 0)": ps[n]["2007-now"]["Sharpe"], "Max drawdown": ps[n]["2007-now"]["Max drawdown"],
                             "Calmar": ps[n]["2007-now"]["Calmar"], "Volatility": ps[n]["2007-now"]["Volatility"], "$100k became (NAV)": ps[n]["2007-now"]["$100k became"],
                             "CAGR 2007-2019": ps[n]["2007-2019"]["CAGR"], "Sharpe 2007-2019": ps[n]["2007-2019"]["Sharpe"], "Max DD 2007-2019": ps[n]["2007-2019"]["Max drawdown"],
                             "CAGR 2020-now": ps[n]["2020-now"]["CAGR"], "Sharpe 2020-now": ps[n]["2020-now"]["Sharpe"], "Max DD 2020-now": ps[n]["2020-now"]["Max drawdown"],
                             "Calmar 2020-now": ps[n]["2020-now"]["Calmar"]} for n in rets})
    fmt_rows = lambda i, v: (f"${v:,.0f}" if i.startswith("$") else (f"{v:.2f}" if i.startswith(("Sharpe", "Calmar")) else pct(v)))
    head_fmt = head.copy().astype(object)
    for i in head.index:
        for c in head.columns:
            head_fmt.loc[i, c] = fmt_rows(i, head.loc[i, c])
    kp = ps["V7"]["2007-now"]
    cards = "".join(f"<div class='card'><div class='k'>{k}</div><div class='v'>{v}</div><div class='s'>{s}</div></div>" for k, v, s in [
        ("CAGR", pct(kp["CAGR"]), f"SPX {pct(ps['SPX']['2007-now']['CAGR'])}"),
        ("Sharpe (rf = 0)", f"{kp['Sharpe']:.2f}", f"SPX {ps['SPX']['2007-now']['Sharpe']:.2f}"),
        ("Max drawdown", pct(kp["Max drawdown"]), f"SPX {pct(ps['SPX']['2007-now']['Max drawdown'])}"),
        ("Calmar", f"{kp['Calmar']:.2f}", f"SPX {ps['SPX']['2007-now']['Calmar']:.2f}"),
        ("$100k became", f"${kp['$100k became'] / 1000:,.0f}k", f"SPX ${ps['SPX']['2007-now']['$100k became'] / 1000:,.0f}k"),
        ("Walk-forward Sharpe", f"{ps['V7 walk-forward']['2007-now']['Sharpe']:.2f}", "settings from past data only")])
    sec.append(("Summary", f"<div class='cards'>{cards}</div>" + table(head_fmt) +
                "<p class='note'>V7 = 9% target (the chosen setting). V7 at 6% = the earlier, lower-risk target. V7 walk-forward = settings re-chosen each January from past data only "
                "(the honest estimate). V6 = the second-best design. All: next-open execution, 5 bps costs, borrowing at T-bill + 2.25%.</p>"))

    # ---------- how it works ----------
    sec.append(("How V7 works", """<ol>
<li><b>Direction.</b> SPY, QQQ, GLD, TLT and XOM, each weighted by 1 / its 63-day volatility, refreshed at each month-end. Calmer assets get more weight. XOM is capped at 5% of the account.</li>
<li><b>Bond rule.</b> TLT is held only while its 63-day correlation with SPY is below -0.25, so only when it clearly hedges stocks.</li>
<li><b>Size.</b> Exposure = 9% target volatility / the mix's 63-day volatility, capped at 2x. Money not invested sits in T-bills (BIL); above 1x the account borrows.</li>
<li><b>HMM brake.</b> A 3-state Gaussian HMM on SPY's daily return and 20-day volatility, refit monthly on past data only. When P(stress) rises above 50%, the target is halved (to 4.5%) until P(stress) falls below 4%.</li>
<li><b>HMM re-entry.</b> When the HMM's volatility forecast is below SPY's 63-day volatility, the volatility estimate is scaled down by that ratio, so exposure comes back sooner after a crisis.</li>
<li><b>Execution.</b> Signals use day t's close; orders fill at day t+1's open. A position is traded only if it is more than 0.6% of the account away from its target.</li>
</ol>"""))

    # ---------- equity + drawdown ----------
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.08})
    for n, r in rets.items():
        c = 100000 * (1 + r).cumprod()
        ls = ":" if n == "V7 walk-forward" else "-"
        a1.plot(c.index, c, color=COL[n], ls=ls, lw=1.6 if n == "V7" else 1.1, label=f"{n}: ${c.iloc[-1] / 1000:,.0f}k")
        if n in ("V7", "V7 at 6%", "SPX"):
            a2.plot(c.index, c / c.cummax() - 1, color=COL[n], lw=0.9, label=n)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.legend(frameon=False, fontsize=9, loc="lower left")
    style(a1, "Equity (NAV of $100k, log scale)")
    style(a2, "Drawdown from previous peak")
    a2.xaxis.set_major_locator(mdates.YearLocator(2))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    c = (1 + rets["V7"]).cumprod()
    dd = c / c.cummax() - 1
    eps, used = [], pd.Series(False, index=idx)
    for _ in range(8):
        tr = dd.where(~used).idxmin()
        pk = c.loc[:tr].idxmax()
        after = c.loc[tr:][c.loc[tr:] >= c.loc[pk]]
        rec = after.index[0] if len(after) else None
        eps.append({"peak": pk.date(), "trough": tr.date(), "recovered": rec.date() if rec is not None else "not yet", "drawdown": dd.loc[tr],
                    "days to trough": (tr - pk).days, "days to recover": (rec - tr).days if rec is not None else np.nan,
                    "SPX same dates": (1 + spx.loc[pk:tr]).prod() - 1, "exposure at peak": expo.loc[pk]})
        used.loc[pk:(rec if rec is not None else idx[-1])] = True
    eps = pd.DataFrame(eps).set_index("peak")
    yr = pd.DataFrame({"V7 return": (1 + rets["V7"]).groupby(idx.year).prod() - 1,
                       "V7 max DD": rets["V7"].groupby(idx.year).apply(lambda x: ((1 + x).cumprod() / (1 + x).cumprod().cummax() - 1).min()),
                       "V7 at 6% return": (1 + rets["V7 at 6%"]).groupby(idx.year).prod() - 1,
                       "SPX return": (1 + spx).groupby(idx.year).prod() - 1,
                       "SPX max DD": spx.groupby(idx.year).apply(lambda x: ((1 + x).cumprod() / (1 + x).cumprod().cummax() - 1).min()),
                       "avg exposure": expo.groupby(idx.year).mean()})
    yr.index.name = "year"
    sec.append(("Equity, NAV and drawdowns", png(fig) + "<h3>The 8 largest V7 drawdowns</h3>" +
                table(eps, {"drawdown": pct, "SPX same dates": pct, "exposure at peak": lambda v: f"{v:.2f}x", "days to recover": lambda v: f"{v:.0f}"}) +
                "<h3>Year by year</h3>" + table(yr, {"*": pct, "avg exposure": lambda v: f"{v:.2f}x"})))

    # ---------- the 6-panel dashboard ----------
    row7 = rs.stats_row(rets["V7"], market, res["V7"])
    tmp = os.path.join(ROOT, "results", "V7_dashboard.png")
    rs.dashboard("V7", catalog.STRATEGIES["V7"][2], res["V7"], row7, rs.parts("V7", cfg, market, hmm, idx), market, hmm, spx, tmp, cfg.max_exposure)
    with open(tmp, "rb") as f:
        dash = '<img src="data:image/png;base64,' + base64.b64encode(f.read()).decode() + '">'
    sec.append(("V7 dashboard: equity, volatility, exposure, buys and cuts, holdings", dash))

    # ---------- holdings ----------
    avg = H.mean().rename({"CASH": "T-bills / cash (negative = borrowed)"})
    buckets = []
    for lo, hi, lab in [(0, 0.75, "below 0.75x (stress)"), (0.75, 1.25, "0.75x-1.25x"), (1.25, 1.75, "1.25x-1.75x"), (1.75, 9, "1.75x and up")]:
        m = (expo >= lo) & (expo < hi)
        b = H[m].mean()
        buckets.append({"exposure": lab, "share of days": m.mean(), "SPY": b["SPY"], "QQQ": b["QQQ"], "GLD": b["GLD"], "TLT": b["TLT"], "XOM": b["XOM"], "T-bills / borrowed": b["CASH"]})
    buckets = pd.DataFrame(buckets).set_index("exposure")
    fig, ax = plt.subplots(figsize=(13, 3.2))
    ax.plot(idx, expo, color=COL["V7"], lw=0.8, label=f"V7 exposure (avg {expo.mean():.2f}x)")
    ax.plot(idx, res["V7 at 6%"].holdings.reindex(idx).drop(columns="CASH").sum(axis=1), color=COL["V7 at 6%"], lw=0.7, alpha=0.8, label="V7 at 6% exposure")
    ax.axhline(cfg.max_exposure, color=INK, lw=0.7, ls=":")
    ax.axhline(1.0, color=MUTED, lw=0.7, ls="--")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    style(ax, "Exposure over time (dotted = 2x cap)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    sec.append(("Holdings and exposure",
                "<h3>Average holdings (share of the account, 2007-now)</h3>" + table(avg.to_frame("average").T, {"*": pct}, index=False) +
                f"<p>Average exposure {expo.mean():.2f}x; borrowing on {(expo > 1).mean():.0%} of days; at or near the 2x cap on {(expo >= 1.95).mean():.0%} of days; "
                f"below 0.5x on {(expo < 0.5).mean():.0%} of days.</p><h3>What V7 holds at each exposure level</h3>" +
                table(buckets, {"*": pct}) + png(fig)))

    # ---------- 6% vs 9% ----------
    tv = []
    for t in [0.06, 0.07, 0.08, 0.09, 0.10, 0.12]:
        r = rets["V7"] if t == 0.09 else (rets["V7 at 6%"] if t == 0.06 else run(cfg.but(target_vol=t)).returns)
        s = period_stats(r, rf, spx)
        tv.append({"target": f"{t:.0%}" + (" (chosen)" if t == 0.09 else ""), "CAGR": s["2007-now"]["CAGR"], "CAGR 2020-now": s["2020-now"]["CAGR"],
                   "Sharpe": s["2007-now"]["Sharpe"], "Max drawdown": s["2007-now"]["Max drawdown"], "Calmar": s["2007-now"]["Calmar"],
                   "realized vol": s["2007-now"]["Volatility"], "$100k became": s["2007-now"]["$100k became"]})
    tv = pd.DataFrame(tv).set_index("target")
    sec.append(("Target volatility: 6% vs 9%",
                "<p>The target is the risk dial: exposure = target / the mix's volatility. Realized volatility runs about 1.15x the target (re-entry adds exposure on purpose; "
                "the 63-day estimate lags sudden spikes). 9% was chosen because it beats SPX's long-run return with about a quarter of its drawdown.</p>" +
                table(tv, {"*": pct, "Sharpe": lambda v: f"{v:.2f}", "Calmar": lambda v: f"{v:.2f}", "$100k became": lambda v: f"${v:,.0f}"})))

    # ---------- walk-forward ----------
    pk = picks.copy()
    pk.index.name = "year"
    wfs = period_stats(rets["V7 walk-forward"], rf, spx)
    sec.append(("Walk-forward",
                f"<p>Each January the walk-forward re-chooses the vol lookback, weight lookback and brake thresholds from past data only (best island-averaged Sharpe), "
                f"keeping the 9% target and 2x cap. From 2009 on, it is fully out of sample. Result 2007-now: CAGR {pct(wfs['2007-now']['CAGR'])}, Sharpe {wfs['2007-now']['Sharpe']:.2f}, "
                f"max drawdown {pct(wfs['2007-now']['Max drawdown'])}, Calmar {wfs['2007-now']['Calmar']:.2f}; fixed V7: Sharpe {kp['Sharpe']:.2f}, Calmar {kp['Calmar']:.2f}. "
                "The gap is the benefit of hindsight in the fixed settings.</p><h3>Settings picked each year</h3>" +
                table(pk.rename(columns={"vol_lookback": "vol lookback (days)", "weight_lookback": "weight lookback (days)", "brake_on": "brake on", "brake_off": "brake off"}),
                      {"vol lookback (days)": lambda v: f"{v:.0f}", "weight lookback (days)": lambda v: f"{v:.0f}", "brake on": lambda v: f"{v:.0%}", "brake off": lambda v: f"{v:.0%}"})))

    # ---------- stability ----------
    print("stability maps ...")
    cache = {}

    def cell(**kw):
        k = repr(sorted(kw.items()))
        if k not in cache:
            r = run(cfg.but(**kw)).returns
            s = analytics.stats(r, r * 0)
            cache[k] = (s["Sharpe rf=0"], s["Calmar"], s["MaxDD"])
        return cache[k]

    fig, axes = plt.subplots(len(SLICES), 2, figsize=(13, 3.3 * len(SLICES)))
    allc = []
    for row, (title, (a, av, b, bv)) in enumerate(SLICES.items()):
        mats = [np.zeros((len(av), len(bv))) for _ in range(2)]
        for (i, x), (j, y) in itertools.product(enumerate(av), enumerate(bv)):
            s = cell(**{a: x, b: y})
            mats[0][i, j], mats[1][i, j] = s[0], s[1]
            allc.append(s)
        di, dj = av.index(getattr(cfg, a)), bv.index(getattr(cfg, b))
        for col, (m, name, cmap) in enumerate([(mats[0], "Sharpe", "Greens"), (mats[1], "Calmar", "Blues")]):
            ax = axes[row, col]
            ax.imshow(m, cmap=cmap, aspect="auto")
            ax.set_xticks(range(len(bv)), [str(v) for v in bv], fontsize=8)
            ax.set_yticks(range(len(av)), [str(v) for v in av], fontsize=8)
            ax.set_xlabel(b, fontsize=8.5, color=MUTED)
            ax.set_ylabel(a, fontsize=8.5, color=MUTED)
            lo, hi = m.min(), m.max()
            for (ii, jj), v in np.ndenumerate(m):
                dark = hi > lo and (v - lo) / (hi - lo) > 0.6
                ax.text(jj, ii, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if dark else INK,
                        fontweight="bold" if (ii, jj) == (di, dj) else "normal")
            ax.add_patch(plt.Rectangle((dj - 0.5, di - 0.5), 1, 1, fill=False, ec=INK, lw=1.8))
            ax.set_title(f"{title}: {name}", loc="left", fontsize=9.5, color=INK)
    fig.tight_layout()
    allc = np.array(allc)
    d0 = cell()
    sec.append(("Stability islands (every parameter, default boxed)",
                f"<p>{len(allc)} settings around the default, two parameters at a time. {np.mean(allc[:, 0] >= d0[0] - 0.05):.0%} are within 0.05 Sharpe of the default "
                f"and {np.mean(allc[:, 2] >= d0[2] - 0.02):.0%} within 2 points of its drawdown. Worst cell: Sharpe {allc[:, 0].min():.2f}, Calmar {allc[:, 1].min():.2f}. "
                "Brake, re-entry, lookbacks and the cap sit on broad plateaus. The bond rule is a ridge: its gain depends on the 63-day window. "
                "The vol target is a slope (lower target, higher Sharpe at rf = 0): it is a risk choice, not a fitted parameter.</p>" + png(fig)))

    # ---------- Monte Carlo ----------
    print("Monte Carlo ...")
    rng = np.random.default_rng(11)
    names = ["V7", "V7 at 6%", "SPX"]
    X = pd.concat({n: rets[n] for n in names}, axis=1).dropna().to_numpy().T
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), gridspec_kw={"hspace": 0.35, "wspace": 0.15})
    mc_rows = {}
    for row, years in enumerate((5, 10)):
        Hn = years * 252
        st = rng.integers(0, X.shape[1] - BLOCK, (N_MC, int(np.ceil(Hn / BLOCK))))
        ix = (st[:, :, None] + np.arange(BLOCK)).reshape(N_MC, -1)[:, :Hn]
        t = np.arange(1, Hn + 1) / 252
        for col, n in enumerate(names):
            cv = 100000 * np.cumprod(1 + X[col][ix], axis=1)
            d = (cv / np.maximum.accumulate(cv, axis=1) - 1).min(axis=1)
            ax = axes[row, col]
            for k in rng.choice(N_MC, 120, replace=False):
                ax.plot(t, cv[k], color=COL[n], lw=0.3, alpha=0.18)
            p5, p50, p95 = np.percentile(cv, [5, 50, 95], axis=0)
            ax.fill_between(t, p5, p95, color=COL[n], alpha=0.12, lw=0)
            ax.plot(t, p50, color=INK, lw=1.5)
            ax.plot(t, p5, color=INK, lw=0.8, ls="--")
            ax.axhline(100000, color=INK, lw=0.6)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
            style(ax, f"{n}, {years} years: median \\${p50[-1] / 1000:,.0f}k, 5th pct \\${p5[-1] / 1000:,.0f}k")
            mc_rows[(f"{years} years", n)] = {"median $100k ->": np.median(cv[:, -1]), "5th pct": np.percentile(cv[:, -1], 5), "95th pct": np.percentile(cv[:, -1], 95),
                                             "P(loss)": (cv[:, -1] < 100000).mean(), "typical worst DD": np.median(d), "DD worse than -10%": (d < -0.10).mean(),
                                             "DD worse than -20%": (d < -0.20).mean(), "DD worse than -30%": (d < -0.30).mean(), "1-in-100 worst DD": np.percentile(d, 1)}
    mc = pd.DataFrame(mc_rows).T
    mc.index = [f"{a}: {b}" for a, b in mc.index]
    days = rng.integers(252, len(idx) - 1, N_MC)
    size = rng.uniform(0.05, 0.20, N_MC)
    hit = -np.sum([H[a].to_numpy()[days] * SHOCK[a] for a in SHOCK], axis=0) * size
    base = rets["V7"].to_numpy()
    cr = np.empty(N_MC)
    for k in range(N_MC):
        r = base.copy()
        r[days[k]] = (1 + r[days[k]]) * (1 + hit[k]) - 1
        cc = np.cumprod(1 + r)
        cr[k] = (cc / np.maximum.accumulate(cc) - 1).min()
    sec.append(("Monte Carlo",
                "<p>5,000 simulated periods built from 21-day blocks of 2007-now history (same blocks for all three). Fans: 120 sample paths, median (solid), 5-95% band, 5th percentile (dashed).</p>" +
                png(fig) + table(mc, {"*": pct, "median $100k ->": lambda v: f"${v:,.0f}", "5th pct": lambda v: f"${v:,.0f}", "95th pct": lambda v: f"${v:,.0f}"}) +
                f"<h3>Crash injection</h3><p>Reshuffled history keeps the exposure V7 actually had, so it cannot place a crash on a 2x day. Here one sudden overnight crash "
                f"(SPY -5% to -20%, QQQ 1.25x that, XOM 1x, GLD 0, TLT +0.15x) hits a random day, before V7 can react: typical crash-day loss {pct(np.median(hit))}, "
                f"worst 5% {pct(np.percentile(hit, 5))}, worst {pct(hit.min())}; max drawdown 2007-now including the crash: typical {pct(np.median(cr))}, "
                f"1 in 100 {pct(np.percentile(cr, 1))}, worse than -20% in {np.mean(cr < -0.20):.0%} of draws.</p>"))

    # ---------- 2x behaviour ----------
    dexp = res["V7"].exposure.reindex(idx)
    tgt = W.sum(axis=1).reindex(idx)
    near = dexp >= 1.75
    up = near & (spx >= 0.01)
    dn = near & (spx <= -0.01)
    lev = pd.DataFrame({"exposure before the move": [2.0] * 5, "stocks and the mix move": ["+5%", "+10%", "-5%", "-10%", "-20%"]})
    lev["exposure after (before rebalancing)"] = [(2 * (1 + m)) / (1 + 2 * m) for m in (0.05, 0.10, -0.05, -0.10, -0.20)]
    lev["account change"] = [2 * m for m in (0.05, 0.10, -0.05, -0.10, -0.20)]
    sec.append(("What happens at 2x when stocks move",
                f"""<p><b>2x is a cap on the target, not a fixed holding.</b> V7 re-sets its targets every evening and trades at the next open. Between trades, prices move the
holdings: with borrowed money, a <b>rise lowers</b> the leverage and a <b>fall raises</b> it. Example: at 2x, if everything rises 5%, assets are 2.10 against equity 1.10,
so exposure drops to 1.91x; if everything falls 5%, it rises to 2.11x until the next open, when V7 trades back to its target (which will be lower, because volatility rose).</p>""" +
                table(lev.set_index("exposure before the move"), {"exposure after (before rebalancing)": lambda v: f"{v:.2f}x", "account change": lambda v: f"{v:+.0%}"}) +
                f"""<p>In the backtest the highest exposure carried into a day was {dexp.max():.2f}x, and it was above 2.0x on {(dexp > 2.0).mean():.1%} of days
(by {np.mean((dexp - 2.0)[dexp > 2.0]) if (dexp > 2.0).any() else 0:.3f}x on average). The 0.6% trading band also allows small drift before a trade.</p>
<p><b>When V7 is near 2x and stocks rise,</b> it gains less than 2x SPY, because about half of the leverage is in gold and TLT, which don't follow stocks.
On days V7 started at 1.75x or more: when SPY rose 1% or more (avg {pct(spx[up].mean(), 2)}), V7 made {pct(rets['V7'][up].mean(), 2)};
when SPY fell 1% or more (avg {pct(spx[dn].mean(), 2)}), V7 lost {pct(rets['V7'][dn].mean(), 2)}. Near the cap V7 moves about
{np.polyfit(spx[near], rets['V7'][near], 1)[0]:.2f}x SPY's daily move; over all days about {np.polyfit(spx, rets['V7'], 1)[0]:.2f}x.</p>"""))

    # ---------- statistics ----------
    print("statistics ...")
    srows, arows = {}, {}
    for n in ["V7", "V7 walk-forward", "V7 at 6%", "V6", "SPX"]:
        for p, per in PERIODS:
            x = analytics.window(rets[n], per)
            out, _, _ = sharpe_tests(x, analytics.window(spx, per) if n != "SPX" else None)
            srows[(n, p)] = out
        ab = analytics.alpha_beta(analytics.window(rets[n], PERIODS[0][1]), market.ret["SPY"], rf)
        arows[n] = {"alpha a year": ab["alpha/yr"] if n != "SPX" else 0.0, "alpha t-stat": ab["alpha t"] if n != "SPX" else np.nan, "beta": ab["beta"], "correlation with SPX": ab["corr"],
                    "R²": ab["R2"], "up capture": ab["up capture"], "down capture": ab["down capture"]}
    st_ = pd.DataFrame(srows).T
    st_.index = [f"{a}, {b}" for a, b in st_.index]
    grid_sr = allc[:, 0] / np.sqrt(252)
    x = analytics.window(rets["V7"], PERIODS[0][1]).to_numpy()
    sr = x.mean() / x.std(ddof=1)
    se = np.sqrt((1 - sps.skew(x) * sr + (sps.kurtosis(x, fisher=False) - 1) / 4 * sr ** 2) / (len(x) - 1))
    trials = 500
    sr0 = np.sqrt(np.var(grid_sr, ddof=1)) * ((1 - 0.5772) * sps.norm.ppf(1 - 1 / trials) + 0.5772 * sps.norm.ppf(1 - 1 / (trials * np.e)))
    dsr = sps.norm.cdf((sr - sr0) / se)
    sec.append(("Statistical tests: t-test, Z-score, alpha and beta",
                "<p><b>t-test:</b> is the average daily return above zero? <b>Sharpe Z-score:</b> the Sharpe ratio divided by its standard error (corrected for skew and fat tails); "
                "above 2 is significant. <b>Z vs SPX:</b> is the Sharpe higher than SPX's (Jobson-Korkie / Memmel test)?</p>" +
                table(st_, {"t-stat (mean return > 0)": lambda v: f"{v:.2f}", "p-value": lambda v: f"{v:.4f}", "Sharpe Z-score": lambda v: f"{v:.2f}",
                            "P(true Sharpe > 0)": lambda v: f"{v:.3f}", "Z-score, Sharpe vs SPX": lambda v: f"{v:.2f}", "p-value vs SPX": lambda v: f"{v:.4f}"}) +
                f"<p><b>Deflated Sharpe:</b> after allowing for about {trials} tried settings, the Sharpe that luck alone would produce is {sr0 * np.sqrt(252):.2f}; "
                f"the probability that V7's true Sharpe beats it is {dsr:.3f}.</p><h3>Alpha and beta vs SPX (daily returns over T-bills, 2007-now)</h3>" +
                table(pd.DataFrame(arows).T, {"alpha a year": pct, "alpha t-stat": lambda v: f"{v:.2f}", "beta": lambda v: f"{v:.2f}", "correlation with SPX": lambda v: f"{v:.2f}",
                                              "R²": lambda v: f"{v:.2f}", "up capture": pct, "down capture": pct})))

    prot_path = os.path.join(ROOT, "results", "protection_test.csv")
    if os.path.exists(prot_path):
        pt = pd.read_csv(prot_path, index_col=0)
        keep = ["V7 (as is)", "Mix drawdown brake: halve when the mix is 6% below its 63d high", "Mix drawdown brake: halve when the mix is 8% below its 126d high",
                "Mix trend: halve when the mix lost money over 126d", "Lower target: 7% instead of 9%", "Lower cap: 1.5x instead of 2x", "SPX"]
        pt = pt.loc[[k for k in keep if k in pt.index], ["Sharpe 2007-now", "MaxDD 2007-now", "Calmar 2007-now", "CAGR", "worst 6M", "last 6M return", "last 6M max DD"]]
        pt.index.name = "version"
        sec.append(("When everything falls together",
                    "<p>From June to December 2026 stocks and gold fell together and TLT was out, so V7 lost 7.9% (SPX -1.9%): one of its worst six-month "
                    "stretches (about 1 in 70). Rules that cut exposure when the whole mix falls were tested against that. They sell after the drop and buy back after "
                    "the rebound, so they lower Sharpe and Calmar and do not reduce the worst drawdown. The only reliable way to lose less is to take less risk: "
                    "a lower volatility target.</p>" +
                    table(pt, {"*": pct, "Sharpe 2007-now": lambda v: f"{v:.2f}", "Calmar 2007-now": lambda v: f"{v:.2f}"})))

    css = """:root{--ink:#1f2328;--muted:#6e7781;--line:#d8dee4;--bg:#ffffff;--card:#f6f8fa;--accent:#1a7f37}
@media (prefers-color-scheme: dark){:root{--ink:#e6edf3;--muted:#9198a1;--line:#30363d;--bg:#0d1117;--card:#161b22;--accent:#3fb950} img{background:#fff;border-radius:6px}}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg);margin:0;line-height:1.5}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px} h1{font-size:26px;margin:0 0 4px} h2{font-size:20px;margin:40px 0 10px;padding-top:10px;border-top:1px solid var(--line)}
h3{font-size:15px;margin:20px 0 6px} p,li{font-size:14px} .sub{color:var(--muted);font-size:14px;margin:0 0 16px} .note{color:var(--muted);font-size:12.5px}
nav{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:13px;margin:8px 0 8px} nav a{color:var(--accent);text-decoration:none}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:12px 0 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px} .k{font-size:12px;color:var(--muted)} .v{font-size:24px;font-weight:600} .s{font-size:12px;color:var(--muted)}
table{border-collapse:collapse;font-size:12.5px;margin:8px 0 14px;display:block;overflow-x:auto;max-width:100%} th,td{padding:4px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{font-weight:600;color:var(--muted)} td.l,th:first-child{text-align:left} img{max-width:100%;height:auto;margin:8px 0}
@page{size:A4 landscape;margin:12mm} @media print{body{background:#fff;color:#1f2328} main{max-width:none;padding:0} nav{display:none} h2{break-before:page;border-top:none;margin-top:0} section:first-of-type h2{break-before:auto} table{display:table;font-size:9.5px;break-inside:auto} tr{break-inside:avoid} h2,h3{break-after:avoid} img{break-inside:avoid;break-before:avoid;max-height:150mm;width:auto;max-width:100%;display:block} .card{break-inside:avoid} #s1 h2{break-before:auto;margin-top:24px}}"""
    nav = "".join(f"<a href='#s{i}'>{t}</a>" for i, (t, _) in enumerate(sec))
    body = "".join(f"<section id='s{i}'><h2>{t}</h2>{h}</section>" for i, (t, h) in enumerate(sec))
    html = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>V7 strategy report</title><style>{css}</style></head><body><main><h1>V7 strategy report</h1>"
            f"<p class='sub'>Data 2007-02-01 to {idx[-1].date()} · Sharpe ratios at rf = 0 · benchmark SPX (SPY total return)</p><nav>{nav}</nav>{body}</main></body></html>")
    out = os.path.join(ROOT, "results", "V7_report.html")
    with open(out, "w") as f:
        f.write(html)
    print(f"Report: {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
