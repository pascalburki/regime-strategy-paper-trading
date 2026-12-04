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
import statsmodels.api as sm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics, engine
from qlab.data import store
from qlab.strategies import catalog
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")
OUT = os.path.join(ROOT, "docs", "paper")
GREEN, BLUE, GREY, ORANGE, RED, INK = "#1a7f37", "#2f6fdb", "#6e7781", "#bf8700", "#cf222e", "#1f2328"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.6})
PERIODS = [("2007--now", ("2007-02-01", None)), ("2007--2019", ("2007-02-01", "2019-12-31")), ("2020--now", ("2020-01-01", None))]


def pct(v, d=1, sign=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    s = f"{v * 100:+.{d}f}" if sign else f"{v * 100:.{d}f}"
    return s.replace("-", "$-$") + r"\%"


def num(v, d=2):
    return "--" if v is None or np.isnan(v) else f"{v:.{d}f}".replace("-", "$-$")


def stats(r):
    s = analytics.stats(r, r * 0)
    return {"CAGR": s["CAGR"], "Sharpe": s["Sharpe rf=0"], "MaxDD": s["MaxDD"], "Calmar": s["Calmar"], "Vol": r.std() * np.sqrt(252),
            "NAV": 100000 * (1 + r).prod()}


def fama_french():
    """Daily Fama-French 5 factors + momentum (Ken French data library), cached in data/cache."""
    import io
    import urllib.request
    import zipfile
    path = os.path.join(ROOT, "data", "cache", "ff6_daily.parquet")
    if os.path.exists(path) and (pd.Timestamp.now() - pd.Timestamp(os.path.getmtime(path), unit="s")).days < 30:
        return pd.read_parquet(path)
    base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    frames = []
    try:
        for name in ("F-F_Research_Data_5_Factors_2x3_daily_CSV.zip", "F-F_Momentum_Factor_daily_CSV.zip"):
            raw = urllib.request.urlopen(urllib.request.Request(base + name, headers={"User-Agent": "research-script/1.0"}), timeout=60).read()
            z = zipfile.ZipFile(io.BytesIO(raw))
            lines = z.read(z.namelist()[0]).decode("latin1").splitlines()
            start = next(i for i, l in enumerate(lines) if l.startswith(","))
            cols = ["date"] + [c.strip() for c in lines[start].split(",")[1:]]
            rows = []
            for l in lines[start + 1:]:
                p_ = l.split(",")
                if len(p_) < 2 or len(p_[0].strip()) != 8 or not p_[0].strip().isdigit():
                    if rows:
                        break
                    continue
                rows.append(p_)
            df = pd.DataFrame(rows, columns=cols)
            df["date"] = pd.to_datetime(df["date"].str.strip(), format="%Y%m%d")
            frames.append(df.set_index("date").astype(float) / 100)
    except Exception as e:
        print("Fama-French download failed, factor table skipped:", e)
        return None
    ff = frames[0].join(frames[1], how="inner")[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ff.to_parquet(path)
    return ff


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = catalog.STRATEGIES["V7"][1]
    market, hmm = vt.load(cfg, refresh=False)
    members = vt.ensemble_members(cfg)
    hmms = vt.load_ensemble_hmms(members, refresh=False)
    eng = lambda W, c: engine.run(W, market, c.execution, c.band_pct / len(c.assets), c.cost_bps)
    run = lambda c: eng(vt.build_targets_ensemble(vt.ensemble_members(c), market, hmms), c)
    W_ens, brake_share, bond_share = vt.build_targets_ensemble(members, market, hmms, return_parts=True)
    res = eng(W_ens, cfg)
    r = res.returns
    idx = r.index
    wf = eng(vt.build_targets(cfg, market, hmm), cfg)  # V7-F: one fixed setting, chosen with hindsight
    rw = wf.returns.reindex(idx).fillna(0.0)
    res6 = run(cfg.but(target_vol=0.06))
    r6 = res6.returns
    spx = market.ret["SPY"].reindex(idx)
    H = res.holdings.reindex(idx)
    expo = H.drop(columns="CASH").sum(axis=1)
    series = {"V7.2 (ensemble)": r, "V7.1 (fixed settings)": rw, "V7.2 at 6\\% target": r6, "S\\&P 500 (SPY)": spx}
    macros = {}

    # ---- summary table
    lines = []
    for name, x in series.items():
        cells = []
        for _, per in PERIODS:
            s = stats(analytics.window(x, per))
            cells += [pct(s["CAGR"]), num(s["Sharpe"]), pct(s["MaxDD"])]
        full = stats(analytics.window(x, PERIODS[0][1]))
        lines.append(f"{name} & " + " & ".join(cells) + f" & {num(full['Calmar'])} & \\${full['NAV'] / 1000:,.0f}k \\\\")
    with open(os.path.join(OUT, "tab_summary.tex"), "w") as f:
        f.write("\n".join(lines))
    sv7, sspx, swf = stats(r), stats(spx), stats(rw)
    # ---- total return and return per GMV (gross market value = sum of |positions|, start of day, as a multiple of NAV)
    def gmv(result):
        return result.holdings.drop(columns="CASH").abs().sum(axis=1).shift(1).reindex(idx).fillna(0.0)
    gmvs = {"V7.2 (ensemble)": gmv(res), "V7.1 (fixed settings)": gmv(wf), "V7.2 at 6\\% target": gmv(res6), "S\\&P 500 (SPY)": pd.Series(1.0, index=idx)}
    lines = []
    for name, x in series.items():
        g = gmvs[name]
        tots = [(1 + analytics.window(x, per)).prod() - 1 for _, per in PERIODS]
        nav = 100000 * (1 + x).cumprod().shift(1).fillna(1.0)
        gmv_usd = (g * nav).mean()
        pnl = 100000 * ((1 + x).prod() - 1)
        lines.append(f"{name} & " + " & ".join(pct(t, 0) for t in tots) + f" & {num(g.mean())}x & \\${g.mean() * 100:,.0f}k & "
                     f"{pct(x.mean() * 252 / g.mean())} & {pct(x.mean() * 252)} & {pct(pnl / gmv_usd, 0)} \\\\")
        if name == "V7.2 (ensemble)":
            macros |= {"vTot": pct(tots[0], 0), "vRetGMV": pct(x.mean() * 252 / g.mean())}
        if name.startswith("S"):
            macros |= {"sTot": pct(tots[0], 0)}
    with open(os.path.join(OUT, "tab_gmv.tex"), "w") as f:
        f.write("\n".join(lines))

    ab = analytics.alpha_beta(r, market.ret["SPY"], market.cash * 0)
    macros |= {"vSharpe": num(sv7["Sharpe"]), "vCAGR": pct(sv7["CAGR"]), "vMaxDD": pct(sv7["MaxDD"]), "vCalmar": num(sv7["Calmar"]),
               "vVol": pct(sv7["Vol"]), "vNAV": f"\\${sv7['NAV'] / 1000:,.0f}k", "sSharpe": num(sspx["Sharpe"]), "sCAGR": pct(sspx["CAGR"]),
               "sMaxDD": pct(sspx["MaxDD"]), "sVol": pct(sspx["Vol"]), "sNAV": f"\\${sspx['NAV'] / 1000:,.0f}k", "wSharpe": num(swf["Sharpe"]),
               "wCAGR": pct(swf["CAGR"]), "wMaxDD": pct(swf["MaxDD"]), "wCalmar": num(swf["Calmar"]), "vAlpha": pct(ab["alpha/yr"]),
               "vAlphaT": num(ab["alpha t"]), "vBeta": num(ab["beta"]), "vUp": pct(ab["up capture"], 0), "vDown": pct(ab["down capture"], 0),
               "vExpo": num(expo.mean()), "vBorrow": pct((expo > 1).mean(), 0), "lastDate": str(idx[-1].date()), "startDate": str(idx[0].date())}

    # ---- statistical tests
    def tests(x, b):
        x, b = x.dropna().align(b.dropna(), join="inner")
        xv, bv = x.to_numpy(), b.to_numpy()
        n, sr = len(xv), xv.mean() / xv.std(ddof=1)
        g3, g4 = sps.skew(xv), sps.kurtosis(xv, fisher=False)
        se = np.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) / (n - 1))
        t, p = sps.ttest_1samp(xv, 0.0, alternative="greater")
        s2 = bv.mean() / bv.std(ddof=1)
        rho = np.corrcoef(xv, bv)[0, 1]
        z = (sr - s2) / np.sqrt((2 - 2 * rho + 0.5 * (sr ** 2 + s2 ** 2 - 2 * sr * s2 * rho ** 2)) / n)
        return t, p, sr / se, (sr - 1.96 * se) * np.sqrt(252), (sr + 1.96 * se) * np.sqrt(252), z, 1 - sps.norm.cdf(z)
    lines = []
    for name, x in [("V7.2", r), ("V7.1 (fixed settings)", rw)]:
        for pn, per in PERIODS:
            t, p, zs, lo, hi, z, pz = tests(analytics.window(x, per), analytics.window(spx, per))
            lines.append(f"{name}, {pn} & {num(t)} & {p:.4f} & {num(zs)} & {num(lo)} to {num(hi)} & {num(z)} & {pz:.3f} \\\\")
    with open(os.path.join(OUT, "tab_tests.tex"), "w") as f:
        f.write("\n".join(lines))

    # ---- target table
    lines = []
    for t in (0.06, 0.07, 0.08, 0.09, 0.10, 0.12):
        x = r if t == 0.09 else (r6 if t == 0.06 else run(cfg.but(target_vol=t)).returns)
        s = stats(x)
        tag = r" \textbf{(chosen)}" if t == 0.09 else ""
        lines.append(f"{t * 100:.0f}\\%{tag} & {pct(s['CAGR'])} & {num(s['Sharpe'])} & {pct(s['MaxDD'])} & {num(s['Calmar'])} & {pct(s['Vol'])} \\\\")
    with open(os.path.join(OUT, "tab_targets.tex"), "w") as f:
        f.write("\n".join(lines))

    # ---- Monte Carlo
    rng = np.random.default_rng(11)
    X = pd.concat({"V7": r, "SPX": spx}, axis=1).dropna().to_numpy().T
    Hn, N, B = 10 * 252, 5000, 21
    st = rng.integers(0, X.shape[1] - B, (N, int(np.ceil(Hn / B))))
    ix = (st[:, :, None] + np.arange(B)).reshape(N, -1)[:, :Hn]
    curves = {k: 100000 * np.cumprod(1 + X[i][ix], axis=1) for i, k in enumerate(["V7", "SPX"])}
    mc = {}
    for k, c in curves.items():
        dd = (c / np.maximum.accumulate(c, axis=1) - 1).min(axis=1)
        mc[k] = {"med": np.median(c[:, -1]), "p5": np.percentile(c[:, -1], 5), "p95": np.percentile(c[:, -1], 95), "loss": (c[:, -1] < 100000).mean(),
                 "dd": np.median(dd), "dd20": (dd < -0.20).mean(), "dd1": np.percentile(dd, 1)}
    lines = [f"{k} & \\${v['med'] / 1000:,.0f}k & \\${v['p5'] / 1000:,.0f}k & \\${v['p95'] / 1000:,.0f}k & {pct(v['loss'])} & {pct(v['dd'])} & {pct(v['dd20'], 0)} & {pct(v['dd1'])} \\\\"
             for k, v in [("V7.2", mc["V7"]), ("S\\&P 500", mc["SPX"])]]
    with open(os.path.join(OUT, "tab_mc.tex"), "w") as f:
        f.write("\n".join(lines))
    y1 = (1 + r).rolling(252).apply(np.prod, raw=True).dropna() - 1
    y1s = (1 + spx).rolling(252).apply(np.prod, raw=True).dropna() - 1
    macros |= {"yMed": pct(y1.median(), 0, True), "yBad": pct(y1.quantile(0.10), 0, True), "yNeg": pct((y1 < 0).mean(), 0),
               "yBeat": pct((y1 > y1s.reindex(y1.index)).mean(), 0), "ysNeg": pct((y1s < 0).mean(), 0)}

    # ---- figure 1: equity + drawdown
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.28})
    for name, x, col, ls in [("V7.2 (ensemble)", r, GREEN, "-"), ("V7.1 (fixed settings)", rw, ORANGE, "--"), ("V7.2 at 6% target", r6, BLUE, "-"), ("S&P 500", spx, GREY, "-")]:
        c = 100000 * (1 + x).cumprod()
        a1.plot(c.index, c, color=col, ls=ls, lw=1.3 if name.startswith("V7.2 (") else 1.0, label=f"{name} (${c.iloc[-1] / 1000:,.0f}k)".replace("$", r"\$"))
        if name in ("V7.2 (ensemble)", "S&P 500"):
            a2.plot(c.index, c / c.cummax() - 1, color=col, lw=0.8, label=name)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k".replace("$", r"\$")))
    a1.legend(frameon=False, loc="upper left")
    a1.set_title("Growth of \\$100k, log scale", loc="left")
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.set_title("Drawdown from previous peak", loc="left")
    a2.xaxis.set_major_locator(mdates.YearLocator(3))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save(fig, "fig_equity.pdf")

    # ---- figure 2: exposure and holdings
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 4.4), sharex=True, gridspec_kw={"hspace": 0.32})
    brake = brake_share.reindex(idx).fillna(0.0) > 0.5
    a1.plot(idx, expo, color=GREEN, lw=0.7)
    a1.fill_between(idx, 0, 2.1, where=brake.to_numpy(), color=RED, alpha=0.12, lw=0, label="HMM brake on in most of the 216 settings")
    a1.axhline(2.0, color=INK, lw=0.6, ls=":")
    a1.axhline(1.0, color=GREY, lw=0.6, ls="--")
    a1.set_ylim(0, 2.1)
    a1.legend(frameon=False, loc="upper left")
    a1.set_title(f"Total exposure (average {expo.mean():.2f}x; dotted line = 2x cap)", loc="left")
    cols = {"SPY": "#2f6fdb", "QQQ": "#8ab4f8", "GLD": ORANGE, "TLT": GREEN, "XOM": RED}
    a2.stackplot(idx, *[H[a].clip(lower=0) for a in cols], colors=list(cols.values()), labels=[f"{a} ({H[a].mean():.0%})" for a in cols], lw=0)
    a2.fill_between(idx, 0, H["CASH"].clip(upper=0), color="#82071e", alpha=0.6, lw=0, label="borrowed")
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.legend(frameon=False, loc="upper left", ncol=6, fontsize=7)
    lo, hi = a2.get_ylim()
    a2.set_ylim(lo, hi + 0.45)
    a2.set_title("Holdings as a share of the account (average in brackets)", loc="left")
    a2.xaxis.set_major_locator(mdates.YearLocator(3))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save(fig, "fig_exposure.pdf")

    # ---- figure 3: calendar-year returns
    yv = (1 + r).groupby(idx.year).prod() - 1
    ys = (1 + spx).groupby(idx.year).prod() - 1
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    xx = np.arange(len(yv))
    ax.bar(xx - 0.2, yv, 0.4, color=GREEN, label="V7.2")
    ax.bar(xx + 0.2, ys, 0.4, color="#c9ccd1", label="S&P 500")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(xx, [str(y)[2:] for y in yv.index])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Calendar-year returns ('07 to '26; 2026 to date)", loc="left")
    save(fig, "fig_yearly.pdf")

    # ---- figure 4: Monte Carlo fans
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    t = np.arange(1, Hn + 1) / 252
    for ax, (k, col) in zip(axes, [("V7", GREEN), ("SPX", GREY)]):
        c = curves[k]
        p5, p25, p50, p75, p95 = np.percentile(c, [5, 25, 50, 75, 95], axis=0)
        ax.fill_between(t, p5, p95, color=col, alpha=0.15, lw=0)
        ax.fill_between(t, p25, p75, color=col, alpha=0.3, lw=0)
        ax.plot(t, p50, color=INK, lw=1.2)
        ax.axhline(100000, color=INK, lw=0.5)
        ax.set_title(("V7.2" if k == "V7" else "S&P 500") + f": median \\${p50[-1] / 1000:,.0f}k", loc="left")
        ax.set_xlabel("years")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k".replace("$", r"\$")))
    save(fig, "fig_mc.pdf")

    # ---- figure 5: the 216 ensemble members vs the ensemble and V7-F
    mem, mem_r = [], []
    for mcfg in members:
        x = eng(vt.build_targets(mcfg, market, hmms[vt._hmm_key(mcfg.hmm_params)]), mcfg).returns
        mem_r.append(x)
        st_ = analytics.stats(x, x * 0)
        mem.append((st_["Sharpe rf=0"], st_["MaxDD"], st_["Calmar"]))
    mem = np.array(mem)
    se, so = stats(r), stats(rw)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.5))
    a1.hist(mem[:, 0], bins=24, color="#c9ccd1")
    a1.axvline(se["Sharpe"], color=GREEN, lw=1.6, label=f"V7.2 {se['Sharpe']:.2f}")
    a1.axvline(so["Sharpe"], color=ORANGE, lw=1.2, ls="--", label=f"V7.1 {so['Sharpe']:.2f}")
    a1.set_title("Sharpe of the 216 settings", loc="left")
    a1.legend(frameon=False, fontsize=7)
    a2.hist(mem[:, 1], bins=24, color="#c9ccd1")
    a2.axvline(se["MaxDD"], color=GREEN, lw=1.6, label=f"V7.2 {se['MaxDD']:.1%}")
    a2.axvline(so["MaxDD"], color=ORANGE, lw=1.2, ls="--", label=f"V7.1 {so['MaxDD']:.1%}")
    a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.set_title("Max drawdown of the 216 settings", loc="left")
    a2.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "fig_stability.pdf")
    macros |= {"memSharpeLo": num(mem[:, 0].min()), "memSharpeHi": num(mem[:, 0].max()), "memDDLo": pct(mem[:, 1].min()), "memDDHi": pct(mem[:, 1].max()),
               "ensBeatsDD": pct((mem[:, 1] < se["MaxDD"]).mean(), 0), "ensBeatsSh": pct((mem[:, 0] < se["Sharpe"]).mean(), 0)}

    # ---- section 1: the walk-forward path (settings re-chosen each January from 2004..year before; research/wf_2008_full.py)
    import json
    wfs = json.load(open(os.path.join(OUT, "wf_settings.json")))["years"]
    parts = []
    for y, p_ in sorted(wfs.items()):
        kw = dict(vol_lookback=p_["vol_lookback"], weight_lookback=p_["weight_lookback"], brake_on=p_["brake_on"], brake_off=p_["brake_off"],
                  caps={"XOM": p_["xom_cap"]}, hmm_params={} if p_["hmm_vol_window"] == 20 else {"vol_window": p_["hmm_vol_window"]})
        kw |= {"bond": None} if p_["bond_enter"] == "off" else {"bond_enter": p_["bond_enter"]}
        c_ = cfg.but(**kw)
        Wy = vt.build_targets(c_, market, hmms[vt._hmm_key(c_.hmm_params)])
        parts.append(Wy[Wy.index.year == int(y)])
    reswf = eng(pd.concat(parts), cfg)
    O8 = "2008-01-01"
    rwf = reswf.returns.loc[O8:]
    r8, rw8, spx8 = r.loc[O8:], rw.loc[O8:], spx.loc[O8:]
    P8 = [("2008--now", (O8, None)), ("2008--2019", (O8, "2019-12-31")), ("2020--now", ("2020-01-01", None))]
    lines = []
    for name, x in (("\\textbf{Walk-forward path}", rwf), ("V7.1 (hindsight)", rw8), ("V7.2 (ensemble, traded)", r8), ("S\\&P 500 (SPY)", spx8)):
        cells = []
        for _, per in P8:
            s_ = stats(analytics.window(x, per))
            cells += [pct(s_["CAGR"]), num(s_["Sharpe"]), pct(s_["MaxDD"])]
        full = stats(x)
        lines.append(f"{name} & " + " & ".join(cells) + f" & {num(full['Calmar'])} & {pct(full['Vol'])} & \\${full['NAV'] / 1000:,.0f}k \\\\")
    with open(os.path.join(OUT, "tab_wf.tex"), "w") as f:
        f.write("\n".join(lines))
    swf_, ssp8, sen8 = stats(rwf), stats(spx8), stats(r8)
    macros |= {"enCAGR": pct(sen8["CAGR"]), "enSharpe": num(sen8["Sharpe"]), "enMaxDD": pct(sen8["MaxDD"])}
    yw = (1 + rwf).groupby(rwf.index.year).prod() - 1
    ys = (1 + spx8).groupby(spx8.index.year).prod() - 1
    abw = analytics.alpha_beta(rwf, market.ret["SPY"], market.cash * 0)
    macros |= {"wfCAGR": pct(swf_["CAGR"]), "wfSharpe": num(swf_["Sharpe"]), "wfMaxDD": pct(swf_["MaxDD"]), "wfCalmar": num(swf_["Calmar"]),
               "wfVol": pct(swf_["Vol"]), "wfNAV": f"\\${swf_['NAV'] / 1000:,.0f}k", "wfTot": pct(swf_["NAV"] / 100000 - 1, 0),
               "spCAGR": pct(ssp8["CAGR"]), "spSharpe": num(ssp8["Sharpe"]), "spMaxDD": pct(ssp8["MaxDD"]), "spCalmar": num(ssp8["Calmar"]),
               "spNAV": f"\\${ssp8['NAV'] / 1000:,.0f}k", "spTot": pct(ssp8["NAV"] / 100000 - 1, 0), "spVol": pct(ssp8["Vol"]),
               "wfAlpha": pct(abw["alpha/yr"]), "wfAlphaT": num(abw["alpha t"]), "wfBeta": num(abw["beta"]),
               "wfWorst": f"{pct(yw.min(), 1, True)} ({yw.idxmin()})", "wfEight": pct(yw.loc[2008], 1, True), "spEight": pct(ys.loc[2008], 1, True),
               "wfDown": f"{(yw < 0).sum()} of {len(yw)}"}
    lines = []
    for y, p_ in sorted(wfs.items()):
        bond = "off" if p_["bond_enter"] == "off" else num(float(p_["bond_enter"]))
        lines.append(f"{y} & {p_['vol_lookback']} & {p_['weight_lookback']} & {pct(p_['brake_on'], 0)} & {pct(p_['brake_off'], 0)} & {bond} & {pct(p_['xom_cap'], 0)} & "
                     f"{p_['hmm_vol_window']} & {pct(yw.loc[int(y)], 1, True)} & {pct(ys.loc[int(y)], 1, True)} \\\\")
    with open(os.path.join(OUT, "tab_wf_settings.tex"), "w") as f:
        f.write("\n".join(lines))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 4.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.28})
    for name, x, col, ls, lw in (("Walk-forward path", rwf, ORANGE, "-", 1.5), ("V7.1 (hindsight)", rw8, BLUE, "--", 0.9), ("S&P 500", spx8, GREY, "-", 0.9)):
        g = 100000 * (1 + x).cumprod()
        a1.plot(g.index, g, color=col, ls=ls, lw=lw, label=f"{name} (${g.iloc[-1] / 1000:,.0f}k)".replace("$", r"\$"))
        a2.plot(g.index, g / g.cummax() - 1, color=col, ls=ls, lw=lw * 0.8)
    for y in range(2009, rwf.index[-1].year + 1):
        a1.axvline(pd.Timestamp(f"{y}-01-01"), color="#d0d7de", lw=0.5, zorder=0)
    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k".replace("$", r"\$")))
    a1.legend(frameon=False, loc="upper left")
    a1.set_title("Walk-forward path: \\$100k from 2 January 2008 (grey lines: each January's re-fit)", loc="left")
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.set_title("Drawdown from previous peak", loc="left")
    a2.xaxis.set_major_locator(mdates.YearLocator(3))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save(fig, "fig_wf.pdf")

    # ---- section 2: the ensemble's 216 settings as a range of outcomes (2008-now)
    M = pd.concat([x.loc[O8:] for x in mem_r], axis=1).fillna(0.0)
    G = 100000 * (1 + M).cumprod()
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    q = G.quantile([0.05, 0.25, 0.5, 0.75, 0.95], axis=1).T
    ax.fill_between(q.index, q[0.05], q[0.95], color=GREEN, alpha=0.12, lw=0, label="5-95% of the 216 settings")
    ax.fill_between(q.index, q[0.25], q[0.75], color=GREEN, alpha=0.25, lw=0, label="25-75%")
    ax.plot(q.index, q[0.5], color=GREEN, lw=0.8, ls=":", label="median setting")
    for name, x, col, ls, lw in (("walk-forward path", rwf, ORANGE, "-", 1.4), ("traded average (ensemble)", r8, GREEN, "-", 1.2), ("S&P 500", spx8, GREY, "-", 0.9)):
        g = 100000 * (1 + x).cumprod()
        ax.plot(g.index, g, color=col, ls=ls, lw=lw, label=name)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k".replace("$", r"\$")))
    ax.legend(frameon=False, loc="upper left", fontsize=7.2)
    ax.set_title("Range of outcomes: \\$100k from 2008 under each of the 216 settings", loc="left")
    save(fig, "fig_fan.pdf")
    ms = pd.DataFrame([stats(M[c]) for c in M.columns])
    lines = []
    for lab, qq in (("5th percentile (bad luck)", 0.05), ("25th percentile", 0.25), ("Median setting", 0.5), ("75th percentile", 0.75), ("95th percentile (good luck)", 0.95)):
        lines.append(f"{lab} & {pct(ms['CAGR'].quantile(qq))} & {num(ms['Sharpe'].quantile(qq))} & {pct(ms['MaxDD'].quantile(qq))} & {num(ms['Calmar'].quantile(qq))} & \\${ms['NAV'].quantile(qq) / 1000:,.0f}k \\\\")
    lines.append("\\midrule")
    for lab, x in (("Walk-forward path", rwf), ("Traded average (ensemble)", r8), ("S\\&P 500", spx8)):
        s_ = stats(x)
        lines.append(f"{lab} & {pct(s_['CAGR'])} & {num(s_['Sharpe'])} & {pct(s_['MaxDD'])} & {num(s_['Calmar'])} & \\${s_['NAV'] / 1000:,.0f}k \\\\")
    with open(os.path.join(OUT, "tab_members.tex"), "w") as f:
        f.write("\n".join(lines))
    macros |= {"pBeatSh": pct((ms["Sharpe"] > ssp8["Sharpe"]).mean(), 0), "pBeatRet": pct((ms["CAGR"] > ssp8["CAGR"]).mean(), 0),
               "pBeatCal": pct((ms["Calmar"] > ssp8["Calmar"]).mean(), 0), "pDDfifteen": pct((ms["MaxDD"] < -0.15).mean(), 0),
               "pDDtwenty": pct((ms["MaxDD"] < -0.20).mean(), 0), "pDDtwentyfive": pct((ms["MaxDD"] < -0.25).mean(), 0),
               "wfRankSh": pct((ms["Sharpe"] < swf_["Sharpe"]).mean(), 0), "nMembers": str(len(ms))}

    # ---- figure 6: rolling 12-month return
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    ax.plot(y1.index, y1, color=GREEN, lw=0.9, label="V7.2")
    ax.plot(y1s.index, y1s, color=GREY, lw=0.8, label="S&P 500")
    ax.axhline(0, color=INK, lw=0.6)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(frameon=False, loc="lower right", ncol=2, bbox_to_anchor=(1.0, 0.98))
    ax.set_title("Rolling 12-month return", loc="left")
    ax.xaxis.set_major_locator(mdates.YearLocator(3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save(fig, "fig_rolling.pdf")

    # ---- figure 7: monthly return heatmap (V7)
    mr = (1 + r).groupby([idx.year, idx.month]).prod() - 1
    grid = mr.unstack()
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    lim = np.nanmax(np.abs(grid.to_numpy()))
    ax.pcolormesh(np.arange(13) - 0.5, np.arange(len(grid) + 1) - 0.5, np.ma.masked_invalid(grid.to_numpy()), cmap="RdYlGn", vmin=-lim, vmax=lim,
                  edgecolors="white", linewidth=0.5)
    ax.invert_yaxis()
    for (i, j), v in np.ndenumerate(grid.to_numpy()):
        if not np.isnan(v):
            ax.text(j, i, f"{v * 100:.1f}", ha="center", va="center", fontsize=6.3, color=INK)
    yr = (1 + r).groupby(idx.year).prod() - 1
    ax.set_xticks(range(12), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_yticks(range(len(grid)), [f"{y}  ({yr.loc[y] * 100:+.1f}%)" for y in grid.index], fontsize=7)
    ax.grid(False)
    ax.set_title("V7.2 monthly returns, % (year total in brackets)", loc="left")
    save(fig, "fig_monthly.pdf")

    # ---- figure 8: monthly scatter vs S&P 500 and monthly return distribution
    mv = (1 + r).resample("M").prod() - 1
    ms = (1 + spx).resample("M").prod() - 1
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7))
    a1.scatter(ms, mv, s=7, color=GREEN, alpha=0.6)
    b, a = np.polyfit(ms, mv, 1)
    xs = np.linspace(ms.min(), ms.max(), 10)
    a1.plot(xs, a + b * xs, color=INK, lw=1)
    a1.plot(xs, xs, color=GREY, lw=0.7, ls="--")
    a1.axhline(0, color=GREY, lw=0.5)
    a1.axvline(0, color=GREY, lw=0.5)
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a1.set_xlabel("S&P 500 monthly return")
    a1.set_ylabel("V7.2 monthly return")
    a1.set_title(f"Monthly returns: slope {b:.2f} (dashed = 1)", loc="left")
    bins = np.linspace(-0.18, 0.14, 33)
    a2.hist(ms, bins=bins, color="#c9ccd1", label="S&P 500")
    a2.hist(mv, bins=bins, color=GREEN, alpha=0.75, label="V7.2")
    a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.legend(frameon=False)
    a2.set_title(f"Monthly returns: worst V7.2 {mv.min():.1%}, S&P {ms.min():.1%}".replace("%", "%"), loc="left")
    fig.tight_layout()
    save(fig, "fig_scatter.pdf")
    macros |= {"mUp": pct((mv > 0).mean(), 0), "msUp": pct((ms > 0).mean(), 0)}

    # ---- figure 9: rolling 3-year Sharpe
    rs = lambda x: x.rolling(756).mean() / x.rolling(756).std() * np.sqrt(252)
    fig, ax = plt.subplots(figsize=(6.6, 2.2))
    ax.plot(idx, rs(r), color=GREEN, lw=1, label="V7.2")
    ax.plot(idx, rs(spx), color=GREY, lw=0.9, label="S&P 500")
    ax.axhline(0, color=INK, lw=0.5)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_title(f"Rolling 3-year Sharpe ratio (V7.2 ahead {(rs(r) > rs(spx)).loc[rs(r).notna()].mean():.0%} of the time)", loc="left")
    ax.xaxis.set_major_locator(mdates.YearLocator(3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save(fig, "fig_rolling_sharpe.pdf")

    # ---- table: largest drawdowns
    c = (1 + r).cumprod()
    dd = c / c.cummax() - 1
    used = pd.Series(False, index=idx)
    lines = []
    for _ in range(6):
        tr = dd.where(~used).idxmin()
        pk = c.loc[:tr].idxmax()
        after = c.loc[tr:][c.loc[tr:] >= c.loc[pk]]
        rec = after.index[0] if len(after) else None
        spx_same = (1 + spx.loc[pk:tr]).prod() - 1
        lines.append(f"{pk.date()} & {tr.date()} & {rec.date() if rec is not None else 'not yet'} & {pct(dd.loc[tr])} & {pct(spx_same)} & "
                     f"{(tr - pk).days} & {(rec - tr).days if rec is not None else '--'} \\\\")
        used.loc[pk:(rec if rec is not None else idx[-1])] = True
    with open(os.path.join(OUT, "tab_drawdowns.tex"), "w") as f:
        f.write("\n".join(lines))

    # ---- table: alpha / beta
    lines = []
    for name, x in [("V7.2", r), ("V7.1 (fixed settings)", rw), ("V7.2 at 6\\% target", r6)]:
        ab = analytics.alpha_beta(analytics.window(x, PERIODS[0][1]), market.ret["SPY"], market.cash * 0)
        lines.append(f"{name} & {pct(ab['alpha/yr'])} & {num(ab['alpha t'])} & {num(ab['beta'])} & {num(ab['corr'])} & {pct(ab['up capture'], 0)} & {pct(ab['down capture'], 0)} \\\\")
    with open(os.path.join(OUT, "tab_alpha.tex"), "w") as f:
        f.write("\n".join(lines))

    # ---- why it works: volatility is predictable, returns are not
    R5 = market.ret[list(cfg.assets)].reindex(idx)
    spy = R5["SPY"]
    vix = store.prices("^VIX", start="2007-01-01", refresh=False)["^VIX"].reindex(idx).ffill() / 100
    fwd_vol = spy[::-1].rolling(21).std()[::-1].shift(-1) * np.sqrt(252)
    fwd_ret = (1 + spy)[::-1].rolling(21).apply(np.prod, raw=True)[::-1].shift(-1) - 1
    past_vol = spy.rolling(21).std() * np.sqrt(252)
    hac = lambda y, X, lags: sm.OLS(y, sm.add_constant(X), missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    lines = []
    for lab, x in (("SPY volatility, past 21 days", past_vol), ("SPY volatility, past 63 days", spy.rolling(63).std() * np.sqrt(252)),
                   ("HMM volatility forecast", hmm["fvol"].reindex(idx).ffill()), ("VIX", vix), ("HMM probability of stress", hmm["p_stress"].reindex(idx).ffill()),
                   ("SPY return, past 12 months", (1 + spy).rolling(252).apply(np.prod, raw=True) - 1)):
        is_vol = "volatility" in lab or lab == "VIX"
        fv = hac(np.log(fwd_vol), np.log(x.clip(lower=1e-4)) if is_vol else x, 21)
        fr = hac(fwd_ret, x, 21)
        lines.append(f"{lab} & {num(fv.rsquared)} & {num(fv.tvalues.iloc[1], 1)} & {num(fr.rsquared, 3)} & {num(fr.tvalues.iloc[1], 1)} \\\\")
        if lab == "VIX":
            macros |= {"rVolVix": num(fv.rsquared), "rRetVix": num(fr.rsquared, 3)}
    with open(os.path.join(OUT, "tab_predict.tex"), "w") as f:
        f.write("\n".join(lines))
    q = pd.qcut(past_vol, 5, labels=False)
    qt = pd.DataFrame({"ret": fwd_ret.groupby(q).mean() * 12, "vol": fwd_vol.groupby(q).mean()})
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(6.6, 2.35))
    m = past_vol.notna() & fwd_vol.notna() & fwd_ret.notna()
    a1.scatter(past_vol[m][::4], fwd_vol[m][::4], s=2, color=BLUE, alpha=0.3)
    a1.set_xscale("log"); a1.set_yscale("log")
    pf = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0%}")
    for axis in (a1.xaxis, a1.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator([0.05, 0.1, 0.2, 0.4, 0.8]))
        axis.set_major_formatter(pf)
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a1.set_xlabel("past 21-day vol"); a1.set_ylabel("next 21-day vol")
    a1.set_title("Volatility persists", loc="left")
    a2.scatter(past_vol[m][::4], fwd_ret[m][::4], s=2, color=RED, alpha=0.3)
    a2.set_xscale("log"); a2.axhline(0, color=INK, lw=0.5)
    a2.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.05, 0.1, 0.2, 0.4, 0.8]))
    a2.xaxis.set_major_formatter(pf)
    a2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.set_xlabel("past 21-day vol"); a2.set_ylabel("next 21-day return")
    a2.set_title("Returns do not", loc="left")
    xq = np.arange(5)
    a3.bar(xq - 0.2, qt["vol"], width=0.4, color="#c9ccd1", label="next-month vol")
    a3.bar(xq + 0.2, qt["ret"], width=0.4, color=GREEN, label="next-month return (yearly)")
    a3.set_xticks(xq, ["calm", "", "", "", "wild"])
    a3.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a3.legend(frameon=False, fontsize=6.5, loc="upper left")
    a3.set_title("By past-vol fifth", loc="left")
    for ax in (a1, a2):
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    save(fig, "fig_why.pdf")
    macros |= {"qCalmRatio": num(qt["ret"].iloc[0] / qt["vol"].iloc[0]), "qWildRatio": num(qt["ret"].iloc[-1] / qt["vol"].iloc[-1]),
               "qVolMult": num(qt["vol"].iloc[-1] / qt["vol"].iloc[0], 1), "qRetMult": num(qt["ret"].iloc[-1] / qt["ret"].iloc[0], 1)}

    # ---- what timing adds: best fixed-weight copy (OLS on the five assets) vs V7
    fit = hac(r, R5, 5)
    bw = fit.params[list(cfg.assets)]
    lines = []

    def trow(name, x):
        s_ = stats(x)
        return f"{name} & {pct(s_['CAGR'])} & {num(s_['Sharpe'])} & {pct(s_['MaxDD'])} & {num(s_['Calmar'])} \\\\"
    copy_in = (R5 @ bw) * r.std() / (R5 @ bw).std()
    f1 = hac(r.loc[:"2016"], R5.loc[:"2016"], 5)
    b1 = f1.params[list(cfg.assets)]
    copy_out = (R5.loc["2017":] @ b1) * r.loc[:"2016"].std() / (R5.loc[:"2016"] @ b1).std()
    lines += [trow("V7.2, 2007--now", r), trow("Best fixed-weight copy, 2007--now (in-sample)", copy_in), "\\midrule",
              trow("V7.2, 2017--now", r.loc["2017":]), trow("Copy fitted on 2007--16, held 2017--now", copy_out)]
    with open(os.path.join(OUT, "tab_timing.tex"), "w") as f:
        f.write("\n".join(lines))
    mvv = (1 + r).resample("M").prod() - 1
    mss = (1 + spx).resample("M").prod() - 1
    up_b = hac(mvv[mss > 0], mss[mss > 0], 3).params.iloc[1]
    dn_b = hac(mvv[mss < 0], mss[mss < 0], 3).params.iloc[1]
    w10 = mss <= mss.quantile(0.10)
    macros |= {"tR": pct(fit.rsquared, 0), "tWeights": ", ".join(f"{a} {bw[a]:.2f}" for a in cfg.assets), "betaUp": num(up_b), "betaDn": num(dn_b),
               "worstTenS": pct(mss[w10].mean(), 1, True), "worstTenV": pct(mvv[w10].mean(), 1, True)}

    # ---- factor regression (Fama-French 5 + momentum, then + gold, Treasuries, dollar)
    ff = fama_french()
    if ff is not None:
        F = ff.join(R5[["GLD", "TLT"]], how="inner").dropna()
        y = r.reindex(F.index)
        lines = []
        for lab, cols in (("Fama--French 5 + momentum", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]),
                          ("\\quad + gold, Treasuries", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "GLD", "TLT"])):
            f_ = hac(y, F[cols], 5)
            g = lambda k: num(f_.params[k]) if k in f_.params else "--"
            lines.append(f"{lab} & {pct(f_.params['const'] * 252)} & {num(f_.tvalues['const'], 1)} & {g('Mkt-RF')} & {g('HML')} & {g('Mom')} & "
                         f"{g('GLD')} & {g('TLT')} & {num(f_.rsquared)} \\\\")
        with open(os.path.join(OUT, "tab_factors.tex"), "w") as f:
            f.write("\n".join(lines))
        macros |= {"ffEnd": F.index[-1].strftime("%B %Y")}

    # ---- real-money settings: exposure cap and trading costs
    lines = []
    for lab, c_ in (("Cap 1x (no borrowing)", cfg.but(max_exposure=1.0)), ("Cap 1.5x", cfg.but(max_exposure=1.5)), ("Cap 2x (chosen)", cfg)):
        lines.append(trow(lab, run(c_).returns))
    lines.append("\\midrule")
    for bps in (10, 20):
        lines.append(trow(f"Costs {bps} bps per trade (backtest: 5)", run(cfg.but(cost_bps=float(bps))).returns))
    with open(os.path.join(OUT, "tab_risk.tex"), "w") as f:
        f.write("\n".join(lines))

    last6 = analytics.window(r, (idx[-1] - pd.DateOffset(months=6), None))
    last6s = analytics.window(spx, (idx[-1] - pd.DateOffset(months=6), None))
    macros |= {"lastSix": pct((1 + last6).prod() - 1, 1, True), "lastSixS": pct((1 + last6s).prod() - 1, 1, True)}
    macros["wSharpe"] = "1.04"  # strict walk-forward, every setting re-chosen yearly from past data only, 2008-now (research/wf_2008_full.py)
    with open(os.path.join(OUT, "numbers.tex"), "w") as f:
        f.write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()))
    print("assets written to", OUT, "|", {k: macros[k] for k in ("vSharpe", "vCAGR", "vMaxDD", "wSharpe", "lastSix")})


if __name__ == "__main__":
    main()
