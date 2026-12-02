import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qlab import analytics, engine, portfolio
from qlab.portfolio.constraints import cap_weights
from qlab.portfolio.scaling import realized_vol
from qlab.strategies import hmm_vol_bands as ruleg
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")

PERIODS = [("FULL", ("2007-02-01", None)), ("2007-2019", ("2007-02-01", "2019-12-31")), ("2020-now", ("2020-01-01", None))]
N_MC, BLOCK, HORIZON, N_SHIFT = 5000, 21, 5 * 252, 500
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
COLORS = {"Vol target + brake (fixed)": "#1a7f37", "Vol target + brake (walk-forward)": "#2f6fdb", "SPX buy & hold": MUTED}


def sharpe_z(r):
    x = r.dropna().to_numpy()
    n, sr = len(x), x.mean() / x.std(ddof=1)
    g3, g4 = sps.skew(x), sps.kurtosis(x, fisher=False)
    se = np.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) / (n - 1))
    return sr, se, n, g3, g4


def deflated_sharpe(r, trial_srs_daily):
    sr, se, n, g3, g4 = sharpe_z(r)
    N, v = len(trial_srs_daily), np.var(trial_srs_daily, ddof=1)
    gamma = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - gamma) * sps.norm.ppf(1 - 1 / N) + gamma * sps.norm.ppf(1 - 1 / (N * np.e)))
    return sps.norm.cdf((sr - sr0) / se), sr0 * np.sqrt(252)


def memmel_z(a, b):
    a, b = a.align(b, join="inner")
    x, y = a.to_numpy(), b.to_numpy()
    n = len(x)
    s1, s2 = x.mean() / x.std(ddof=1), y.mean() / y.std(ddof=1)
    rho = np.corrcoef(x, y)[0, 1]
    v = (2 - 2 * rho + 0.5 * (s1 ** 2 + s2 ** 2 - 2 * s1 * s2 * rho ** 2)) / n
    z = (s1 - s2) / np.sqrt(v)
    return z, 1 - sps.norm.cdf(z), rho


def path_stats(x):
    curve = np.cumprod(1 + x, axis=-1)
    dd = (curve / np.maximum.accumulate(curve, axis=-1) - 1).min(axis=-1)
    years = x.shape[-1] / 252
    cagr = curve[..., -1] ** (1 / years) - 1
    sh = x.mean(axis=-1) / x.std(axis=-1, ddof=1) * np.sqrt(252)
    return sh, dd, cagr / np.abs(dd), curve[..., -1] - 1


def block_paths(n, length, n_paths, rng):
    per = int(np.ceil(length / BLOCK))
    starts = rng.integers(0, n - BLOCK, (n_paths, per))
    return (starts[:, :, None] + np.arange(BLOCK)).reshape(n_paths, -1)[:, :length]


def main():
    pd.options.display.width = 250
    cfg = vt.Config()
    market, hmm = vt.load(cfg, refresh=False)
    fixed = vt.run(cfg, market, hmm)
    wf, _ = vt.run_walkforward(cfg, market, hmm)
    gwf, _ = ruleg.run_walkforward(ruleg.Config(), market, hmm)
    idx = fixed.returns.index
    series = {"Vol target + brake (fixed)": fixed.returns, "Vol target + brake (walk-forward)": wf.returns.reindex(idx).fillna(0.0),
              "Rule G + inverse vol (walk-forward)": gwf.returns.reindex(idx).fillna(0.0), "SPX buy & hold": market.ret["SPY"].reindex(idx)}
    spx = series["SPX buy & hold"]
    grid = pd.read_csv(os.path.join(ROOT, "results", "vol_target_grid_full_sample.csv"))
    trial_srs = grid["Sharpe"].to_numpy() / np.sqrt(252)

    print("=== 1. t-test (mean daily return > 0) and Sharpe Z-score (Mertens standard error: skew and fat tails included) ===")
    rows = {}
    for name, r in series.items():
        for p, per in PERIODS:
            x = analytics.window(r, per).dropna()
            t, pv = sps.ttest_1samp(x, 0.0, alternative="greater")
            sr, se, n, g3, g4 = sharpe_z(x)
            row = {"Sharpe (rf=0)": sr * np.sqrt(252), "t-stat mean>0": t, "p (t)": pv, "Sharpe Z": sr / se,
                   "Sharpe 95% CI lo": (sr - 1.96 * se) * np.sqrt(252), "Sharpe 95% CI hi": (sr + 1.96 * se) * np.sqrt(252),
                   "PSR (P true Sharpe>0)": sps.norm.cdf(sr / se), "skew": g3, "kurtosis": g4, "years": n / 252}
            if name != "SPX buy & hold":
                z, pz, rho = memmel_z(x, analytics.window(spx, per))
                tt, pt = sps.ttest_1samp(x - analytics.window(spx, per).reindex(x.index), 0.0)
                row |= {"Z Sharpe vs SPX": z, "p (Z vs SPX)": pz, "corr w SPX": rho, "t mean diff vs SPX": tt, "p (t diff)": pt}
            rows[(name, p)] = row
    t1 = pd.DataFrame(rows).T
    print(t1.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n=== 2. Deflated Sharpe ratio (corrects for picking the best of many tried settings) ===")
    x = analytics.window(series["Vol target + brake (fixed)"], PERIODS[0][1])
    for n_trials in (108, 500, 2000):
        srs = trial_srs if n_trials == 108 else np.resize(trial_srs, n_trials)
        dsr, sr0 = deflated_sharpe(x, srs)
        print(f"  {n_trials:5d} trials: Sharpe you'd expect from the best of pure luck {sr0:.2f}; P(true Sharpe > that) = {dsr:.3f}")
    xw = analytics.window(series["Vol target + brake (walk-forward)"], ("2009-01-01", None))
    sr, se, *_ = sharpe_z(xw)
    print(f"  Walk-forward (out of sample 2009-now): Sharpe {sr * np.sqrt(252):.2f}, Z {sr / se:.1f} - no deflation needed, it never saw its test years")

    print(f"\n=== 3. Monte Carlo: {N_MC} block-bootstrap histories ({BLOCK}-day blocks, same days for every strategy) ===")
    rng = np.random.default_rng(7)
    names = ["Vol target + brake (fixed)", "Vol target + brake (walk-forward)", "SPX buy & hold"]
    M = pd.concat([series[n] for n in names], axis=1).dropna().to_numpy().T
    paths = block_paths(M.shape[1], M.shape[1], N_MC, rng)
    mc = {n: path_stats(M[i][paths]) for i, n in enumerate(names)}
    rows = {}
    for n in names:
        sh, dd, cal, _ = mc[n]
        rows[n] = {"Sharpe p5": np.percentile(sh, 5), "Sharpe median": np.median(sh), "Sharpe p95": np.percentile(sh, 95),
                   "MaxDD p5 (bad)": np.percentile(dd, 5), "MaxDD median": np.median(dd), "MaxDD p95": np.percentile(dd, 95),
                   "Calmar p5": np.percentile(cal, 5), "Calmar median": np.median(cal)}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))
    for n in names[:2]:
        print(f"  {n}: beats SPX on Sharpe in {(mc[n][0] > mc['SPX buy & hold'][0]).mean():.1%} of histories, "
              f"smaller MaxDD in {(mc[n][1] > mc['SPX buy & hold'][1]).mean():.1%}, higher Calmar in {(mc[n][2] > mc['SPX buy & hold'][2]).mean():.1%}")

    print(f"\n=== 4. Forward Monte Carlo: {N_MC} simulated 5-year paths from the walk-forward history (2009-now) and SPX ===")
    fw_names = ["Vol target + brake (walk-forward)", "SPX buy & hold"]
    F = pd.concat([analytics.window(series[n], ("2009-01-01", None)) for n in fw_names], axis=1).dropna().to_numpy().T
    fpaths = block_paths(F.shape[1], HORIZON, N_MC, np.random.default_rng(11))
    fw = {n: path_stats(F[i][fpaths]) for i, n in enumerate(fw_names)}
    rows = {}
    for n in fw_names:
        sh, dd, cal, tot = fw[n]
        rows[n] = {"5y return p5": np.percentile(tot, 5), "5y return median": np.median(tot), "5y return p95": np.percentile(tot, 95),
                   "P(5y loss)": (tot < 0).mean(), "P(DD worse -10%)": (dd < -0.10).mean(), "P(DD worse -15%)": (dd < -0.15).mean(),
                   "P(DD worse -20%)": (dd < -0.20).mean(), "P(DD worse -30%)": (dd < -0.30).mean(), "worst DD p1": np.percentile(dd, 1)}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))

    print(f"\n=== 5. Random-timing test of the HMM brake: same brake days, shifted to {N_SHIFT} random dates ===")
    d = vt.direction(cfg, market)
    vol = realized_vol(d, market.ret, cfg.vol_lookback)
    ps = hmm["p_stress"].reindex(d.index).ffill()
    brake = (portfolio.exposure.vol_regime(ps, 9.0, cfg.brake_on, 1, cfg.brake_off) == 0.5).to_numpy()

    def run_brake(b):
        tgt = pd.Series(np.where(b, cfg.target_vol * cfg.brake_factor, cfg.target_vol), index=d.index)
        W = cap_weights(d.mul((tgt / vol).clip(0, cfg.max_exposure).fillna(1.0), axis=0), cfg.caps, "nav")
        st = analytics.stats(engine.run(W, market, cfg.execution, cfg.band_pct / len(cfg.assets), cfg.cost_bps).returns, pd.Series(0.0, index=d.index))
        return st["Sharpe rf=0"], st["MaxDD"], st["Calmar"]

    actual = run_brake(brake)
    none = run_brake(np.zeros_like(brake))
    rng = np.random.default_rng(3)
    shifts = rng.integers(252, len(brake) - 252, N_SHIFT)
    rand = np.array([run_brake(np.roll(brake, k)) for k in shifts])
    print(f"  Brake on {brake.mean():.0%} of days. Real HMM timing: Sharpe {actual[0]:.3f}, MaxDD {actual[1]:.1%}, Calmar {actual[2]:.3f}; "
          f"no brake: {none[0]:.3f}, {none[1]:.1%}, {none[2]:.3f}")
    for i, m in enumerate(["Sharpe", "MaxDD", "Calmar"]):
        print(f"  {m:6s}: random timing median {np.median(rand[:, i]):.3f} (p5 {np.percentile(rand[:, i], 5):.3f}, p95 {np.percentile(rand[:, i], 95):.3f}); "
              f"random beats the real HMM in {(rand[:, i] >= actual[i]).mean():.1%} of shifts (= p-value)")

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for i, (m, fmt) in enumerate([("Sharpe (rf = 0)", "{:.1f}"), ("Max drawdown", "{:.0%}"), ("Calmar", "{:.1f}")]):
        ax = axes[0, i]
        for n in names:
            ax.hist(mc[n][i], bins=60, alpha=0.55, color=COLORS[n], label=n)
        ax.set_title(f"Monte Carlo history: {m}", loc="left", color=INK, fontsize=11)
    axes[0, 0].legend(frameon=False, fontsize=8)
    ax = axes[1, 0]
    for n in fw_names:
        ax.hist(fw[n][1], bins=60, alpha=0.55, color=COLORS[n], label=n)
    ax.set_title("Forward 5 years: worst drawdown", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 1]
    for n in fw_names:
        ax.hist(fw[n][3], bins=80, alpha=0.55, color=COLORS[n], range=(-0.6, 2.5), label=n)
    ax.set_title("Forward 5 years: total return", loc="left", color=INK, fontsize=11)
    ax = axes[1, 2]
    ax.hist(rand[:, 2], bins=40, color="#c9ccd1", label="HMM brake at random dates")
    ax.axvline(actual[2], color="#1a7f37", lw=2, label=f"real HMM timing ({actual[2]:.2f})")
    ax.axvline(none[2], color="#e4572e", lw=1.5, ls="--", label=f"no brake ({none[2]:.2f})")
    ax.set_title("Random-timing test: Calmar", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    for ax in axes.ravel():
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
    fig.tight_layout()
    out = os.path.join(ROOT, "results", "significance_tests.png")
    fig.savefig(out, dpi=115, facecolor="white")
    t1.to_csv(os.path.join(ROOT, "results", "significance_tests.csv"))
    print(f"\nChart: {out}")


if __name__ == "__main__":
    main()
