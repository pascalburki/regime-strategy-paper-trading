import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v3 as v

warnings.filterwarnings("ignore")

CALM_EXP, MODERATE_EXP = 0.75, 0.5
HORIZON = 20
MIN_HISTORY = 252
QUICK_REVERSAL_DAYS = 5
NAMES = {v.CALM: "calm", v.MODERATE: "moderate", v.STRESS: "stress"}
PERIODS = [("2008-now", (None, None)), ("2022", v.YEAR_2022), ("2021-now", v.CHECK)]


def load():
    px, rets, _ = v.load_data()
    labels = pd.read_csv(v.LABELS_FILE, index_col=0, parse_dates=True)[v.ASSETS].astype(int)
    corr = rets["SPY"].rolling(v.CORR_WINDOW).corr(rets[v.BOND])
    idx = labels.index.intersection(rets.index)
    bonds_ok = (corr < 0).reindex(idx).fillna(False)
    return px, rets, labels.loc[idx], bonds_ok


def exposure_matched(rets, labels, bonds_ok):
    rf = rets[v.CASH]
    r, to, held, _ = v.simulate(v.target_weights(labels, bonds_ok, CALM_EXP, MODERATE_EXP), rets)
    exposure = held[v.ASSETS].sum(axis=1).iloc[1:]
    avg = exposure.mean()

    mix_target = pd.DataFrame({a: avg / len(v.ASSETS) for a in v.ASSETS}, index=labels.index)
    mix_target[v.CASH] = 1 - avg
    mix, mix_to, _, _ = v.simulate(mix_target, rets, band=0.0)
    r, mix = r.iloc[1:], mix.iloc[1:]

    print("=" * 100)
    print("1. EXPOSURE-MATCHED BENCHMARK")
    print("=" * 100)
    print(f"v3 average invested share 2008-now: {avg:.1%} (rest in BIL)")
    for pname, period in PERIODS:
        print(f"   {pname}: v3 average invested share {v.window(exposure, period).mean():.1%}")
    print(f"Benchmark: {avg:.1%} equal-weight 5 ETFs + {1 - avg:.1%} BIL, rebalanced daily, {v.COST_BPS:.0f} bps costs "
          f"(turnover {mix_to.iloc[1:].mean() * 252:.2f}x/yr vs v3 {to.iloc[1:].mean() * 252:.2f}x/yr)\n")
    for pname, period in PERIODS:
        t = pd.DataFrame({
            "v3 (calm 0.75 / mod 0.5)": v.stats(v.window(r, period), rf),
            f"Fixed mix {avg:.0%} B&H + {1 - avg:.0%} BIL": v.stats(v.window(mix, period), rf),
        }).T
        print(f"--- {pname} ---")
        print(t.to_string(), "\n")
    print("Block bootstrap of the Sharpe difference, v3 minus fixed mix:")
    ex_v3, ex_mix = r - rf.reindex(r.index), mix - rf.reindex(mix.index)
    for pname, period in [("2008-now", (None, None)), ("2021-now", v.CHECK)]:
        v.print_bootstrap(pname, v.window(ex_v3, period), v.window(ex_mix, period))
    print()


def referee(px):
    out, fell, naive = {}, {}, {}
    for a in v.ASSETS:
        lr = np.log(px[a] / px[a].shift(1))
        trailing = lr.rolling(HORIZON).std()
        forward = trailing.shift(-HORIZON)
        lo = trailing.expanding(min_periods=MIN_HISTORY).quantile(1 / 3)
        hi = trailing.expanding(min_periods=MIN_HISTORY).quantile(2 / 3)
        ref = pd.Series(np.where(forward > hi, v.STRESS, np.where(forward < lo, v.CALM, v.MODERATE)), index=px.index, dtype=float)
        ref[forward.isna() | lo.isna()] = np.nan
        out[a] = ref
        nv = pd.Series(np.where(trailing > hi, v.STRESS, np.where(trailing < lo, v.CALM, v.MODERATE)), index=px.index, dtype=float)
        nv[lo.isna()] = np.nan
        naive[a] = nv
        f = (px[a].shift(-HORIZON) < px[a]).astype(float)
        f[px[a].shift(-HORIZON).isna()] = np.nan
        fell[a] = f
    return pd.DataFrame(out), pd.DataFrame(fell), pd.DataFrame(naive)


def confusion(lab, ref):
    m = pd.crosstab(lab.map(NAMES), ref.map(NAMES), rownames=["HMM said"], colnames=["next 20 days were"])
    order = ["calm", "moderate", "stress"]
    m = m.reindex(index=order, columns=order, fill_value=0)
    acc = np.trace(m.to_numpy()) / m.to_numpy().sum()
    base_label = ref.value_counts().idxmax()
    base = (ref == base_label).mean()
    return m, acc, NAMES[int(base_label)], base


def accuracy(px, labels):
    ref, fell, naive = referee(px)
    ref, fell, naive = ref.reindex(labels.index), fell.reindex(labels.index), naive.reindex(labels.index)
    print("=" * 100)
    print("2a. REGIME ACCURACY: HMM label vs realized volatility over the next 20 trading days")
    print("=" * 100)
    summary = []
    pooled_l, pooled_r = [], []
    for a in v.ASSETS:
        ok = ref[a].notna()
        lab, r = labels[a][ok], ref[a][ok].astype(int)
        pooled_l.append(lab)
        pooled_r.append(r)
        m, acc, base_name, base = confusion(lab, r)
        stress_hit = m.loc["stress", "stress"] / m.loc["stress"].sum()
        stress_caught = m.loc["stress", "stress"] / m["stress"].sum()
        summary.append({"asset": a, "days": len(lab), "accuracy": acc, "always-guess baseline": base,
                        "baseline label": base_name, "naive: today's vol third": (naive[a][ok] == r).mean(),
                        "when HMM said stress, it was": stress_hit,
                        "of real stress, HMM flagged": stress_caught})
        print(f"\n{a}: accuracy {acc:.1%} vs {base:.1%} by always guessing '{base_name}'")
        print(m.to_string())
    lab, r = pd.concat(pooled_l, ignore_index=True), pd.concat(pooled_r, ignore_index=True)
    nv = pd.concat([naive[a][ref[a].notna()] for a in v.ASSETS], ignore_index=True)
    m, acc, base_name, base = confusion(lab, r)
    summary.append({"asset": "ALL", "days": len(lab), "accuracy": acc, "always-guess baseline": base,
                    "baseline label": base_name, "naive: today's vol third": (nv == r).mean(),
                    "when HMM said stress, it was": m.loc["stress", "stress"] / m.loc["stress"].sum(),
                    "of real stress, HMM flagged": m.loc["stress", "stress"] / m["stress"].sum()})
    print(f"\nALL ASSETS POOLED: accuracy {acc:.1%} vs {base:.1%} by always guessing '{base_name}'")
    print(m.to_string())
    print("\nSummary:")
    print(pd.DataFrame(summary).set_index("asset").to_string(float_format=lambda x: f"{x:.1%}"))
    print()
    return ref, fell


RULES = {
    ("calm", "stress"): ("exit", "next 20d stress OR price fell", lambda r, f: (r == v.STRESS) | (f == 1)),
    ("moderate", "stress"): ("exit", "next 20d stress OR price fell", lambda r, f: (r == v.STRESS) | (f == 1)),
    ("stress", "calm"): ("re-entry", "next 20d calm", lambda r, f: r == v.CALM),
    ("stress", "moderate"): ("re-entry", "next 20d not stress", lambda r, f: r != v.STRESS),
    ("calm", "moderate"): ("resize", "next 20d not calm", lambda r, f: r != v.CALM),
    ("moderate", "calm"): ("resize", "next 20d calm", lambda r, f: r == v.CALM),
}


def switches(labels, ref, fell):
    print("=" * 100)
    print("2b. EVERY REGIME SWITCH: was it right?")
    print("=" * 100)
    rows = []
    for a in v.ASSETS:
        lab = labels[a]
        prev = lab.shift(1)
        changed = lab.index[(lab != prev) & prev.notna()]
        positions = {d: i for i, d in enumerate(lab.index)}
        for d in changed:
            frm, to = NAMES[int(prev[d])], NAMES[int(lab[d])]
            kind, rule_txt, rule = RULES[(frm, to)]
            if pd.isna(ref[a][d]):
                continue
            i = positions[d]
            nxt = lab.iloc[i + 1:i + 1 + QUICK_REVERSAL_DAYS]
            rows.append({"asset": a, "date": d.date(), "from": frm, "to": to, "kind": kind, "rule": rule_txt,
                         "correct": bool(rule(ref[a][d], fell[a][d])),
                         "baseline": float(rule(ref[a].dropna(), fell[a].reindex(ref[a].dropna().index)).mean()),
                         "reversed_within_5d": bool((nxt == prev[d]).any())})
    sw = pd.DataFrame(rows)
    sw.to_csv(os.path.join(v.OUT_DIR, "v3_switches.csv"), index=False)

    def table(g):
        return pd.Series({"switches": len(g), "hit rate": g.correct.mean(), "coin-flip baseline": g.baseline.mean(),
                          "reversed within 5 days": g.reversed_within_5d.mean()})

    print("\nBy switch type (all assets). Baseline = share of ALL days where the same rule would have been true anyway:")
    t = sw.groupby(["kind", "from", "to", "rule"]).apply(table)
    print(t.to_string(float_format=lambda x: f"{x:.1%}" if x <= 1 else f"{x:.0f}"))
    print("\nExits and re-entries by asset:")
    t = sw[sw.kind != "resize"].groupby(["asset", "kind"]).apply(table).unstack("kind")
    print(t.to_string(float_format=lambda x: f"{x:.1%}" if x <= 1 else f"{x:.0f}"))
    for kind in ["exit", "re-entry"]:
        g = sw[sw.kind == kind]
        print(f"\nALL {kind.upper()}S: {len(g)} switches, hit rate {g.correct.mean():.1%} vs baseline {g.baseline.mean():.1%}, "
              f"{g.reversed_within_5d.mean():.0%} reversed within 5 days")
    years = (labels.index[-1] - labels.index[0]).days / 365.25
    print(f"\nTotal switches: {len(sw)} across 5 assets over {years:.1f} years = {len(sw) / years / 5:.0f} per asset per year")
    print()


def trade_list(rets, labels, bonds_ok):
    _, _, held, traded = v.simulate(v.target_weights(labels, bonds_ok, CALM_EXP, MODERATE_EXP), rets)
    R = rets.reindex(held.index)
    contrib = held * R.fillna(0) - traded.abs() * v.COST_BPS / 1e4
    print("=" * 100)
    print("3. TRADE LIST PER ASSET (a trade = from buying into an asset until it is fully sold)")
    print("=" * 100)
    trades = []
    for a in v.ASSETS:
        in_pos = (held[a] > 1e-9).to_numpy()
        i, n = 0, len(in_pos)
        while i < n:
            if not in_pos[i]:
                i += 1
                continue
            s = i
            while i < n and in_pos[i]:
                i += 1
            e = i - 1
            is_open = i >= n
            pnl = contrib[a].iloc[max(s - 1, 0):e + 1].sum()
            px_ret = (1 + R[a].iloc[s:e + 1]).prod() - 1
            trades.append({"asset": a, "entry": held.index[max(s - 1, 0)].date(), "exit": None if is_open else held.index[e].date(),
                           "days": e - s + 1, "avg_size": held[a].iloc[s:e + 1].mean(),
                           "asset_return": px_ret, "pnl_pct_of_portfolio": pnl, "open": is_open})
    tl = pd.DataFrame(trades)
    tl.to_csv(os.path.join(v.OUT_DIR, "v3_trades.csv"), index=False)
    closed = tl[~tl.open]

    def summarize(g):
        wins, losses = g[g.pnl_pct_of_portfolio > 0], g[g.pnl_pct_of_portfolio <= 0]
        return pd.Series({
            "trades": len(g),
            "per year": len(g) / ((labels.index[-1] - labels.index[0]).days / 365.25),
            "median days held": g.days.median(),
            "win rate": len(wins) / len(g),
            "avg win (% of portfolio)": wins.pnl_pct_of_portfolio.mean() * 100,
            "avg loss (% of portfolio)": losses.pnl_pct_of_portfolio.mean() * 100,
            "avg win (asset move)": wins.asset_return.mean() * 100,
            "avg loss (asset move)": losses.asset_return.mean() * 100,
            "profit factor": wins.pnl_pct_of_portfolio.sum() / -losses.pnl_pct_of_portfolio.sum(),
            "total P&L (% of portfolio)": g.pnl_pct_of_portfolio.sum() * 100,
        })

    t = closed.groupby("asset").apply(summarize).reindex(v.ASSETS)
    t.loc["ALL"] = summarize(closed)
    print(t.to_string(float_format=lambda x: f"{x:,.2f}"))
    if tl.open.any():
        print(f"\nOpen now (not counted): {', '.join(tl[tl.open].asset)}")
    print("Avg win/loss in 'asset move' = the asset's own % move while held; '% of portfolio' = P&L after sizing and costs.")
    print()


def main():
    pd.options.display.float_format = "{:,.3f}".format
    pd.options.display.width = 220
    pd.options.display.max_columns = 30
    px, rets, labels, bonds_ok = load()
    print(f"Regime labels {labels.index[0].date()} to {labels.index[-1].date()}, best cell calm {CALM_EXP} / moderate {MODERATE_EXP}\n")
    exposure_matched(rets, labels, bonds_ok)
    ref, fell = accuracy(px, labels)
    switches(labels, ref, fell)
    trade_list(rets, labels, bonds_ok)


if __name__ == "__main__":
    main()
