import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v3 as v3
import backtest_v5 as v5
import backtest_v6 as v6

warnings.filterwarnings("ignore")

V5 = dict(universe="5 assets", sizing="inverse_vol", trend=0, target=None, alarm=0.5, features="vol+ret+corr")
V6_CHOSEN = {5: ("monthly", 6, "top half", "halve"), 10: ("monthly", 6, "top half", "off"),
             15: ("monthly", 6, "top half", "off"), 20: ("monthly", 6, "top half", "halve")}
PERIODS = [("2008-2020", ("2008-02-01", "2020-12-31")), ("2022", ("2022-01-01", "2022-12-31")),
           ("2021-now", ("2021-01-01", None))]


def xom_share(rets_index, W_df):
    gross = W_df.abs().sum(axis=1)
    return (W_df["XOM"] / gross.where(gross > 0)).reindex(rets_index)


def rows_for(name, r, to, ex, rf, xom):
    out = []
    for pname, period in PERIODS:
        s = v5.stats_row(r, to, ex, rf, period)
        s["XOM % of gross"] = v3.window(xom, period).mean()
        out.append({"strategy": name, "period": pname, **s})
    return out


def main():
    pd.options.display.width = 220
    rows = []

    px, rets, tbill = v5.load_data()
    lab = v5.Lab(px, rets, tbill, reuse=True)
    sig = lab.get_sig("5 assets", True)
    for label, cfg in [("v5", V5), ("v5 + bond rule", {**V5, "bond_rule": True})]:
        for cap in (False, True):
            c = {**cfg, "stock_cap": True} if cap else cfg
            r, to, ex = lab.run(c)
            W = pd.DataFrame(v5.target_weights(c, sig, lab.idx), index=lab.idx, columns=v5.CORE)
            rows += rows_for(f"{label}{' + 5% XOM cap' if cap else ''}", r, to, ex, lab.rf, xom_share(r.index, W))

    px6, rets6, tbill6, _ = v6.load_data()
    lab6 = v6.Lab(px6, rets6, tbill6, reuse=True)
    for n, cell in V6_CHOSEN.items():
        for cap in (False, True):
            r, to, ex = lab6.run(n, *cell, stock_cap=cap)
            W = lab6.base_cache[(n, *cell[:3])].copy()
            stress = lab6.stress[n].reindex(lab6.idx).fillna(False)
            if v6.ALARMS[cell[3]] < 1.0:
                W = W.where(~stress, W * v6.ALARMS[cell[3]])
            W[v6.BOND] = W[v6.BOND].where(lab6.bonds_neg & ~stress[v6.BOND], 0.0)
            if cap:
                W = pd.DataFrame(v5.cap_stocks(W.to_numpy(), v6.UNIVERSES[n]), index=W.index, columns=W.columns)
            rows += rows_for(f"v6 momentum {n}{' + 5% XOM cap' if cap else ''}", r, to, ex, lab6.rf, xom_share(r.index, W))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(v3.OUT_DIR, "stock_cap_check.csv"), index=False)
    for pname, _ in PERIODS:
        print(f"\n--- {pname}{' (already seen)' if pname != '2008-2020' else ''} ---")
        t = df[df.period == pname].drop(columns="period").set_index("strategy")
        print(t.to_string(float_format=lambda x: f"{x:,.3f}"))


if __name__ == "__main__":
    main()
