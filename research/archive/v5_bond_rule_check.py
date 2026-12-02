import os
import sys
import warnings

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_v3 as v3
import backtest_v5 as v5

warnings.filterwarnings("ignore")

V5 = dict(universe="5 assets", sizing="inverse_vol", trend=0, target=None, alarm=0.5, features="vol+ret+corr")


def main():
    px, rets, tbill = v5.load_data()
    lab = v5.Lab(px, rets, tbill, reuse=True)
    runs = {"v5 as chosen": V5, "v5 + TLT bond rule": {**V5, "bond_rule": True}}
    for pname, period in [("2008-2020", v5.SELECT), ("2022", v5.YEAR_2022), ("2021-now", v5.CHECK)]:
        table = {}
        for name, cfg in runs.items():
            r, to, ex = lab.run(cfg)
            table[name] = v5.stats_row(r, to, ex, lab.rf, period)
        print(f"\n--- {pname} ---")
        print(pd.DataFrame(table).T.to_string(float_format=lambda x: f"{x:,.3f}"))
    sig = lab.get_sig("5 assets", True)
    tlt_stress = sig["hmm"]["vol+ret+corr"][v3.BOND].reindex(lab.idx).fillna(False)
    held = sig["bonds_neg"] & ~tlt_stress
    for pname, period in [("2008-2020", v5.SELECT), ("2022", v5.YEAR_2022), ("2021-now", v5.CHECK)]:
        print(f"TLT allowed by the bond rule {pname}: {v3.window(held, period).mean():.0%} of days")


if __name__ == "__main__":
    main()
