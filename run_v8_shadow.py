"""V8 shadow log: no orders, no broker needed. Run once a day after the US close, after run_v7.py.

1. Computes each V8 variant's target portfolio from the latest close and appends it to logs/v8_shadow_targets.csv.
   Logged targets are never changed afterwards, so the record is a true out-of-sample paper record.
2. Rebuilds each variant's paper NAV from the frozen targets (traded at the next open, 5 bps costs, same engine as the
   backtest) and writes logs/v8_shadow_nav.csv, next to V7's own backtest over the same days and SPY.
"""
import os
import sys
import warnings

import pandas as pd

from qlab import engine
from qlab.live import client as alpaca_client
from qlab.strategies import shadow
from qlab.strategies import vol_target as vt
from run_v7 import trading_calendar

warnings.filterwarnings("ignore")
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
TARGETS_LOG = os.path.join(LOG_DIR, "v8_shadow_targets.csv")
NAV_LOG = os.path.join(LOG_DIR, "v8_shadow_nav.csv")
WITH_UUP = ("SPY", "QQQ", "GLD", "TLT", "XOM", "UUP")
VARIANTS = {
    "V8 UUP 1x": shadow.Config(assets=WITH_UUP, max_exposure=1.0),
    "V8 UUP 2x": shadow.Config(assets=WITH_UUP),
    "V8 UUP 2x, dollar 6m trend": shadow.Config(assets=WITH_UUP, trend_flat=("UUP",), trend_lookback=126),
    "V8 UUP switch-in for TLT": shadow.Config(assets=WITH_UUP, bond_alt="UUP"),
    "V7-F (fixed settings, 2x)": shadow.Config(),
    "V7-F 1x": shadow.Config(max_exposure=1.0),
    "V7 ensemble 1x": vt.Config(max_exposure=1.0),
}
ENSEMBLE = {"V7 ensemble 1x"}  # these variants trade the average of V7's 216 ensemble settings
ALL = ["SPY", "QQQ", "GLD", "TLT", "XOM", "UUP"]


def session_info(market):
    last = market.index[-1]
    try:
        client = alpaca_client(required=False)
    except Exception:
        client = None
    cal, _ = trading_calendar(client, last.date())
    nxt = [d for d in cal if d > last.normalize()]
    next_session = nxt[0] if nxt else last + pd.offsets.BDay(1)
    return last, next_session, next_session.month != last.month


def log_targets(market, hmm):
    last, next_session, month_end = session_info(market)
    old = pd.read_csv(TARGETS_LOG) if os.path.exists(TARGETS_LOG) else pd.DataFrame(columns=["date", "variant"])
    done = set(zip(old["date"].astype(str), old["variant"]))
    rows = []
    for name, cfg in VARIANTS.items():
        if (str(last.date()), name) in done:
            continue
        c = cfg.but(month_end_today=month_end)
        if name in ENSEMBLE:
            members = vt.ensemble_members(c)
            W, share, _ = vt.build_targets_ensemble(members, market, vt.load_ensemble_hmms(members, refresh=False), return_parts=True)
            brake = round(float(share.iloc[-1]), 3)
        else:
            W = shadow.build_targets(c, market, hmm)
            brake = bool(vt.brake_state(c, hmm, W.index).iloc[-1])
        w = W.iloc[-1]
        rows.append({"date": str(last.date()), "next_session": str(next_session.date()), "variant": name, "exposure": round(float(w.sum()), 4),
                     "brake": brake, **{a: round(float(w.get(a, 0.0)), 4) for a in ALL}})
    if rows:
        os.makedirs(LOG_DIR, exist_ok=True)
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(TARGETS_LOG, index=False)
    print(f"Signals from the close of {last.date()} -> next open {next_session.date()} ({'month-end' if month_end else 'mid-month'}); "
          f"{len(rows)} new target row(s) logged")
    for r in rows:
        print(f"  {r['variant']:28s} exposure {r['exposure']:.2f}x  " + "  ".join(f"{a} {r[a]:.2f}" for a in ALL) + (f"  [brake on in {r['brake']:.0%} of settings]" if not isinstance(r["brake"], bool) else ("  [brake on]" if r["brake"] else "")))


def rebuild_nav(market, hmm):
    log = pd.read_csv(TARGETS_LOG, parse_dates=["date"])
    start = log["date"].min()
    idx = market.index[market.index >= start]
    if len(idx) < 2:
        print("Shadow NAV starts once there are two sessions of targets.")
        return
    out = {}
    for name in VARIANTS:
        t = log[log["variant"] == name].set_index("date")[ALL].astype(float)
        t = t[~t.index.duplicated(keep="first")].reindex(idx).ffill()
        res = engine.run(t, market, "next_open", VARIANTS[name].band_pct / len(VARIANTS[name].assets), VARIANTS[name].cost_bps)
        out[name] = 100000 * (1 + res.returns).cumprod()
    v7cfg = vt.Config()
    members = vt.ensemble_members(v7cfg)
    W7 = vt.build_targets_ensemble(members, market, vt.load_ensemble_hmms(members, refresh=False)).reindex(idx)
    r7 = engine.run(W7, market, "next_open", v7cfg.band_pct / len(v7cfg.assets), v7cfg.cost_bps).returns
    out["V7 live version (ensemble backtest, same days)"] = 100000 * (1 + r7).cumprod()
    out["SPY"] = 100000 * (1 + market.ret["SPY"].reindex(r7.index)).cumprod()
    nav = pd.DataFrame(out).round(2)
    nav.index.name = "date"
    nav.to_csv(NAV_LOG)
    print(f"\nShadow NAV since {idx[0].date()} ($100k each):")
    print(nav.iloc[-1].map(lambda v: f"${v:,.0f}").to_string())


def main():
    cfg = shadow.Config(assets=WITH_UUP)
    market, hmm = vt.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    log_targets(market, hmm)
    rebuild_nav(market, hmm)


if __name__ == "__main__":
    sys.exit(main())
