import argparse
import csv
import datetime as dt
import os
import sys
import warnings

import numpy as np
import pandas as pd

from qlab.strategies import catalog
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")

STRATEGY = "V7"
CASH_ETF = "BIL"
CASH_BUFFER = 0.01
MAX_DATA_AGE_DAYS = 4
LOG_FILE = "v7_log.csv"
POSITIONS_FILE = "v7_positions_log.csv"


def parse_args():
    p = argparse.ArgumentParser(description="V7: compute tomorrow's target portfolio and the orders to get there (dry run by default).")
    p.add_argument("--live", action="store_true", help="send orders to Alpaca paper (also needs V7_ALLOW_LIVE=yes)")
    p.add_argument("--equity", type=float, default=None, help="simulate an account of this size with no positions (no Alpaca needed)")
    return p.parse_args()


def alpaca_client():
    key, secret = os.environ.get("ALPACA_KEY"), os.environ.get("ALPACA_SECRET")
    if not key or not secret:
        return None
    from alpaca.trading.client import TradingClient
    return TradingClient(key, secret, paper=True)


def trading_calendar(client, day):
    if client is not None:
        from alpaca.trading.requests import GetCalendarRequest
        cal = client.get_calendar(GetCalendarRequest(start=day - dt.timedelta(days=10), end=day + dt.timedelta(days=40)))
        return sorted(pd.Timestamp(c.date) for c in cal)
    days = pd.bdate_range(day - dt.timedelta(days=10), day + dt.timedelta(days=40))
    return list(days)


def account_state(client, equity_override, symbols):
    if equity_override is not None:
        return equity_override, {s: 0.0 for s in symbols}, equity_override * 2, "simulated"
    acct = client.get_account()
    values = {s: 0.0 for s in symbols}
    for pos in client.get_all_positions():
        values[pos.symbol] = float(pos.market_value)
    return float(acct.equity), values, float(acct.buying_power), f"Alpaca paper {acct.account_number}"


def checks(cfg, market, hmm, w, session):
    problems = []
    last = market.index[-1]
    if last.normalize() != session.normalize():
        problems.append(f"price data ends {last.date()}, but the latest closed session is {session.date()}")
    if (pd.Timestamp.today().normalize() - last.normalize()).days > MAX_DATA_AGE_DAYS:
        problems.append(f"price data is stale (last {last.date()})")
    if hmm.index[-1].normalize() != last.normalize():
        problems.append(f"HMM ends {hmm.index[-1].date()}, prices end {last.date()}")
    if not np.all(np.isfinite(w.to_numpy())):
        problems.append("target weights contain NaN or inf")
    if (w < -1e-9).any():
        problems.append("negative target weight")
    if w.sum() > cfg.max_exposure + 1e-6:
        problems.append(f"total exposure {w.sum():.3f} above the hard cap {cfg.max_exposure}")
    for a, cap in cfg.caps.items():
        if w.get(a, 0.0) > cap + 1e-6:
            problems.append(f"{a} weight {w[a]:.3f} above its cap {cap}")
    return problems


def plan_orders(targets, current, equity, band):
    rows = []
    for s in sorted(set(targets) | set(current)):
        tgt, cur = targets.get(s, 0.0) * equity, current.get(s, 0.0)
        diff = tgt - cur
        if tgt == 0.0 and cur > 0.0:
            rows.append({"symbol": s, "side": "sell", "notional": cur, "close_all": True, "current": cur, "target": 0.0})
        elif abs(diff) >= band * equity:
            rows.append({"symbol": s, "side": "buy" if diff > 0 else "sell", "notional": abs(diff), "close_all": False, "current": cur, "target": tgt})
    return sorted(rows, key=lambda r: r["side"] != "sell")


def send(client, orders):
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest
    for o in orders:
        if o["close_all"]:
            client.close_position(o["symbol"])
        else:
            client.submit_order(MarketOrderRequest(symbol=o["symbol"], notional=round(o["notional"], 2),
                                                   side=OrderSide.BUY if o["side"] == "buy" else OrderSide.SELL,
                                                   time_in_force=TimeInForce.DAY))


def main():
    args = parse_args()
    live = args.live and os.environ.get("V7_ALLOW_LIVE") == "yes"
    if args.live and not live:
        sys.exit("Refusing to trade: --live also needs the environment variable V7_ALLOW_LIVE=yes")
    _, cfg, desc = catalog.STRATEGIES[STRATEGY]
    client = None if args.equity is not None else alpaca_client()
    if client is None and args.equity is None:
        args.equity = 100000.0
        print("No Alpaca keys found: simulating a $100,000 account with no positions.\n")

    market, hmm = vt.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    last = market.index[-1]
    cal = trading_calendar(client, last.date())
    past = [d for d in cal if d <= pd.Timestamp.today().normalize()]
    session = past[-1] if past else last
    nxt = [d for d in cal if d > last.normalize()]
    next_session = nxt[0] if nxt else last + pd.offsets.BDay(1)
    month_end = next_session.month != last.month
    cfg = cfg.but(month_end_today=month_end)

    W, scale, vol = vt.build_targets(cfg, market, hmm, return_parts=True)
    w = W.iloc[-1]
    idx = W.index
    brake = bool(vt.brake_state(cfg, hmm, idx).iloc[-1])
    reentry = float(vt.reentry_ratio(cfg, market, hmm, idx).iloc[-1])
    bond_on = bool(vt.bond_ok(cfg, market, idx).iloc[-1])
    h = hmm.iloc[-1]

    print(f"=== {STRATEGY}: {desc} ===")
    print(f"Signals from the close of {last.date()} -> orders for the open of {next_session.date()} "
          f"({'month-end: monthly weights refreshed' if month_end else 'mid-month: monthly weights kept'})")
    print(f"HMM: P(stress) {h['p_stress']:.2f}, P(calm) {h['p_calm']:.2f}, vol forecast {h['fvol']:.1%} -> brake {'ON (target halved)' if brake else 'off'}")
    print(f"Re-entry multiplier {reentry:.2f} | TLT {'held' if bond_on else 'excluded'} (63d corr with SPY must be below {cfg.bond_enter})")
    print(f"Mix vol estimate {vol.iloc[-1]:.1%}, target {cfg.target_vol * (cfg.brake_factor if brake else 1):.1%} -> exposure {w.sum():.2f}x (hard cap {cfg.max_exposure}x)")

    problems = checks(cfg, market, hmm, w, session)
    for p in problems:
        print(f"CHECK FAILED: {p}")

    symbols = list(cfg.assets) + [CASH_ETF]
    equity, current, buying_power, source = account_state(client, args.equity, symbols)
    targets = {a: float(w[a]) for a in cfg.assets}
    targets[CASH_ETF] = max(0.0, 1.0 - sum(targets.values()) - CASH_BUFFER)
    band = cfg.band_pct / len(cfg.assets)
    orders = plan_orders(targets, current, equity, band)
    need = sum(o["notional"] for o in orders if o["side"] == "buy") - sum(o["notional"] for o in orders if o["side"] == "sell")
    if need > buying_power:
        problems.append(f"orders need ${need:,.0f} of buying power, account has ${buying_power:,.0f}")

    print(f"\nAccount: {source}, equity ${equity:,.2f}, buying power ${buying_power:,.2f}")
    table = pd.DataFrame({"target weight": pd.Series(targets), "target $": pd.Series(targets) * equity, "current $": pd.Series(current)}).fillna(0.0)
    print(table.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 2 else f"{v:,.0f}"))
    print(f"\nOrders ({len(orders)}), band {band:.1%} of equity:")
    for o in orders:
        print(f"  {o['side'].upper():4s} {o['symbol']:4s} ${o['notional']:,.2f}" + ("  (close whole position)" if o["close_all"] else ""))
    if not orders:
        print("  none: every position is within the band")

    if problems:
        sys.exit("\nNot trading: fix the failed checks above.")
    if not live:
        print("\nDRY RUN: no orders sent, nothing logged.")
        return
    send(client, orders)
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["date", "next_session", "p_stress", "fvol", "brake", "reentry", "tlt_held", "exposure", "equity", "orders"])
        wr.writerow([last.date(), next_session.date(), round(h["p_stress"], 4), round(h["fvol"], 4), brake, round(reentry, 4), bond_on,
                     round(w.sum(), 4), round(equity, 2), "; ".join(f"{o['side']} {o['symbol']} {o['notional']:.2f}" for o in orders)])
    new = not os.path.exists(POSITIONS_FILE)
    with open(POSITIONS_FILE, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["date", "equity"] + symbols)
        wr.writerow([last.date(), round(equity, 2)] + [round(current.get(s, 0.0), 2) for s in symbols])
    print(f"\nSent {len(orders)} orders, logged to {LOG_FILE} and {POSITIONS_FILE}.")


if __name__ == "__main__":
    main()
