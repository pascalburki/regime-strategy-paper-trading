import argparse
import csv
import datetime as dt
import os
import sys
import warnings

import numpy as np
import pandas as pd

from qlab.live import client as alpaca_client
from qlab.strategies import catalog
from qlab.strategies import vol_target as vt

warnings.filterwarnings("ignore")

STRATEGY = "V7"
CASH_ETF = "BIL"
CASH_BUFFER = 0.01
MAX_DATA_AGE_DAYS = 4
MAX_TURNOVER = 1.0
BP_HEADROOM = 0.95
HALT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "HALT")
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
DAILY_LOG = os.path.join(LOG_DIR, "v7_daily.csv")
TRADES_LOG = os.path.join(LOG_DIR, "v7_trades.csv")
TRADE_FIELDS = ["order_id", "submitted_at", "filled_at", "symbol", "side", "status", "qty", "notional", "filled_qty", "filled_avg_price", "filled_value"]


def parse_args():
    p = argparse.ArgumentParser(description="V7: compute the next-open target portfolio and the orders to get there (dry run by default).")
    p.add_argument("--live", action="store_true", help="send orders to the Alpaca paper account (also needs V7_ALLOW_LIVE=yes)")
    p.add_argument("--equity", type=float, default=None, help="simulate an account of this size with no positions (no Alpaca needed)")
    return p.parse_args()


def trading_calendar(client, day):
    if client is not None:
        from alpaca.trading.requests import GetCalendarRequest
        cal = client.get_calendar(GetCalendarRequest(start=day - dt.timedelta(days=10), end=day + dt.timedelta(days=40)))
        now = pd.Timestamp(client.get_clock().timestamp).tz_convert("America/New_York").tz_localize(None)
        days = sorted(pd.Timestamp(c.date) for c in cal)
        closed = [pd.Timestamp(c.date) for c in cal if pd.Timestamp(c.close).tz_localize(None) <= now]
        return days, (max(closed) if closed else None)
    days = list(pd.bdate_range(day - dt.timedelta(days=10), day + dt.timedelta(days=40)))
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    closed = [d for d in days if d + pd.Timedelta(hours=16, minutes=15) <= now]
    return days, (max(closed) if closed else None)


def account_state(client, equity_override, symbols):
    if equity_override is not None:
        return equity_override, {s: 0.0 for s in symbols}, equity_override * 2, equity_override, "simulated"
    acct = client.get_account()
    values = {s: 0.0 for s in symbols}
    for pos in client.get_all_positions():
        values[pos.symbol] = float(pos.market_value)
    return float(acct.equity), values, float(acct.buying_power), float(acct.cash), f"Alpaca paper {acct.account_number}"


def sync_trades(client):
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest
    seen = set(pd.read_csv(TRADES_LOG)["order_id"]) if os.path.exists(TRADES_LOG) else set()
    orders = client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=500, nested=False))
    new = []
    for o in sorted(orders, key=lambda o: o.submitted_at):
        if str(o.id) in seen or o.filled_at is None:
            continue
        fq = float(o.filled_qty or 0)
        px = float(o.filled_avg_price or 0)
        new.append({"order_id": str(o.id), "submitted_at": o.submitted_at.isoformat(), "filled_at": o.filled_at.isoformat(), "symbol": o.symbol,
                    "side": o.side.value, "status": o.status.value, "qty": o.qty, "notional": o.notional, "filled_qty": fq,
                    "filled_avg_price": px, "filled_value": round(fq * px, 2)})
    if new:
        os.makedirs(LOG_DIR, exist_ok=True)
        exists = os.path.exists(TRADES_LOG)
        with open(TRADES_LOG, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=TRADE_FIELDS)
            if not exists:
                w.writeheader()
            w.writerows(new)
    return new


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
            rows.append({"symbol": s, "side": "sell", "notional": cur, "close_all": True})
        elif abs(diff) >= band * equity:
            rows.append({"symbol": s, "side": "buy" if diff > 0 else "sell", "notional": abs(diff), "close_all": False})
    return sorted(rows, key=lambda r: r["side"] != "sell")


def fit_buys(orders, buying_power):
    gross = sum(o["notional"] for o in orders if o["side"] == "buy")
    room = buying_power * BP_HEADROOM
    if gross <= room or gross == 0:
        return orders, 1.0
    k = room / gross
    out = []
    for o in orders:
        if o["side"] == "buy":
            o = dict(o, notional=o["notional"] * k)
            if o["notional"] < 1.0:
                continue
        out.append(o)
    return out, k


def open_orders(client):
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest
    return client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=100))


def already_traded(session_date):
    if not os.path.exists(DAILY_LOG):
        return False
    return str(session_date) in set(pd.read_csv(DAILY_LOG)["date"].astype(str))


def send(client, orders):
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest
    failed = []
    for o in orders:
        try:
            if o["close_all"]:
                client.close_position(o["symbol"])
            else:
                client.submit_order(MarketOrderRequest(symbol=o["symbol"], notional=round(o["notional"], 2),
                                                       side=OrderSide.BUY if o["side"] == "buy" else OrderSide.SELL, time_in_force=TimeInForce.DAY))
        except Exception as e:
            failed.append(f"{o['side']} {o['symbol']}: {e}")
    return failed


def log_daily(row):
    os.makedirs(LOG_DIR, exist_ok=True)
    df = pd.read_csv(DAILY_LOG) if os.path.exists(DAILY_LOG) else pd.DataFrame()
    if len(df) and str(row["date"]) in set(df["date"].astype(str)):
        df = df[df["date"].astype(str) != str(row["date"])]
    pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(DAILY_LOG, index=False)


def main():
    args = parse_args()
    live = args.live and os.environ.get("V7_ALLOW_LIVE") == "yes"
    if args.live and not live:
        sys.exit("Refusing to trade: --live also needs the environment variable V7_ALLOW_LIVE=yes")
    if live and os.path.exists(HALT_FILE):
        sys.exit(f"HALT file present ({HALT_FILE}): trading is paused. Delete the file to resume.")
    _, cfg, desc = catalog.STRATEGIES[STRATEGY]
    client = None if args.equity is not None else alpaca_client(required=False)
    if live and client is None:
        sys.exit("Refusing to trade: no Alpaca keys (ALPACA_V7_KEY / ALPACA_V7_SECRET) found.")
    if client is None and args.equity is None:
        args.equity = 100000.0
        print("No Alpaca keys found: simulating a $100,000 account with no positions.\n")

    market, hmm = vt.load(cfg, refresh=os.environ.get("DATA_OFFLINE") != "1")
    last = market.index[-1]
    cal, closed = trading_calendar(client, last.date())
    session = closed if closed is not None else last
    nxt = [d for d in cal if d > last.normalize()]
    next_session = nxt[0] if nxt else last + pd.offsets.BDay(1)
    month_end = next_session.month != last.month
    cfg = cfg.but(month_end_today=month_end)

    members = vt.ensemble_members(cfg)
    hmms = vt.load_ensemble_hmms(members, refresh=False)
    W, brake_share, bond_share = vt.build_targets_ensemble(members, market, hmms, return_parts=True)
    w = W.iloc[-1]
    brake = float(brake_share.iloc[-1])
    bond_on = float(bond_share.iloc[-1])
    h = hmm.iloc[-1]

    print(f"=== {STRATEGY}: {desc} ===")
    print(f"Signals from the close of {last.date()} -> orders for the open of {next_session.date()} "
          f"({'month-end: monthly weights refreshed' if month_end else 'mid-month: monthly weights kept'})")
    print(f"Ensemble of {len(members)} settings, averaged (nothing chosen from data)")
    print("HMM P(stress) by volatility window: " + ", ".join(f"{dict(k).get('vol_window', 20)}d {hh['p_stress'].iloc[-1]:.2f}" for k, hh in sorted(hmms.items(), key=lambda kv: dict(kv[0]).get('vol_window', 20))))
    print(f"Brake on in {brake:.0%} of the settings | TLT allowed in {bond_on:.0%} of the settings")
    print(f"Average target exposure {w.sum():.2f}x (hard cap {cfg.max_exposure}x)")

    problems = checks(cfg.but(caps={"XOM": max(vt.ENSEMBLE["xom_cap"])}), market, hmm, w, session)
    for k, hh in hmms.items():
        if hh.index[-1].normalize() != market.index[-1].normalize():
            problems.append(f"HMM {dict(k) or 'default'} ends {hh.index[-1].date()}, prices end {market.index[-1].date()}")
    symbols = list(cfg.assets) + [CASH_ETF]
    equity, current, buying_power, cash, source = account_state(client, args.equity, symbols)
    targets = {a: float(w[a]) for a in cfg.assets}
    targets[CASH_ETF] = max(0.0, 1.0 - sum(targets.values()) - CASH_BUFFER)
    band = cfg.band_pct / len(cfg.assets)
    orders = plan_orders(targets, current, equity, band)
    if equity <= 0:
        problems.append(f"account equity is {equity:,.2f}")
    invested = sum(v for s, v in current.items() if s != CASH_ETF)
    turnover = sum(o["notional"] for o in orders if o["symbol"] != CASH_ETF) / equity if equity else 0.0
    if invested > 0.05 * equity and turnover > MAX_TURNOVER:
        problems.append(f"planned trades are {turnover:.0%} of the account in one day (limit {MAX_TURNOVER:.0%}): looks like a data or position error")
    orders, k = fit_buys(orders, buying_power)
    if k < 1.0:
        print(f"NOTE: buys need more buying power than the account has before sells fill; buys scaled to {k:.0%}, the rest follows next session.")
    if client is not None and live:
        if already_traded(last.date()):
            print(f"\nAlready traded on the signals of {last.date()} (market holiday or repeated run): nothing to do.")
            return
        pending = open_orders(client)
        if pending:
            problems.append(f"{len(pending)} order(s) still open from before ({', '.join(o.symbol for o in pending)}); check tools/check_open_orders.py")
    for p in problems:
        print(f"CHECK FAILED: {p}")

    print(f"\nAccount: {source}, equity ${equity:,.2f}, cash ${cash:,.2f}, buying power ${buying_power:,.2f}")
    table = pd.DataFrame({"target weight": pd.Series(targets), "target $": pd.Series(targets) * equity, "current $": pd.Series(current)}).fillna(0.0)
    print(table.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 2 else f"{v:,.0f}"))
    print(f"\nOrders ({len(orders)}), band {band:.1%} of equity:")
    for o in orders:
        print(f"  {o['side'].upper():4s} {o['symbol']:4s} ${o['notional']:,.2f}" + ("  (close whole position)" if o["close_all"] else ""))
    if not orders:
        print("  none: every position is within the band")

    if client is not None and live:
        new = sync_trades(client)
        print(f"\nTrade log: {len(new)} new fill(s) recorded in {os.path.relpath(TRADES_LOG)}")
    if problems:
        sys.exit("\nNot trading: fix the failed checks above.")
    if not live:
        print("\nDRY RUN: no orders sent, nothing logged.")
        return
    failed = send(client, orders)
    actual = sum(v for s, v in current.items() if s != CASH_ETF) / equity if equity else 0.0
    log_daily({"date": str(last.date()), "next_session": str(next_session.date()), "equity": round(equity, 2), "cash": round(cash, 2),
               "target_exposure": round(float(w.sum()), 4), "exposure_before_orders": round(actual, 4), "p_stress": round(float(h["p_stress"]), 4),
               "hmm_vol_forecast": round(float(h["fvol"]), 4), "brake": round(brake, 3), "reentry": None, "tlt_held": round(bond_on, 3),
               "orders": len(orders), "orders_failed": len(failed), "buy_scale": round(k, 3), **{f"{s}_value": round(current.get(s, 0.0), 2) for s in symbols},
               **{f"{s}_target": round(targets.get(s, 0.0), 4) for s in symbols}})
    print(f"\nSent {len(orders) - len(failed)} of {len(orders)} orders; logged the day in {os.path.relpath(DAILY_LOG)}.")
    if failed:
        sys.exit("Some orders failed:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
