import os
import re

import numpy as np
import pandas as pd
import streamlit as st

import dashboard_chart as dc

ROOT = os.path.dirname(os.path.abspath(__file__))
LIVE_DAILY = os.path.join(ROOT, "logs", "v7_daily.csv")
LIVE_TRADES = os.path.join(ROOT, "logs", "v7_trades.csv")
BT_DAILY = os.path.join(ROOT, "dashboard_data", "v7_backtest_daily.csv")
BT_TRADES = os.path.join(ROOT, "dashboard_data", "v7_backtest_trades.csv")
V2_LOG = os.path.join(ROOT, "archive", "v2", "strategy_log.csv")
SHADOW_TARGETS = os.path.join(ROOT, "logs", "v8_shadow_targets.csv")
SHADOW_NAV = os.path.join(ROOT, "logs", "v8_shadow_nav.csv")
SHADOW_INFO = {
    "V7.1 (fixed settings, 2x)": "V7 before the ensemble (V7.1): one setting (brake 50%/4%, bond rule -0.25, XOM 5%, 20-day HMM), chosen with hindsight",
    "V7.1 1x": "the same V7.1 with exposure capped at 1x (no borrowing)",
    "V7.2 1x": "V7.2 (average of 216 settings) capped at 1x: the planned real-money setting",
    "V8 UUP switch-in for TLT": "V7 + the dollar (UUP) in TLT's slot, only while the bond rule has TLT out (research; the dollar part is hindsight)",
    "V8 UUP 1x": "V7 + UUP as a 6th asset, exposure capped at 1x (research)",
    "V8 UUP 2x": "V7 + UUP as a 6th asset, cap 2x (research)",
    "V8 UUP 2x, dollar 6m trend": "V7 + UUP, held only while the dollar's 6-month trend is up, cap 2x (research)",
}

st.set_page_config(page_title="V7.2 dashboard", layout="wide")
st.markdown("<style>div[data-testid='stMetricValue']{font-size:1.6rem} .block-container{padding-top:1.4rem}</style>", unsafe_allow_html=True)


@st.cache_data(ttl=600)
def load_csv(path, **kw):
    return pd.read_csv(path, **kw) if os.path.exists(path) else None


ASSETS = [("SPY", "SPX · SPY"), ("QQQ", "QQQ · Nasdaq 100"), ("GLD", "GLD · gold"), ("TLT", "TLT · long Treasuries"), ("XOM", "XOM · Exxon")]


@st.cache_data(ttl=3 * 3600)
def asset_daily(ticker, start):
    try:
        import yfinance as yf
        d = yf.download(ticker, start=pd.Timestamp(start).strftime("%Y-%m-%d"), auto_adjust=True, progress=False)
        d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
        d = d.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
        d.index = pd.to_datetime(d.index).tz_localize(None)
        return d if len(d) else None
    except Exception:
        return None


@st.cache_data(ttl=1800)
def asset_intraday(ticker):
    try:
        import yfinance as yf
        d = yf.download(ticker, period="60d", interval="15m", progress=False)
        d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
        d = d.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
        d.index = pd.to_datetime(d.index).tz_convert("America/New_York").tz_localize(None)
        return d if len(d) else None
    except Exception:
        return None


@st.cache_data(ttl=900)
def alpaca_history():
    try:
        for k in ("ALPACA_V7_KEY", "ALPACA_V7_SECRET"):
            if k in st.secrets and not os.environ.get(k):
                os.environ[k] = st.secrets[k]
    except Exception:
        pass
    try:
        from alpaca.trading.requests import GetPortfolioHistoryRequest
        from qlab.live import client
        c = client(required=False)
        if c is None:
            return None, None
        out = []
        for period, tf in (("1A", "1D"), ("1M", "15Min")):
            h = c.get_portfolio_history(GetPortfolioHistoryRequest(period=period, timeframe=tf, extended_hours=False))
            s = pd.Series(h.equity, index=pd.to_datetime(h.timestamp, unit="s", utc=True).tz_convert("America/New_York").tz_localize(None), dtype=float)
            out.append(s[s > 0].dropna())
        daily = out[0]
        daily.index = daily.index.normalize()
        return daily, out[1]
    except Exception:
        return None, None


def spy_daily(start):
    return asset_daily("SPY", start)


def asset_panes(daily_source, intraday=True):
    out = []
    for tk, name in ASSETS:
        daily = daily_source(tk)
        out.append({"name": name, "short": tk if tk != "SPY" else "SPX", "payload": dc.series_payload(daily, asset_intraday(tk) if intraday else None)})
    return out


def embed_html(html, height):
    """Interactive chart HTML. st.iframe replaces the retired st.components.v1.html; the fallback keeps older Streamlit versions working."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(html, height=height, scrolling=False)


def show_chart(strategy_pane, others, theme, default_range="1Y"):
    panes = [strategy_pane] + others
    embed_html(dc.build_html(panes, theme=theme, default_range=default_range), dc.total_height(len(panes)))


def equity_candles(s):
    s = s.dropna()
    o = s.shift(1).fillna(s.iloc[0])
    return pd.DataFrame({"open": o, "high": np.maximum(o, s), "low": np.minimum(o, s), "close": s})


def intraday_candles(points):
    if points is None or len(points) < 2:
        return None
    df = pd.DataFrame({"open": points, "high": points, "low": points, "close": points})
    return df.resample("15min", origin="start_day", offset="30min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def compare_all(closes):
    """closes: dict name -> daily close / account value series. Shows stats per period and a year-by-year grid."""
    st.markdown("**Every strategy and asset side by side.** \$100k became = what \$100k put in at the start of each period is worth now. "
                "Sharpe at rf = 0. CAGR only for periods of a year or more.")
    df = pd.DataFrame(closes).sort_index().ffill()
    end = df.index[-1]
    periods = [("YTD", pd.Timestamp(end.year, 1, 1)), ("1 year", end - pd.DateOffset(years=1)), ("3 years", end - pd.DateOffset(years=3)),
               ("5 years", end - pd.DateOffset(years=5)), ("10 years", end - pd.DateOffset(years=10)), ("All", df.index[0])]
    rows = []
    for label, start in periods:
        if start < df.index[0] and label != "All":
            continue
        for name in df.columns:
            s = df[name].loc[start:].dropna()
            if len(s) < 5:
                continue
            r = s.pct_change(fill_method=None).dropna()
            yrs = (s.index[-1] - s.index[0]).days / 365.25
            tot = s.iloc[-1] / s.iloc[0] - 1
            dd = (s / s.cummax() - 1).min()
            cagr = (1 + tot) ** (1 / yrs) - 1 if yrs >= 1 else np.nan
            rows.append({"period": label, "name": name, "$100k became": 100000 * (1 + tot), "return": tot, "CAGR": cagr,
                         "max drawdown": dd, "Calmar": cagr / abs(dd) if dd < 0 and not np.isnan(cagr) else np.nan,
                         "volatility": r.std() * np.sqrt(252), "Sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan})
    t = pd.DataFrame(rows)
    if t.empty:
        st.info("Not enough history yet.")
        return
    pick = st.radio("Period", list(dict.fromkeys(t["period"])), horizontal=True, index=len(dict.fromkeys(t["period"])) - 1, key=f"cmp_{'_'.join(df.columns)}")
    view = t[t["period"] == pick].drop(columns="period").sort_values("return", ascending=False).set_index("name")
    view.index.name = None
    st.dataframe(view.style.format({"$100k became": "${:,.0f}", "return": "{:+.1%}", "CAGR": "{:+.1%}", "max drawdown": "{:.1%}", "Calmar": "{:.2f}",
                                    "volatility": "{:.1%}", "Sharpe": "{:.2f}"}, na_rep="–"), width="stretch")
    st.markdown("**Year by year** (calendar-year returns; the best in each year is the green one)")
    yearly = df.groupby(df.index.year).apply(lambda g: g.iloc[-1] / g.iloc[0] - 1)
    prev = df.groupby(df.index.year).last().shift(1)
    first_year = df.index[0].year
    yearly = (df.groupby(df.index.year).last() / prev - 1).where(prev.notna(), yearly)
    yearly.index.name = "year"
    sty = yearly.sort_index(ascending=False).style.format("{:+.1%}", na_rep="–")
    sty = sty.highlight_max(axis=1, color="rgba(38,166,154,0.25)").highlight_min(axis=1, color="rgba(239,83,80,0.18)")
    st.dataframe(sty, width="stretch", height=min(40 + 35 * len(yearly), 720))
    st.caption(f"{first_year} is a partial year.")


def share_label(v, on, off, fmt):
    """Old log rows hold True/False; ensemble rows hold the share of the 216 settings."""
    if str(v) in ("True", "False"):
        return on if str(v) == "True" else off
    try:
        return fmt.format(float(v))
    except (TypeError, ValueError):
        return "–"


def kpi(r):
    r = r.dropna()
    if len(r) < 2:
        return None
    c = (1 + r).cumprod()
    yrs = len(r) / 252
    dd = (c / c.cummax() - 1).min()
    cagr = c.iloc[-1] ** (1 / yrs) - 1 if yrs >= 1 else np.nan
    return {"Return": c.iloc[-1] - 1, "CAGR": cagr, "Sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan, "Max drawdown": dd,
            "Calmar": cagr / abs(dd) if dd < 0 and not np.isnan(cagr) else np.nan}


def fmt_kpi(k, x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if k in ("Sharpe", "Calmar"):
        return f"{x:.2f}"
    return f"{x:+.1%}" if k == "Return" else f"{x:.1%}"


def kpi_row(label, r, spx):
    a, b = kpi(r), (kpi(spx) if spx is not None else None)
    if not a:
        return
    for col, k in zip(st.columns(5), a):
        col.metric(f"{label} · {k}", fmt_kpi(k, a[k]))
        if b:
            col.caption(f"SPX {fmt_kpi(k, b[k])}")


def returns_table(r, spx, gran):
    df = pd.DataFrame({"Strategy": r, "SPX": spx}).dropna(how="all").fillna(0.0)
    out = (1 + df).groupby(df.index.to_period("M" if gran == "Monthly" else "Y")).prod() - 1
    out["Strategy − SPX"] = out["Strategy"] - out["SPX"]
    out.index = out.index.astype(str)
    out.index.name = "month" if gran == "Monthly" else "year"
    sty = out.sort_index(ascending=False).style.format("{:+.2%}")
    color = lambda v: f"color: {'#26a69a' if v > 0 else '#ef5350' if v < 0 else 'inherit'}"
    return sty.map(color) if hasattr(sty, "map") else sty.applymap(color)


def trades_ui(t, time_col, cols, key):
    t = t.copy()
    col = t[time_col]
    if not pd.api.types.is_datetime64_any_dtype(col):
        col = pd.to_datetime(col, utc=True, errors="coerce")
    if getattr(col.dt, "tz", None) is not None:
        col = col.dt.tz_convert("America/New_York").dt.tz_localize(None)
    t[time_col] = col
    c1, c2, c3 = st.columns([2, 1, 2])
    syms = c1.multiselect("Symbols", sorted(t["symbol"].unique()), default=sorted(t["symbol"].unique()), key=f"sym_{key}")
    sides = c2.multiselect("Side", ["buy", "sell"], default=["buy", "sell"], key=f"side_{key}")
    lo, hi = t[time_col].min().date(), t[time_col].max().date()
    rng = c3.date_input("Dates", (lo, hi), min_value=lo, max_value=hi, key=f"dates_{key}")
    if isinstance(rng, tuple) and len(rng) == 2:
        t = t[(t[time_col] >= pd.Timestamp(rng[0])) & (t[time_col] < pd.Timestamp(rng[1]) + pd.Timedelta(days=1))]
    t = t[t["symbol"].isin(syms) & t["side"].isin(sides)].sort_values(time_col, ascending=False)
    st.caption(f"{len(t):,} trades")
    st.dataframe(t[cols], width="stretch", height=420, hide_index=True)
    st.download_button("Download as CSV", t.to_csv(index=False), "trades.csv", "text/csv", key=f"dl_{key}")


# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("## V7 dashboard")
live_daily = load_csv(LIVE_DAILY, parse_dates=["date"])
has_live = live_daily is not None and len(live_daily) > 0
view = st.sidebar.radio("Show", ["V7.2 live", "V7.2 backtest", "Shadow log (V7.1 + research)", "Old strategy V2"], index=0 if has_live else 1)
theme = st.sidebar.radio("Chart theme", ["Dark", "Light"], horizontal=True).lower()
st.sidebar.markdown("---")
st.sidebar.caption("**Charts**: scroll or pinch to zoom, drag to move; all charts stay in sync. Top = the strategy, then SPX, QQQ, GLD, TLT, XOM. "
                   "**% change** (default) puts them all on the same percentage scale; the ranking table at the top compares them for whatever period is on screen. "
                   "**Show** hides or shows each chart. ▲ buy, ▼ sell. Bars under the strategy = exposure (orange above 1x).")
st.sidebar.caption("Sharpe at rf = 0. SPX = SPY total return.")

# ------------------------------------------------------------------ views
if view == "V7.2 backtest":
    bt = load_csv(BT_DAILY, parse_dates=["date"], index_col="date")
    if bt is None:
        st.error("Run `python research/export_dashboard_data.py` first.")
        st.stop()
    st.markdown("### V7.2 backtest · 2007 to now")
    st.caption("Ensemble: the average portfolio of 216 settings (weight window, brake level, bond rule, XOM cap, HMM window), nothing chosen from results · "
               "9% volatility target (max 2x) · HMM stress brake and re-entry · trades at the next open · 5 bps costs · borrowing at T-bill + 2.25% · "
               "daily highs/lows estimated from each holding's high/low")
    st.info("Honest numbers: this backtest has no hindsight in its settings (nothing was picked from results), but the asset list and the "
            "design were chosen while studying 2007-2026. A strict walk-forward that re-chose every setting from past data only earned "
            "Sharpe 1.03 and a -17.4% max drawdown from 2008; the old single-setting V7 (chosen with hindsight) showed 1.14 and -13.0%. "
            "See docs/validation/v7_validation.pdf.")
    last = bt.iloc[-1]
    c = st.columns(5)
    c[0].metric("$100k became", f"${last['v7_close']:,.0f}")
    c[1].metric("Exposure now", f"{last['exposure']:.2f}x")
    c[2].metric("HMM P(stress)", f"{last['p_stress']:.0%}")
    c[3].metric("Brake", share_label(last["brake"], "ON", "off", "on in {:.0%} of settings"))
    c[4].metric("Last day", str(bt.index[-1].date()))
    v7 = bt.rename(columns={"v7_open": "open", "v7_high": "high", "v7_low": "low", "v7_close": "close"})[["open", "high", "low", "close"]]
    spy = bt.rename(columns={"spy_open": "open", "spy_high": "high", "spy_low": "low", "spy_close": "close"})[["open", "high", "low", "close"]]
    d = bt["exposure"].diff()
    events = [{"time": t, "side": "buy" if v > 0 else "sell", "label": f"{v:+.2f}x"} for t, v in d[d.abs() >= 0.10].items()]
    def bt_ohlc(tk):
        k = tk.lower()
        return bt[[f"{k}_open", f"{k}_high", f"{k}_low", f"{k}_close"]].set_axis(["open", "high", "low", "close"], axis=1)
    show_chart({"name": "V7.2 · account value ($100k start)", "short": "V7.2", "payload": dc.series_payload(v7, None, events, bt["exposure"]),
                "note": "Intraday candles exist only for live trading; the backtest is daily."}, asset_panes(bt_ohlc), theme)
    tabs = st.tabs(["Compare all", "Trades", "Monthly / yearly returns", "Performance", "Holdings"])
    with tabs[0]:
        old_close = 100000 * (1 + bt["V7_old"].fillna(0)).cumprod() if "V7_old" in bt else None
        compare_all({"V7.2": bt["v7_close"], **({"V7.1 (hindsight)": old_close} if old_close is not None else {}), "SPX": bt["spy_close"], "QQQ": bt["qqq_close"], "GLD": bt["gld_close"], "TLT": bt["tlt_close"], "XOM": bt["xom_close"]})
    with tabs[1]:
        tr = load_csv(BT_TRADES, parse_dates=["date"]).copy()
        tr["change"] = tr["change"].map(lambda v: f"{v:+.1%}")
        tr["weight after"] = tr["weight_after"].map(lambda v: f"{v:.1%}")
        tr["value traded"] = tr["value_traded"].map(lambda v: f"${v:,.0f}")
        st.caption("Every trade, filled at the next open. Change = share of the account bought or sold. Chart markers show days when total exposure moved by 0.10x or more.")
        trades_ui(tr, "date", ["date", "symbol", "side", "change", "value traded", "weight after"], "bt")
    with tabs[2]:
        g = st.radio("Period", ["Yearly", "Monthly"], horizontal=True, key="g_bt")
        st.dataframe(returns_table(bt["V7"], bt["SPX"], g), width="stretch", height=460)
    with tabs[3]:
        for lbl, per in [("2007 to now", slice(None)), ("2007 to 2019", slice(None, "2019-12-31")), ("2020 to now", slice("2020-01-01", None))]:
            st.markdown(f"**{lbl}**")
            kpi_row("V7.2", bt["V7"].loc[per], bt["SPX"].loc[per])
            if "V7_old" in bt:
                kpi_row("V7.1 (hindsight)", bt["V7_old"].loc[per], bt["SPX"].loc[per])
    with tabs[4]:
        w = bt[[f"w_{a}" for a in ["SPY", "QQQ", "GLD", "TLT", "XOM", "CASH"]]]
        w.columns = ["SPY", "QQQ", "GLD", "TLT", "XOM", "T-bills / borrowed"]
        st.markdown("Average share of the account, whole history")
        st.dataframe(w.mean().to_frame("average").T.style.format("{:.1%}"), width="stretch", hide_index=True)
        st.markdown("Latest day")
        st.dataframe(w.iloc[[-1]].style.format("{:.1%}"), width="stretch")

elif view == "V7.2 live":
    st.markdown("### V7 · live paper trading")
    daily_hist, intra = alpaca_history()
    if daily_hist is not None and len(daily_hist) >= 2:
        eq = daily_hist
    elif has_live:
        eq = live_daily.set_index("date")["equity"]
    else:
        eq = pd.Series(dtype=float)
    if len(eq) < 2:
        st.info("V7.2 has not started trading yet. Once the daily run is switched on, the account's candles, every trade and the daily signals appear here. "
                "Choose **V7.2 backtest** in the sidebar to explore 2007 to now.")
    if has_live:
        last = live_daily.sort_values("date").iloc[-1]
        c = st.columns(5)
        c[0].metric("Account value", f"${last['equity']:,.0f}")
        c[1].metric("Target exposure", f"{last['target_exposure']:.2f}x")
        c[2].metric("HMM P(stress)", f"{last['p_stress']:.0%}")
        c[3].metric("Brake", share_label(last["brake"], "ON", "off", "on in {:.0%} of settings"))
        c[4].metric("TLT", share_label(last["tlt_held"], "held", "excluded", "allowed in {:.0%} of settings"))
    trades = load_csv(LIVE_TRADES)
    events = []
    if trades is not None and len(trades):
        ft = pd.to_datetime(trades["filled_at"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
        events = [{"time": t, "side": s, "label": sym} for t, s, sym in zip(ft, trades["side"], trades["symbol"])]
    spy = spy_daily((eq.index[0] if len(eq) else pd.Timestamp.today()) - pd.Timedelta(days=400))
    started = len(eq) >= 2
    start = eq.index[0] if started else pd.Timestamp.today() - pd.Timedelta(days=400)
    trim = (lambda d: d.loc[start:] if d is not None else None) if started else (lambda d: d)
    show_chart({"name": "V7.2 · paper account value", "short": "V7.2", "payload": dc.series_payload(equity_candles(eq) if started else None, intraday_candles(intra), events),
                "note": "No V7 account history yet."}, asset_panes(lambda tk: trim(asset_daily(tk, start))), theme, default_range="All" if started else "3M")
    tabs = st.tabs(["Compare all", "Trades", "Monthly / yearly returns", "Daily log"])
    with tabs[0]:
        if started:
            closes = {"V7.2": eq}
            for tk, _ in ASSETS:
                d = asset_daily(tk, start)
                if d is not None:
                    closes["SPX" if tk == "SPY" else tk] = d["close"].loc[start:]
            compare_all(closes)
        else:
            st.info("Starts once V7 has traded for a few days.")
    with tabs[1]:
        if trades is None or trades.empty:
            st.info("No trades yet.")
        else:
            trades_ui(trades, "filled_at", ["filled_at", "symbol", "side", "filled_qty", "filled_avg_price", "filled_value", "status", "order_id"], "live")
    with tabs[2]:
        if len(eq) >= 2 and spy is not None:
            g = st.radio("Period", ["Monthly", "Yearly"], horizontal=True, key="g_live")
            st.dataframe(returns_table(eq.pct_change(fill_method=None), spy["close"].pct_change(fill_method=None).reindex(eq.index), g), width="stretch")
        else:
            st.info("Not enough history yet.")
    with tabs[3]:
        st.dataframe(live_daily.sort_values("date", ascending=False) if has_live else pd.DataFrame(), width="stretch", height=380)

elif view == "Shadow log (V7.1 + research)":
    st.markdown("### Shadow log · V7.1 and research variants, recorded live")
    st.caption("No orders are sent. Every evening, right after V7's run, each variant's target portfolio is computed from the same close and written to a log "
               "that is never changed afterwards. The paper results below come from those frozen targets, traded at the next open with 5 bps costs, "
               "so they are a true out-of-sample record. Purpose: decide in August whether any variant deserves to replace V7.")
    st.dataframe(pd.DataFrame({"variant": list(SHADOW_INFO), "what it is": list(SHADOW_INFO.values())}), hide_index=True, width="stretch")
    tg = load_csv(SHADOW_TARGETS, parse_dates=["date"])
    nav = load_csv(SHADOW_NAV, parse_dates=["date"], index_col="date")
    if tg is None or tg.empty:
        st.info("The shadow log starts with the first evening run after it was switched on. Targets appear here after one run, results after two.")
        st.stop()
    last = tg[tg["date"] == tg["date"].max()].set_index("variant")
    st.markdown(f"**Latest targets** (signals from the close of {tg['date'].max().date()}, for the next open)")
    cols = ["exposure", "SPY", "QQQ", "GLD", "TLT", "XOM", "UUP"]
    st.dataframe(last[cols + ["brake"]].style.format({c: "{:.1%}" for c in cols[1:]} | {"exposure": "{:.2f}x"}), width="stretch")
    if nav is None or len(nav) < 2:
        st.info("Results start after the second evening run.")
        st.stop()
    names = [c for c in nav.columns if c != "SPY"]
    first = nav.iloc[0]
    c = st.columns(len(names))
    for col, n in zip(c, names):
        col.metric(n.replace("V8 ", ""), f"${nav[n].iloc[-1]:,.0f}", f"{nav[n].iloc[-1] / first[n] - 1:+.2%}")
    panes = [{"name": n, "short": n.replace("V8 ", "").replace(" for TLT", ""), "payload": dc.series_payload(equity_candles(nav[n]))} for n in names]
    panes.append({"name": "SPX · SPY ($100k at the start)", "short": "SPX", "payload": dc.series_payload(equity_candles(nav["SPY"]))})
    embed_html(dc.build_html(panes, theme=theme, default_range="All"), dc.total_height(len(panes)))
    tabs = st.tabs(["Compare all", "Target history"])
    with tabs[0]:
        compare_all({("SPX" if n == "SPY" else n): nav[n] for n in nav.columns})
    with tabs[1]:
        st.dataframe(tg.sort_values(["date", "variant"], ascending=[False, True]), width="stretch", height=420, hide_index=True)

else:
    v2 = load_csv(V2_LOG, parse_dates=["date"])
    st.markdown("### Old strategy V2 · archived")
    st.caption("Equal-weight SPY, QQQ, GLD, TLT, XOM at 1.0x or 0x from the HMM regime. Ran on the old paper account from 2026-08-24 to 2026-12-02.")
    eq = v2.groupby("date")["equity"].last()
    events = []
    for _, r in v2[v2["action"].notna()].iterrows():
        for side, sym in re.findall(r"(buy|close)[^;]*?\b(SPY|QQQ|GLD|TLT|XOM|BIL)\b", str(r["action"])):
            events.append({"time": r["date"], "side": "buy" if side == "buy" else "sell", "label": sym})
    spy = spy_daily(eq.index[0] - pd.Timedelta(days=30))
    v2_start = eq.index[0] - pd.Timedelta(days=30)
    show_chart({"name": "V2 · old paper account value", "short": "V2", "payload": dc.series_payload(equity_candles(eq), None, events)},
               asset_panes(lambda tk: (lambda d: d.loc[v2_start:] if d is not None else None)(asset_daily(tk, v2_start)), intraday=False), theme, default_range="All")
    if spy is not None:
        kpi_row("V2", eq.pct_change(fill_method=None), spy["close"].pct_change(fill_method=None).reindex(eq.index))
    st.markdown("**Every action the old strategy took**")
    acts = v2[v2["action"].notna()][["date", "regime", "target_exposure", "action", "equity"]].sort_values("date", ascending=False)
    st.dataframe(acts, width="stretch", height=380, hide_index=True)
