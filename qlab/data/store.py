import fcntl
import json
import os
import sys
from contextlib import contextmanager
from datetime import date

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STORE = os.environ.get("DATA_STORE_DIR", os.path.join(ROOT, "data", "prices"))
META = os.path.join(STORE, "_meta.json")
LOCK = os.path.join(STORE, "_lock")
COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]
OVERLAP_DAYS = 10
OFFLINE = os.environ.get("DATA_OFFLINE") == "1"


def _path(ticker):
    return os.path.join(STORE, ticker.replace("^", "_idx_").replace("/", "_") + ".parquet")


@contextmanager
def _locked():
    os.makedirs(STORE, exist_ok=True)
    with open(LOCK, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _read_meta():
    if not os.path.exists(META):
        return {}
    with open(META) as fh:
        return json.load(fh)


def _write_meta(meta):
    tmp = META + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(meta, fh, indent=1, sort_keys=True)
    os.replace(tmp, META)


def _download(ticker, start=None):
    import yfinance as yf
    kw = {"start": start} if start else {"period": "max"}
    df = yf.download(ticker, auto_adjust=False, actions=True, progress=False, multi_level_index=False, **kw)
    if df is None or df.empty:
        raise RuntimeError(f"no data returned for {ticker}")
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = 0.0 if c in ("Dividends", "Stock Splits") else float("nan")
    return df[COLUMNS].astype(float).dropna(subset=["Close"])


def _save(ticker, df):
    tmp = _path(ticker) + ".tmp"
    df.to_parquet(tmp)
    os.replace(tmp, _path(ticker))


def _update_one(ticker, meta, force=False):
    today = date.today().isoformat()
    path = _path(ticker)
    info = meta.get(ticker, {})
    if os.path.exists(path) and not force and info.get("checked") == today:
        return "fresh"
    if not os.path.exists(path) or force:
        df = _download(ticker)
        _save(ticker, df)
        meta[ticker] = {"checked": today, "first": str(df.index[0].date()), "last": str(df.index[-1].date()),
                        "rows": len(df), "full_refresh": today}
        return "full download"
    old = pd.read_parquet(path)
    start = (old.index[-1] - pd.Timedelta(days=OVERLAP_DAYS)).strftime("%Y-%m-%d")
    new = _download(ticker, start)
    common = old.index.intersection(new.index)
    if len(common):
        a, b = old.loc[common, "Adj Close"], new.loc[common, "Adj Close"]
        restated = ((a - b).abs() > 1e-6 * b.abs().clip(lower=1)).any()
        split_or_div = (new.loc[new.index.difference(old.index), ["Dividends", "Stock Splits"]] != 0).any().any()
        if restated or split_or_div:
            return _update_one(ticker, meta, force=True) + " (adjusted history restated)"
    df = pd.concat([old.loc[~old.index.isin(new.index)], new]).sort_index()
    _save(ticker, df)
    meta[ticker] = info | {"checked": today, "last": str(df.index[-1].date()), "rows": len(df)}
    return f"+{len(df) - len(old)} rows"


def update(tickers, force=False, verbose=False):
    with _locked():
        meta = _read_meta()
        for t in tickers:
            if OFFLINE and os.path.exists(_path(t)):
                continue
            msg = _update_one(t, meta, force)
            if verbose or msg not in ("fresh",):
                print(f"[data_store] {t}: {msg}", file=sys.stderr)
        _write_meta(meta)


def ohlcv(ticker, start=None, end=None, refresh=True):
    if refresh:
        update([ticker])
    df = pd.read_parquet(_path(ticker))
    return df.loc[start:end]


def prices(tickers, start=None, end=None, adjusted=True, refresh=True):
    tickers = [tickers] if isinstance(tickers, str) else list(tickers)
    if refresh:
        update(tickers)
    field = "Adj Close" if adjusted else "Close"
    out = pd.DataFrame({t: pd.read_parquet(_path(t), columns=[field])[field] for t in tickers}).sort_index()
    return out.loc[start:end]


def status():
    meta = _read_meta()
    rows = []
    for name in sorted(os.listdir(STORE)) if os.path.isdir(STORE) else []:
        if name.endswith(".parquet"):
            t = name[:-8].replace("_idx_", "^")
            df = pd.read_parquet(os.path.join(STORE, name), columns=["Close"])
            rows.append({"ticker": t, "first": df.index[0].date(), "last": df.index[-1].date(), "rows": len(df),
                         "last checked": meta.get(t, {}).get("checked"), "size KB": os.path.getsize(os.path.join(STORE, name)) // 1024})
    return pd.DataFrame(rows)
