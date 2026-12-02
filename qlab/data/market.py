from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import store

TRADING_DAYS = 252


@dataclass
class MarketData:
    close: pd.DataFrame
    open: pd.DataFrame
    ret: pd.DataFrame
    overnight: pd.DataFrame
    intraday: pd.DataFrame
    cash: pd.Series
    borrow: pd.Series
    tbill: pd.Series

    @property
    def index(self):
        return self.ret.index


def load_market(assets, cash="BIL", tbill="^IRX", start="2007-01-01", borrow_spread=0.015, refresh=True):
    assets = list(assets)
    tickers = assets + [cash]
    if refresh:
        store.update(tickers + [tbill])
    frames = {t: store.ohlcv(t, refresh=False).loc[start:] for t in tickers}
    close = pd.DataFrame({t: f["Adj Close"] for t, f in frames.items()})
    factor = pd.DataFrame({t: f["Adj Close"] / f["Close"] for t, f in frames.items()})
    opn = pd.DataFrame({t: f["Open"] for t, f in frames.items()}) * factor
    irx = store.prices(tbill, start=start, refresh=False)[tbill]

    idx = close.join(irx, how="outer").dropna(subset=assets).index
    close, opn = close.reindex(idx), opn.reindex(idx)
    tbill_daily = (irx.reindex(idx).ffill() / 100 / TRADING_DAYS).shift(1)

    ret = close / close.shift(1) - 1
    ret[cash] = ret[cash].fillna(tbill_daily)
    valid_open = (opn > 0) & opn.notna()
    overnight = (opn / close.shift(1) - 1).where(valid_open, ret)
    intraday = (close / opn - 1).where(valid_open, 0.0)
    overnight[cash], intraday[cash] = ret[cash], 0.0

    tb = tbill_daily.iloc[1:].ffill().bfill()
    return MarketData(close=close.iloc[1:], open=opn.iloc[1:], ret=ret.iloc[1:], overnight=overnight.iloc[1:],
                      intraday=intraday.iloc[1:], cash=ret[cash].iloc[1:], borrow=tb + borrow_spread / TRADING_DAYS, tbill=tb)


def log_returns(close):
    return np.log(close / close.shift(1))
