from dataclasses import dataclass, field, replace

import pandas as pd

from .. import engine, portfolio, signals
from ..data import load_market
from ..portfolio.constraints import cap_weights
from ..portfolio.scaling import realized_vol


@dataclass(frozen=True)
class Config:
    assets: tuple = ("SPY", "QQQ", "GLD", "TLT", "XOM")
    cash: str = "BIL"
    data_start: str = "2007-01-01"
    start: str = "2007-02-01"
    weight_lookback: int = 63
    target_vol: float = 0.09
    vol_lookback: int = 63
    max_exposure: float = 2.0
    brake: bool = True
    brake_mode: str = "binary"
    brake_on: float = 0.50
    brake_off: float = 0.04
    brake_factor: float = 0.5
    smooth_floor: float = 0.5
    reentry: bool = True
    reentry_window: int = 63
    reentry_floor: float = 0.0
    bond: str = "TLT"
    bond_window: int = 63
    bond_enter: float = -0.25
    bond_exit: float = None
    caps: dict = field(default_factory=lambda: {"XOM": 0.05})
    execution: str = "next_open"
    band_pct: float = 0.03
    cost_bps: float = 5.0
    borrow_spread: float = 0.0225
    hmm_params: dict = field(default_factory=dict)
    month_end_today: bool = None

    def but(self, **kw):
        return replace(self, **kw)


def load(cfg, refresh=True):
    market = load_market(cfg.assets, cfg.cash, start=cfg.data_start, borrow_spread=cfg.borrow_spread, refresh=refresh)
    hmm = signals.hmm_spy.compute(cfg.hmm_params, refresh=refresh) if cfg.brake or cfg.reentry else None
    return market, hmm


def bond_ok(cfg, market, idx):
    exit_ = cfg.bond_enter if cfg.bond_exit is None else cfg.bond_exit
    return signals.bond_rule.compute(market.ret, cfg.bond, "SPY", cfg.bond_window, enter=cfg.bond_enter, exit=exit_).reindex(idx).fillna(False)


def direction(cfg, market, hmm=None):
    idx = market.index[market.index >= pd.Timestamp(cfg.start)]
    d = portfolio.weights.inverse_vol(market.ret, list(cfg.assets), lookback=cfg.weight_lookback,
                                      last_is_period_end=cfg.month_end_today).reindex(idx)
    if cfg.bond and cfg.bond in cfg.assets:
        d[cfg.bond] = d[cfg.bond].where(bond_ok(cfg, market, idx), 0.0)
    return d.div(d.sum(axis=1), axis=0).fillna(0.0)


def reentry_ratio(cfg, market, hmm, idx):
    spy = signals.realized_vol.compute(market.close["SPY"], cfg.reentry_window).reindex(idx)
    fast = hmm["fvol"].reindex(idx).ffill()
    return (fast / spy).clip(lower=cfg.reentry_floor, upper=1.0).fillna(1.0)


def brake_state(cfg, hmm, idx):
    ps = hmm["p_stress"].reindex(idx).ffill()
    return portfolio.exposure.vol_regime(ps, 9.0, cfg.brake_on, 1, cfg.brake_off) == 0.5


def smooth_brake(cfg, hmm, idx):
    fvol = hmm["fvol"].reindex(idx).ffill()
    return (fvol.expanding(252).median() / fvol).clip(cfg.smooth_floor, 1.0).fillna(1.0)


def base_target(cfg, market, vol):
    return pd.Series(cfg.target_vol, index=vol.index)


def build_targets(cfg, market, hmm=None, return_parts=False):
    d = direction(cfg, market, hmm)
    vol = realized_vol(d, market.ret, cfg.vol_lookback)
    target = base_target(cfg, market, vol)
    if cfg.reentry:
        vol = vol * reentry_ratio(cfg, market, hmm, d.index)
    if cfg.brake and cfg.brake_mode == "smooth":
        target = target * smooth_brake(cfg, hmm, d.index)
    elif cfg.brake:
        target = target.where(~brake_state(cfg, hmm, d.index), target * cfg.brake_factor)
    scale = (target / vol).clip(0.0, cfg.max_exposure).fillna(1.0)
    W = cap_weights(d.mul(scale, axis=0), cfg.caps, "nav")
    return (W, scale, vol) if return_parts else W


def run(cfg, market=None, hmm=None):
    if market is None:
        market, hmm = load(cfg)
    W = build_targets(cfg, market, hmm)
    return engine.run(W, market, cfg.execution, cfg.band_pct / len(cfg.assets), cfg.cost_bps)


WALKFORWARD_GRID = {
    "vol_lookback": [20, 63],
    "weight_lookback": [63, 126],
    "brake_on": [0.30, 0.50, 0.70],
    "brake_off": [0.02, 0.04, 0.10],
}


def run_walkforward(cfg, market=None, hmm=None, grid=None, first_oos=2009, verbose=False):
    from .walkforward import walkforward
    if market is None:
        market, hmm = load(cfg)
    grid = grid or WALKFORWARD_GRID
    if not cfg.brake:
        grid = {k: v for k, v in grid.items() if not k.startswith("brake")}
    return walkforward(cfg, market, hmm, grid, build_targets, first_oos, verbose)
