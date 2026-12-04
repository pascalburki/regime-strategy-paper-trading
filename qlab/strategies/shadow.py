"""Shadow variants of V7, logged daily out of sample by run_v8_shadow.py (no orders are ever sent).

Only what the shadow log needs, on top of V7's rules:
  bond_alt     an extra asset (here the dollar ETF UUP) held only in TLT's slot while the bond rule has TLT out
  trend_flat   assets dropped while their own return over trend_lookback days is negative
  max_exposure a different hard cap (e.g. 1x = no borrowing), inherited from V7's Config
"""
from dataclasses import dataclass

from .. import engine
from ..portfolio.constraints import cap_weights
from ..portfolio.scaling import realized_vol
from . import vol_target as v7


@dataclass(frozen=True)
class Config(v7.Config):
    bond_alt: str = None
    trend_flat: tuple = None
    trend_lookback: int = 126


def _renorm(d):
    return d.div(d.sum(axis=1).where(lambda x: x > 0), axis=0).fillna(0.0)


def build_targets(cfg, market, hmm=None, return_parts=False):
    d = v7.direction(cfg, market, hmm)
    if cfg.bond_alt:
        ok = v7.bond_ok(cfg, market, d.index)
        d[cfg.bond_alt] = d[cfg.bond_alt].where(~ok, 0.0)
        d = _renorm(d)
    if cfg.trend_flat:
        close = market.close[list(cfg.trend_flat)]
        down = (close / close.shift(cfg.trend_lookback) - 1 < 0).reindex(d.index).fillna(False)
        for a in cfg.trend_flat:
            d[a] = d[a].where(~down[a], 0.0)
        d = _renorm(d)
    vol = realized_vol(d, market.ret, cfg.vol_lookback)
    target = v7.base_target(cfg, market, vol)
    if cfg.reentry:
        vol = vol * v7.reentry_ratio(cfg, market, hmm, d.index)
    if cfg.brake:
        target = target.where(~v7.brake_state(cfg, hmm, d.index), target * cfg.brake_factor)
    scale = (target / vol).clip(0.0, cfg.max_exposure).fillna(1.0)
    W = cap_weights(d.mul(scale, axis=0), cfg.caps, "nav")
    return (W, scale, vol) if return_parts else W


def run(cfg, market=None, hmm=None):
    if market is None:
        market, hmm = v7.load(cfg)
    W = build_targets(cfg, market, hmm)
    return engine.run(W, market, cfg.execution, cfg.band_pct / len(cfg.assets), cfg.cost_bps)
