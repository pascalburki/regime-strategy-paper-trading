from . import vol_target

STRATEGIES = {
    "V7": (vol_target, vol_target.Config(),
           "Best: inverse-vol direction, 9% vol target (max 1.5x), HMM stress brake (50%/4%), HMM re-entry, TLT only when corr < -0.25"),
    "V6": (vol_target, vol_target.Config(brake_mode="smooth", smooth_floor=0.25, reentry=False,
                                             target_vol=0.06, max_exposure=1.5),
           "Second best: 6% vol target scaled smoothly by median HMM vol / HMM vol (down to 0.25x)"),
}


def run(name, market=None, hmm=None):
    module, cfg, _ = STRATEGIES[name]
    return module.run(cfg, market, hmm)
