from . import vol_target

STRATEGIES = {
    "V7": (vol_target, vol_target.Config(),
           "Ensemble: average of 216 settings (weight window, brake level, bond rule, XOM cap, HMM window); 9% vol target (max 2x), HMM brake and re-entry"),
    "V6": (vol_target, vol_target.Config(brake_mode="smooth", smooth_floor=0.25, reentry=False,
                                             target_vol=0.06, max_exposure=1.5),
           "Second best: 6% vol target scaled smoothly by median HMM vol / HMM vol (down to 0.25x)"),
}


def run(name, market=None, hmm=None):
    module, cfg, _ = STRATEGIES[name]
    return module.run(cfg, market, hmm)
