import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY, SECRET = "ALPACA_V7_KEY", "ALPACA_V7_SECRET"


def load_env(path=None):
    path = path or os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def client(required=True):
    load_env()
    key, secret = os.environ.get(KEY), os.environ.get(SECRET)
    if not key or not secret:
        if required:
            raise RuntimeError(f"Set {KEY} and {SECRET} in .env (local) or as GitHub secrets.")
        return None
    from alpaca.trading.client import TradingClient
    return TradingClient(key, secret, paper=True)
