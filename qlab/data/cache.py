import hashlib
import json
import os

import pandas as pd

from .store import ROOT

CACHE_DIR = os.environ.get("SIGNAL_CACHE_DIR", os.path.join(ROOT, "data", "cache"))


def _key(name, params):
    digest = hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return os.path.join(CACHE_DIR, f"{name}_{digest}")


def load(name, params):
    base = _key(name, params)
    if not os.path.exists(base + ".parquet"):
        return None, {}
    meta = {}
    if os.path.exists(base + ".json"):
        with open(base + ".json") as fh:
            meta = json.load(fh).get("meta", {})
    return pd.read_parquet(base + ".parquet"), meta


def save(name, params, df, meta=None):
    os.makedirs(CACHE_DIR, exist_ok=True)
    base = _key(name, params)
    df.to_parquet(base + ".parquet.tmp")
    os.replace(base + ".parquet.tmp", base + ".parquet")
    with open(base + ".json", "w") as fh:
        json.dump({"name": name, "params": params, "meta": meta or {}}, fh, indent=1, sort_keys=True, default=str)
