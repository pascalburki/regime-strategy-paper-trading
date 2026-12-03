import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qlab.data.store import ohlcv, prices, status, update  # noqa: E402,F401

if __name__ == "__main__":
    from qlab.data import store
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    args = sys.argv[2:]
    if cmd == "update":
        store.update(args or store.status()["ticker"].tolist(), verbose=True)
    elif cmd == "refresh":
        store.update(args or store.status()["ticker"].tolist(), force=True, verbose=True)
    print(store.status().to_string(index=False))
