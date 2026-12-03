import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qlab.live import client

c = client()
a = c.get_account()
print(f"Account {a.account_number} ({a.status}), paper")
print(f"Equity ${float(a.equity):,.2f} | cash ${float(a.cash):,.2f} | buying power ${float(a.buying_power):,.2f} | margin multiplier {a.multiplier}")
positions = c.get_all_positions()
if not positions:
    print("No positions.")
for p in positions:
    print(f"  {p.symbol:5s} {float(p.qty):>12.4f} shares  ${float(p.market_value):>12,.2f}  P/L ${float(p.unrealized_pl):>10,.2f}")
