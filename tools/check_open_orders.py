import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest

from qlab.live import client

orders = client().get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))
if not orders:
    print("No open orders.")
for o in orders:
    print(f"{o.symbol:5s} {o.side.value:4s} qty {o.qty} notional {o.notional} status {o.status.value} submitted {o.submitted_at} id {o.id}")
