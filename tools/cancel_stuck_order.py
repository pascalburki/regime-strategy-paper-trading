import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qlab.live import client

if len(sys.argv) != 2:
    sys.exit("usage: python tools/cancel_stuck_order.py <order id>   (find ids with tools/check_open_orders.py)")
client().cancel_order_by_id(sys.argv[1])
print(f"Cancel request sent for order {sys.argv[1]}")
