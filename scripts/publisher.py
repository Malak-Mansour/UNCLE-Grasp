import os
from multiprocessing.connection import Client

authkey = os.environ.get("ROBOT_IPC_AUTHKEY")
if not authkey:
    raise SystemExit("Set ROBOT_IPC_AUTHKEY before running this example.")

address = ('localhost', 6000)
conn = Client(address, authkey=authkey.encode())
count = 0
while True:
	conn.send(count)
	count += 1
	# can also send arbitrary objects:
	# conn.send(['a', 2.5, None, int, sum])
conn.close()
