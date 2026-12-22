import os
from multiprocessing.connection import Listener

authkey = os.environ.get("ROBOT_IPC_AUTHKEY")
if not authkey:
    raise SystemExit("Set ROBOT_IPC_AUTHKEY before running this example.")

address = ('localhost', 6000)     # family is deduced to be 'AF_INET'
listener = Listener(address, authkey=authkey.encode())
conn = listener.accept()
print('connection accepted from', listener.last_accepted)
while True:
    msg = conn.recv()
    # do something with msg
    print(msg)
    if msg == 'close':
        conn.close()
        break
listener.close()
