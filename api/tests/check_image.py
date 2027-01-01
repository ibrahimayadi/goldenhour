"""Does the API's image answer a caller from outside, when its own command starts it?

Run by ``api/tests/Dockerfile`` in the image, before the tests add their packages: nothing can then
stand in for one that the image lacks. It asks at the container's own address, as a host does. A
server that listens to ``127.0.0.1`` only would answer itself, and nobody else.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time

from check_host import Host, compare

# The image's CMD and port (policy test).
COMMAND = ["uvicorn", "goldenhour_api.main:app"]
PORT = 8080
START_LIMIT_S = 60


def _own_address() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
        # Nothing is sent: this asks the system which of its addresses leads outside.
        route.connect(("192.0.2.1", PORT))
        return str(route.getsockname()[0])


def _wait(server: subprocess.Popen[bytes], address: str) -> None:
    limit = time.monotonic() + START_LIMIT_S
    while True:
        try:
            socket.create_connection((address, PORT), timeout=1).close()
            return
        except OSError:
            if server.poll() is not None or time.monotonic() > limit:
                raise
            time.sleep(0.1)


if __name__ == "__main__":
    own = _own_address()
    if own.startswith("127."):
        sys.exit("this container has no address of its own, so the check would prove nothing")
    server = subprocess.Popen(COMMAND)  # noqa: S603 - the image's own command
    try:
        _wait(server, own)
        compared, differing = compare(Host(f"http://{own}:{PORT}"))
    finally:
        server.terminate()
        server.wait()
    sys.stdout.write(f"{compared} stored calls compared, {len(differing)} differ\n")
    sys.exit(1 if differing or not compared else 0)
