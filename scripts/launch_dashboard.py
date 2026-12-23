"""Open the local site once it responds, reusing a running server."""

import subprocess
import sys
import time
import webbrowser
from http.client import HTTPConnection, HTTPException

URL = "http://127.0.0.1:8792/"
TASK = "Wintrader Site"
TASK_WAIT_S = 40


def ready():
    conn = HTTPConnection("127.0.0.1", 8792, timeout=1)
    try:
        conn.request("GET", "/")
        response = conn.getresponse()
        return response.status == 200 and b'id="chart"' in response.read(500000)
    except (OSError, HTTPException):
        return False
    finally:
        conn.close()


def start_task():
    """Start the background site. False if its Windows task is missing or turned off."""
    try:
        done = subprocess.run(["schtasks", "/run", "/tn", TASK], capture_output=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return done.returncode == 0
    except OSError:
        return False


def start_here():
    print("Leave this window open. Closing it stops Wintrader.", flush=True)
    return subprocess.Popen([sys.executable, "scripts/local_site.py"])


def main():
    server = None
    if not ready():
        began = time.monotonic()
        if not start_task():
            server = start_here()
        deadline = began + 90
        while not ready():
            if server is None and time.monotonic() - began >= TASK_WAIT_S:
                server = start_here()
                deadline = time.monotonic() + 90
            # Code 0 means another copy has the address and may still be starting: wait for it.
            if server is not None and server.poll():
                print("Wintrader stopped during startup. Check the error above.")
                return 1
            if time.monotonic() >= deadline:
                print("Startup is taking longer than expected. Try", URL)
                return server.wait() or 1
            time.sleep(0.5)
    print("Wintrader is ready at", URL, flush=True)
    if not webbrowser.open(URL):
        input("Open the address above in your browser. Press Enter to continue.")
    return server.wait() if server else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
