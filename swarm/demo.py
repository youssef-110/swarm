"""The whole demo with one command: a coordinator, a few node processes on this machine, and the UI in the browser.

    python -m swarm.demo
    python -m swarm.demo --nodes 1 --even      # then connect real laptops from the UI ("Connect a laptop")
"""
import argparse
import logging
import os
import secrets
import signal
import subprocess
import sys
import webbrowser

from swarm.coordinator import Coordinator, serve
from swarm.ui import lan_ip, serve_ui


def main():
    p = argparse.ArgumentParser(description="Swarm demo")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--nodes", type=int, default=3, help="node processes to start on this machine")
    p.add_argument("--even", action="store_true", help="same share for every machine, so slow laptops get real work")
    p.add_argument("--timeout", type=float, default=5.0, help="seconds before a silent machine is given up")
    p.add_argument("--port", type=int, default=50051)
    p.add_argument("--ui-port", type=int, default=8080)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    def stop(*_):
        raise KeyboardInterrupt

    # Closing the terminal window must stop the node processes too, not only Ctrl+C.
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):  # Windows has no SIGHUP
            signal.signal(getattr(signal, name), stop)

    token = os.environ.get("SWARM_TOKEN") or secrets.token_urlsafe(12)
    print(f"Loading {args.model} ...", flush=True)
    coordinator = Coordinator(args.model, token, args.dtype, args.timeout, even=args.even)
    server, port = serve(coordinator, args.port)
    nodes = []
    try:
        ui = serve_ui(coordinator, port, args.ui_port)
        for i in range(args.nodes):
            nodes.append(subprocess.Popen(
                [sys.executable, "-m", "swarm.node", "--coordinator", f"localhost:{port}", "--threads", "2",
                 "--name", f"Machine {chr(65 + i)}"], env={**os.environ, "SWARM_TOKEN": token}))
        url = f"http://localhost:{ui.server_port}"
        print(f"\n  Swarm is running: {url}\n  Other machines join at {lan_ip()}:{port}\n  Ctrl+C stops everything.\n",
              flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        server.wait_for_termination()
    except KeyboardInterrupt:
        pass
    finally:
        for node in nodes:
            node.terminate()
        server.stop(0)


if __name__ == "__main__":
    main()
