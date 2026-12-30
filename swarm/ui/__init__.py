"""The web UI: a page that shows the cluster live, served from the coordinator with the standard library only.

The page listens to /api/events (server-sent events), so it shows every request, also those from the command line.
It is reachable from this machine only; for a coordinator on EC2, use `ssh -L 8080:localhost:8080 <host>`.
"""
import json
import mimetypes
import queue
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).parent
FILES = {f"/{p.name}": p for p in HERE.iterdir() if p.suffix in {".html", ".css", ".js", ".svg", ".woff2", ".png"}}
FILES["/"] = FILES.get("/index.html")
SLOW = 0.9  # seconds per hop in slow motion


def lan_ip():
    """This machine's address on the local network. Connecting a UDP socket picks a route but sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:  # no network at all
            return "localhost"


def serve_ui(coordinator, grpc_port, port):
    stop = threading.Event()

    def ask(text):
        stop.clear()
        try:
            for _ in coordinator.answer(text, 400, active=lambda: not stop.is_set()):
                pass
        except RuntimeError:
            pass  # already sent to the page as the result

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def allowed(self):
            """Only pages served from here: a foreign site could otherwise reach this port through DNS rebinding."""
            if self.headers.get("Host", "").rsplit(":", 1)[0] in ("localhost", "127.0.0.1"):
                return True
            self.reply(403, {"error": "open this page as localhost"})

        def reply(self, code, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.allowed():
                return
            if self.path == "/api/events":
                return self.events()
            if self.path == "/api/join":
                return self.reply(200, {"address": f"{lan_ip()}:{grpc_port}", "token": coordinator.token})
            if file := FILES.get(self.path):
                return self.reply(200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or "font/woff2")
            self.reply(404, {"error": "not found"})

        def events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            q = queue.Queue(5000)
            coordinator.watchers.append(q)
            try:
                event = {"kind": "hello", "run": coordinator.run, **coordinator.snapshot()}
                while True:
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode() if event else b": still here\n\n")
                    self.wfile.flush()
                    try:
                        event = q.get(timeout=10)
                    except queue.Empty:
                        if q not in coordinator.watchers:
                            break
                        event = None
            except OSError:
                pass  # the page was closed
            finally:
                if q in coordinator.watchers:
                    coordinator.watchers.remove(q)
                self.close_connection = True

        def do_POST(self):
            # Another site cannot send JSON here without a CORS preflight, which this server never grants.
            if not self.allowed():
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if self.headers.get("Content-Type") != "application/json" or not 0 < size < 100_000:
                    raise ValueError
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError
            except ValueError:
                self.close_connection = True  # the body may be unread
                return self.reply(400, {"error": "expected a small JSON object"})
            if self.path == "/api/ask":
                text = str(data.get("text", "")).strip()
                if not 0 < len(text) <= 2000:
                    return self.reply(400, {"error": "Write a question of up to 2,000 characters."})
                if coordinator.lock.locked():
                    return self.reply(409, {"error": "Still answering the last question."})
                threading.Thread(target=ask, args=(text,), daemon=True).start()
            elif self.path == "/api/stop":
                stop.set()
            elif self.path == "/api/slow":
                coordinator.pause = SLOW if data.get("on") else 0.0
                coordinator.emit("slow", on=coordinator.pause > 0)
            elif self.path == "/api/disconnect":
                if not coordinator.disconnect(data.get("id")):
                    return self.reply(404, {"error": "That machine is already gone."})
            else:
                return self.reply(404, {"error": "not found"})
            self.reply(202, {})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
