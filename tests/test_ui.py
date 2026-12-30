"""The web UI's HTTP side: what the page can see and do, and what other websites cannot."""
import json
import queue
import threading
import time
from http.client import HTTPConnection
from types import SimpleNamespace

import pytest

from swarm.coordinator import Coordinator, place, serve
from swarm.node import Worker
from swarm.ui import serve_ui


@pytest.fixture
def ui(tiny_model):
    coord = Coordinator(tiny_model, "secret", timeout=5, wait=10)
    server, port = serve(coord, 0)
    web = serve_ui(coord, port, 0)
    workers = [Worker(f"localhost:{port}", "secret", name=f"node{i}") for i in range(2)]
    for w in workers:
        threading.Thread(target=w.run, daemon=True).start()
    deadline = time.time() + 30
    while len(coord.nodes) < 2:
        assert time.time() < deadline, "nodes did not join"
        time.sleep(0.05)
    yield SimpleNamespace(coord=coord, port=web.server_port)
    for w in workers:
        w.stop()
    web.shutdown()
    server.stop(0)


def call(ui, method, path, data=None, **headers):
    c = HTTPConnection("127.0.0.1", ui.port, timeout=10)
    if data is not None:
        headers.setdefault("Content-Type", "application/json")
    c.request(method, path, json.dumps(data) if data is not None else None, headers)
    r = c.getresponse()
    return r.status, r.read()


def listen(ui):
    c = HTTPConnection("127.0.0.1", ui.port, timeout=20)
    c.request("GET", "/api/events")
    r = c.getresponse()
    while line := r.readline():
        if line.startswith(b"data: "):
            yield json.loads(line[6:])


def answer(ui, events, on_token=lambda n: None):
    assert call(ui, "POST", "/api/ask", {"text": "hello swarm"})[0] == 202
    text, seen = "", []
    for e in events:
        seen.append(e["kind"])
        if e["kind"] == "token":
            text += e["text"]
            on_token(e["n"])
        if e["kind"] == "done":
            return text, e, seen


def test_page_follows_an_answer_through_a_failure(ui):
    events = listen(ui)
    hello = next(events)
    assert hello["layers"] == 6 and [n["name"] for n in sorted(hello["nodes"], key=lambda n: n["name"])] == ["node0", "node1"]

    clean, done, seen = answer(ui, events)
    assert clean and done["failures"] == 0 and done["same"] is None
    assert [k for k in seen if k in ("start", "plan", "loaded", "done")] == ["start", "plan", "loaded", "loaded", "done"]

    victim = ui.coord.pipeline[0][0].id
    broken, done, seen = answer(
        ui, events, lambda n: n == 4 and call(ui, "POST", "/api/disconnect", {"id": victim}))
    assert broken == clean and done["failures"] == 1 and done["same"] is True and done["failures_before"] == 0
    assert seen.index("lost") < seen.index("replay")


def test_other_websites_are_refused(ui):
    assert call(ui, "GET", "/")[0] == 200
    assert call(ui, "GET", "/api/join", Host="evil.example")[0] == 403  # DNS rebinding
    assert call(ui, "POST", "/api/ask", {"text": "hi"}, **{"Content-Type": "text/plain"})[0] == 400  # cross-site form
    assert call(ui, "GET", "/../coordinator.py")[0] == 404
    assert call(ui, "POST", "/api/ask", {"text": " "})[0] == 400


def test_even_split_ignores_speed():
    nodes = [SimpleNamespace(name=n, ram_mb=10_000, speed=s) for n, s in (("fast", 100.0), ("slow", 1.0))]
    assert [e - s for _, s, e in place(nodes, 10, 2**20, even=True)] == [5, 5]


def test_character_split_over_tokens_is_not_garbled(ui, monkeypatch):
    """An emoji spans several byte-level tokens; half of one must never reach the client."""
    ids = iter(ui.coord.tok("a🙂b").input_ids)
    monkeypatch.setattr(ui.coord.head, "next_token", lambda hidden: next(ids))
    assert "".join(t.text for t in ui.coord.answer("x", 6)) == "a🙂b"


def test_loss_is_reported_before_recovery_and_stop_works_without_nodes(ui):
    q = queue.Queue()
    ui.coord.watchers.append(q)
    for node in list(ui.coord.nodes):
        ui.coord.disconnect(node.id)
    assert q.get(timeout=1)["kind"] == "lost"
    ui.coord.nodes = []
    ui.coord.wait = 60
    t0 = time.time()
    assert list(ui.coord.answer("hi", 5, active=lambda: time.time() < t0 + 0.3)) == []
    assert time.time() - t0 < 1.9  # the nodes dial back in after 2 s, so this did not wait for them
    assert ui.coord.run["result"] == {"stopped": True}
