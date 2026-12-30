"""Coordinator: tracks nodes, places layers on them, runs the generation loop and recovers from node failures.

    SWARM_TOKEN=secret python -m swarm.coordinator --model Qwen/Qwen3-0.6B --ui-port 8080
"""
import argparse
import hmac
import itertools
import logging
import os
import queue
import threading
import time
import uuid
from concurrent import futures

import grpc
from transformers import AutoTokenizer, GenerationConfig

from swarm import swarm_pb2 as pb
from swarm import swarm_pb2_grpc as rpc
from swarm.model import Head, from_disk_first, layer_bytes
from swarm.ui import serve_ui
from swarm.wire import OPTIONS, from_msg, to_msg

log = logging.getLogger("coordinator")
RAM_SHARE = 0.7  # use at most this share of the RAM a node offers
MAX_PROMPT_CHARS, MAX_NEW_TOKENS = 20_000, 1024  # one request holds the whole cluster, so bound it


class NodeFailed(Exception):
    pass


class Node:
    """The coordinator's handle on one connected node: requests go out through `outbox`, replies come back in `inbox`."""

    ids = itertools.count(1)

    def __init__(self, hello, on_lost=lambda node, why: None):
        self.id, self.on_lost = next(Node.ids), on_lost  # names may repeat, ids do not
        self.name, self.ram_mb, self.speed = hello.name, hello.free_ram_mb, max(hello.speed, 0.01)
        self.outbox, self.inbox = queue.Queue(), queue.Queue()
        self.alive, self.range, self.last_ms = True, None, 0.0

    def call(self, msg, timeout):
        if not self.alive:
            raise NodeFailed(f"node {self.name} is gone")
        self.outbox.put(msg)
        try:
            reply = self.inbox.get(timeout=timeout)
        except queue.Empty:
            self.kill("stopped answering")
            raise NodeFailed(f"node {self.name} timed out")
        if reply is None:
            raise NodeFailed(f"node {self.name} disconnected")
        if reply.WhichOneof("kind") == "error":
            self.kill()
            raise NodeFailed(f"node {self.name} failed: {reply.error}")
        return reply

    def kill(self, why="failed"):
        """Mark dead and close the stream. A node that is only slow will reconnect and rejoin as a new node."""
        was_alive, self.alive = self.alive, False
        if was_alive:  # tell watchers before waking the generation thread, or they see the new plan before the loss
            log.warning("node %s lost: %s", self.name, why)
            self.on_lost(self, why)
        self.outbox.put(None)
        self.inbox.put(None)


def place(nodes, n_layers, bytes_per_layer, even=False):
    """Split the layers into contiguous ranges, one per node, in proportion to node speed and capped by node RAM.

    Layers are handed out one by one to the node that would finish its share soonest, so stage times stay balanced.
    With `even`, speed is ignored, so a slow laptop next to a fast one still gets a real share.
    Returns [(node, start, end)]; nodes that get no layers are left out.
    """
    caps = [int(n.ram_mb * 2**20 * RAM_SHARE // bytes_per_layer) for n in nodes]
    if sum(caps) < n_layers:
        raise RuntimeError(f"not enough memory: the nodes can hold {sum(caps)} of {n_layers} layers")
    counts = [0] * len(nodes)
    for _ in range(n_layers):
        i = min((i for i in range(len(nodes)) if counts[i] < caps[i]),
                key=lambda i: (counts[i] + 1) / (1 if even else nodes[i].speed))
        counts[i] += 1
    plan, start = [], 0
    for node, count in zip(nodes, counts):
        if count:
            plan.append((node, start, start + count))
            start += count
    return plan


class Coordinator(rpc.SwarmServicer):
    def __init__(self, model, token, dtype="float32", timeout=10.0, wait=60.0, even=False):
        self.model, self.token, self.dtype, self.timeout, self.wait = model, token, dtype, timeout, wait
        self.even = even
        self.head = Head(model, dtype)
        self.tok = from_disk_first(AutoTokenizer, model)
        self.layer_bytes = layer_bytes(model, dtype)
        try:
            eos = from_disk_first(GenerationConfig, model).eos_token_id
        except OSError:
            eos = None
        self.eos = {self.tok.eos_token_id} | set(eos if isinstance(eos, list) else [eos])
        self.nodes, self.pipeline, self.dirty = [], [], False
        self.lock = threading.Lock()  # one generation at a time
        self.members = threading.Lock()  # guards self.nodes
        self.watchers = []  # one queue per open UI page
        self.pause = 0.0  # slow motion: seconds to wait before each hop, so people can follow a token
        self.run = None  # the current or last answer, for a UI page that opens late
        self.finished = {}  # (prompt ids, max tokens) -> (answer ids, failures), to compare runs

    # --- what the UI sees --------------------------------------------------------------------------------------

    def emit(self, kind, **data):
        for q in list(self.watchers):
            try:
                q.put_nowait({"kind": kind, **data})
            except queue.Full:  # a page that stopped reading; its connection closes and the browser reconnects
                if q in self.watchers:
                    self.watchers.remove(q)

    def snapshot(self):
        with self.members:
            nodes = [n for n in self.nodes if n.alive]
        return {"model": self.model, "layers": self.head.n_layers, "width": self.head.embed_tokens.embedding_dim,
                "slow": self.pause > 0, "nodes": [
                    {"id": n.id, "name": n.name, "range": n.range, "speed": round(n.speed), "ram_mb": n.ram_mb}
                    for n in nodes]}

    def _lost(self, node, why):
        self.emit("lost", id=node.id, name=node.name, why=why)

    def disconnect(self, node_id):
        """Cut one node's connection, as if its cable were pulled. It dials back in by itself after a few seconds."""
        with self.members:
            node = next((n for n in self.nodes if n.id == node_id and n.alive), None)
        if node:
            node.kill("connection cut")
        return node is not None

    # --- node side ---------------------------------------------------------------------------------------------

    def Join(self, requests, context):
        first = next(requests, None)
        if first is None or first.WhichOneof("kind") != "hello" or not self._valid(first.hello.token):
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "first message must be a hello with the right token")
        node = Node(first.hello, self._lost)

        def pump():  # replies from the node; when the stream ends the node is dead
            try:
                for msg in requests:
                    node.inbox.put(msg)
            except grpc.RpcError:
                pass
            node.kill("disconnected")

        threading.Thread(target=pump, daemon=True).start()
        with self.members:
            self.nodes.append(node)
            self.dirty = True  # use the new node from the next request on
        log.info("node %s joined: %d MB free, %.1f GFLOP/s", node.name, node.ram_mb, node.speed)
        self.emit("state", **self.snapshot())
        while (msg := node.outbox.get()) is not None:
            yield msg

    def reshard(self, active=lambda: True):
        """Place all layers on the live nodes and make them load their ranges. Returns the seconds it took.

        Gives up waiting for nodes once `active()` is false (the client left or pressed Stop).
        """
        t0 = time.perf_counter()
        while True:
            with self.members:
                self.nodes = [n for n in self.nodes if n.alive]
                nodes, self.dirty = sorted(self.nodes, key=lambda n: n.name), False
            if not nodes:
                if not active():
                    return time.perf_counter() - t0
                if time.perf_counter() - t0 > self.wait:
                    raise RuntimeError("no nodes connected")
                time.sleep(0.5)
                continue
            plan = place(nodes, self.head.n_layers, self.layer_bytes, self.even)
            self.emit("plan", plan=[{"id": n.id, "range": (s, e)} for n, s, e in plan])

            def load(step):
                node, start, end = step
                if node.range != (start, end):
                    node.range = None
                    node.call(pb.CoordMsg(load=pb.Load(model=self.model, start=start, end=end, dtype=self.dtype)), 600)
                    node.range = (start, end)
                self.emit("loaded", id=node.id)

            try:
                with futures.ThreadPoolExecutor(len(plan)) as pool:
                    list(pool.map(load, plan))
            except NodeFailed as e:  # a node died while loading: plan again without it
                log.warning("%s during re-shard", e)
                continue
            planned = [n for n, _, _ in plan]
            for node in nodes:
                if node not in planned:
                    node.range = None
            self.pipeline = plan
            self.emit("state", **self.snapshot())
            log.info("pipeline: %s", ", ".join(f"{n.name}[{s}:{e}]" for n, s, e in plan))
            return time.perf_counter() - t0

    def forward(self, session, ids, reset):
        h = self.head.embed(ids)
        for node, _, _ in self.pipeline:
            self.emit("hop", id=node.id)
            if self.pause:
                time.sleep(self.pause)
            t0 = time.perf_counter()
            task = pb.Task(session=session, hidden=to_msg(h), reset=reset)
            reply = node.call(pb.CoordMsg(task=task), self.timeout + 0.05 * len(ids))
            try:
                out = from_msg(reply.hidden)
            except (ValueError, RuntimeError) as e:  # bad dtype, or bytes that do not fit the shape
                node.kill("sent bad data")
                raise NodeFailed(f"node {node.name} sent a bad tensor: {e}")
            if out.shape != h.shape:  # never trust a node's output blindly
                node.kill("sent bad data")
                raise NodeFailed(f"node {node.name} sent shape {tuple(out.shape)}, expected {tuple(h.shape)}")
            node.last_ms = (time.perf_counter() - t0) * 1000
            h = out
        return h

    # --- client side -------------------------------------------------------------------------------------------

    def _valid(self, token):
        return hmac.compare_digest(token.encode(), self.token.encode())

    def _check_client(self, context):
        if not self._valid(dict(context.invocation_metadata()).get("token", "")):
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "missing or wrong token")

    def Generate(self, req, context):
        self._check_client(context)
        if len(req.text) > MAX_PROMPT_CHARS:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"prompt longer than {MAX_PROMPT_CHARS} characters")
        try:
            yield from self.answer(req.text, req.max_tokens, req.raw, context.is_active)
        except RuntimeError as e:  # no nodes, or not enough memory across them
            context.abort(grpc.StatusCode.UNAVAILABLE, str(e))

    def answer(self, text, max_tokens=0, raw=False, active=lambda: True):
        """Yield the answer to one prompt as pb.Token messages. Requests wait for each other."""
        if raw or not self.tok.chat_template:  # base models have no chat template
            ids = self.tok(text).input_ids
        else:
            # Qwen3 thinks by default, which spends the token budget; templates without the flag ignore it.
            ids = self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                               tokenize=True, return_dict=False, enable_thinking=False)
        with self.lock:
            self.run = {"prompt": text, "text": "", "tokens": 0, "active": True, "result": None}
            self.emit("start", prompt=text, prompt_tokens=len(ids))
            try:
                yield from self._generate(ids, min(max_tokens or 128, MAX_NEW_TOKENS), active)
            except RuntimeError as e:
                self.run["result"] = {"error": str(e)}
                raise
            finally:  # also reached when the client hangs up
                self.run["active"] = False
                self.run["result"] = self.run["result"] or {"stopped": True}
                self.emit("done", **self.run["result"])

    def _generate(self, ids, max_tokens, active):
        prompt, new, reset, session, text = tuple(ids), list(ids), True, uuid.uuid4().hex, ""
        n_prompt, failures, start = len(ids), 0, time.perf_counter()
        if self.dirty or not self.pipeline or any(not n.alive for n, _, _ in self.pipeline):
            self.reshard(active)
        while len(ids) - n_prompt < max_tokens:
            if not active():
                return
            t0 = time.perf_counter()
            try:
                tok = self.head.next_token(self.forward(session, new, reset))
            except NodeFailed as e:
                log.warning("%s", e)
                failures += 1
                secs = self.reshard(active)
                # Replay prompt + answer so far: the new owners of the layers rebuild their KV caches.
                new, reset = list(ids), True
                self.emit("replay", tokens=len(ids), seconds=round(secs, 2))
                yield pb.Token(event=f"{e}; re-sharded over {len(self.pipeline)} nodes in {secs:.1f} s")
                continue
            ids.append(tok)
            new, reset = [tok], False
            if tok in self.eos:
                break
            full, piece = self.tok.decode(ids[n_prompt:], skip_special_tokens=True), ""
            if not full.endswith("\ufffd"):  # else the token ends inside a character (emoji): wait for the rest
                piece, text = full[len(text):], full
            self.run.update(text=text, tokens=len(ids) - n_prompt)
            self.emit("token", text=piece, n=len(ids) - n_prompt)
            yield pb.Token(id=tok, text=piece, ms=(time.perf_counter() - t0) * 1000)

        answer, key = ids[n_prompt:], (prompt, max_tokens)
        before = self.finished.get(key)
        # shortcut: remembers the last 100 prompts at most, then starts over; use an LRU if this ever serves many users
        if len(self.finished) >= 100:
            self.finished.clear()
        self.finished[key] = (answer, failures)
        self.run["result"] = {"tokens": len(answer), "seconds": round(time.perf_counter() - start, 2),
                              "failures": failures, "same": before and before[0] == answer,
                              "failures_before": before and before[1], "cut": bool(answer) and answer[-1] not in self.eos}

    def Status(self, req, context):
        self._check_client(context)
        return pb.ClusterStatus(model=self.model, layers=self.head.n_layers, nodes=[
            pb.NodeStatus(name=n.name, start=n.range[0] if n.range else -1, end=n.range[1] if n.range else -1,
                          speed=n.speed, free_ram_mb=n.ram_mb, last_ms=n.last_ms)
            for n in self.nodes if n.alive])


def serve(coordinator, port):
    server = grpc.server(futures.ThreadPoolExecutor(64), options=OPTIONS)
    rpc.add_SwarmServicer_to_server(coordinator, server)
    port = server.add_insecure_port(f"[::]:{port}")
    server.start()
    return server, port


def main():
    p = argparse.ArgumentParser(description="Swarm coordinator")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--port", type=int, default=50051)
    p.add_argument("--token", default=os.environ.get("SWARM_TOKEN"), required="SWARM_TOKEN" not in os.environ,
                   help="shared secret for nodes and clients (default: $SWARM_TOKEN, which keeps it out of `ps`)")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--timeout", type=float, default=10.0, help="seconds before a silent node is declared dead")
    p.add_argument("--even", action="store_true", help="give every node the same share instead of sizing it by speed")
    p.add_argument("--ui-port", type=int, help="also serve the web UI on http://localhost:PORT (this machine only)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    coordinator = Coordinator(args.model, args.token, args.dtype, args.timeout, even=args.even)
    server, port = serve(coordinator, args.port)
    log.info("listening on port %d", port)
    if args.ui_port is not None:
        log.info("UI on http://localhost:%d", serve_ui(coordinator, port, args.ui_port).server_port)
    server.wait_for_termination()


if __name__ == "__main__":
    main()
