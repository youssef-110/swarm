"""Coordinator: tracks nodes, places layers on them, runs the generation loop and recovers from node failures.

    SWARM_TOKEN=secret python -m swarm.coordinator --model Qwen/Qwen2.5-0.5B-Instruct
"""
import argparse
import hmac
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
from swarm.model import Head, layer_bytes
from swarm.wire import OPTIONS, from_msg, to_msg

log = logging.getLogger("coordinator")
RAM_SHARE = 0.7  # use at most this share of the RAM a node offers
MAX_PROMPT_CHARS, MAX_NEW_TOKENS = 20_000, 1024  # one request holds the whole cluster, so bound it


class NodeFailed(Exception):
    pass


class Node:
    """The coordinator's handle on one connected node: requests go out through `outbox`, replies come back in `inbox`."""

    def __init__(self, hello):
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
            self.kill()
            raise NodeFailed(f"node {self.name} timed out")
        if reply is None:
            raise NodeFailed(f"node {self.name} disconnected")
        if reply.WhichOneof("kind") == "error":
            self.kill()
            raise NodeFailed(f"node {self.name} failed: {reply.error}")
        return reply

    def kill(self):
        """Mark dead and close the stream. A node that is only slow will reconnect and rejoin as a new node."""
        if self.alive:
            log.warning("node %s lost", self.name)
        self.alive = False
        self.outbox.put(None)
        self.inbox.put(None)


def place(nodes, n_layers, bytes_per_layer):
    """Split the layers into contiguous ranges, one per node, in proportion to node speed and capped by node RAM.

    Layers are handed out one by one to the node that would finish its share soonest, so stage times stay balanced.
    Returns [(node, start, end)]; nodes that get no layers are left out.
    """
    caps = [int(n.ram_mb * 2**20 * RAM_SHARE // bytes_per_layer) for n in nodes]
    if sum(caps) < n_layers:
        raise RuntimeError(f"not enough memory: the nodes can hold {sum(caps)} of {n_layers} layers")
    counts = [0] * len(nodes)
    for _ in range(n_layers):
        i = min((i for i in range(len(nodes)) if counts[i] < caps[i]), key=lambda i: (counts[i] + 1) / nodes[i].speed)
        counts[i] += 1
    plan, start = [], 0
    for node, count in zip(nodes, counts):
        if count:
            plan.append((node, start, start + count))
            start += count
    return plan


class Coordinator(rpc.SwarmServicer):
    def __init__(self, model, token, dtype="float32", timeout=10.0, wait=60.0):
        self.model, self.token, self.dtype, self.timeout, self.wait = model, token, dtype, timeout, wait
        self.head = Head(model, dtype)
        self.tok = AutoTokenizer.from_pretrained(model)
        self.layer_bytes = layer_bytes(model, dtype)
        try:
            eos = GenerationConfig.from_pretrained(model).eos_token_id
        except OSError:
            eos = None
        self.eos = {self.tok.eos_token_id} | set(eos if isinstance(eos, list) else [eos])
        self.nodes, self.pipeline, self.dirty = [], [], False
        self.lock = threading.Lock()  # one generation at a time
        self.members = threading.Lock()  # guards self.nodes

    # --- node side ---------------------------------------------------------------------------------------------

    def Join(self, requests, context):
        first = next(requests, None)
        if first is None or first.WhichOneof("kind") != "hello" or not self._valid(first.hello.token):
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "first message must be a hello with the right token")
        node = Node(first.hello)

        def pump():  # replies from the node; when the stream ends the node is dead
            try:
                for msg in requests:
                    node.inbox.put(msg)
            except grpc.RpcError:
                pass
            node.kill()

        threading.Thread(target=pump, daemon=True).start()
        with self.members:
            self.nodes.append(node)
            self.dirty = True  # use the new node from the next request on
        log.info("node %s joined: %d MB free, %.1f GFLOP/s", node.name, node.ram_mb, node.speed)
        while (msg := node.outbox.get()) is not None:
            yield msg

    def reshard(self):
        """Place all layers on the live nodes and make them load their ranges. Returns the seconds it took."""
        t0 = time.perf_counter()
        while True:
            with self.members:
                self.nodes = [n for n in self.nodes if n.alive]
                nodes, self.dirty = list(self.nodes), False
            if not nodes:
                if time.perf_counter() - t0 > self.wait:
                    raise RuntimeError("no nodes connected")
                time.sleep(0.5)
                continue
            plan = place(nodes, self.head.n_layers, self.layer_bytes)

            def load(step):
                node, start, end = step
                if node.range != (start, end):
                    node.range = None
                    node.call(pb.CoordMsg(load=pb.Load(model=self.model, start=start, end=end, dtype=self.dtype)), 600)
                    node.range = (start, end)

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
            log.info("pipeline: %s", ", ".join(f"{n.name}[{s}:{e}]" for n, s, e in plan))
            return time.perf_counter() - t0

    def forward(self, session, ids, reset):
        h = self.head.embed(ids)
        for node, _, _ in self.pipeline:
            t0 = time.perf_counter()
            task = pb.Task(session=session, hidden=to_msg(h), reset=reset)
            reply = node.call(pb.CoordMsg(task=task), self.timeout + 0.05 * len(ids))
            try:
                out = from_msg(reply.hidden)
            except (ValueError, RuntimeError) as e:  # bad dtype, or bytes that do not fit the shape
                node.kill()
                raise NodeFailed(f"node {node.name} sent a bad tensor: {e}")
            if out.shape != h.shape:  # never trust a node's output blindly
                node.kill()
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
        if req.raw or not self.tok.chat_template:  # base models have no chat template
            ids = self.tok(req.text).input_ids
        else:
            # Qwen3 thinks by default, which spends the token budget; templates without the flag ignore it.
            ids = self.tok.apply_chat_template([{"role": "user", "content": req.text}], add_generation_prompt=True,
                                               tokenize=True, return_dict=False, enable_thinking=False)
        with self.lock:
            try:
                yield from self._generate(ids, min(req.max_tokens or 128, MAX_NEW_TOKENS), context)
            except RuntimeError as e:  # no nodes, or not enough memory across them
                context.abort(grpc.StatusCode.UNAVAILABLE, str(e))

    def _generate(self, ids, max_tokens, context):
        n_prompt, new, reset, session, text = len(ids), list(ids), True, uuid.uuid4().hex, ""
        if self.dirty or not self.pipeline or any(not n.alive for n, _, _ in self.pipeline):
            self.reshard()
        while len(ids) - n_prompt < max_tokens and context.is_active():
            t0 = time.perf_counter()
            try:
                tok = self.head.next_token(self.forward(session, new, reset))
            except NodeFailed as e:
                log.warning("%s", e)
                secs = self.reshard()
                # Replay prompt + answer so far: the new owners of the layers rebuild their KV caches.
                new, reset = list(ids), True
                yield pb.Token(event=f"{e}; re-sharded over {len(self.pipeline)} nodes in {secs:.1f} s")
                continue
            ids.append(tok)
            new, reset = [tok], False
            if tok in self.eos:
                break
            full = self.tok.decode(ids[n_prompt:], skip_special_tokens=True)
            yield pb.Token(id=tok, text=full[len(text):], ms=(time.perf_counter() - t0) * 1000)
            text = full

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
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--port", type=int, default=50051)
    p.add_argument("--token", default=os.environ.get("SWARM_TOKEN"), required="SWARM_TOKEN" not in os.environ,
                   help="shared secret for nodes and clients (default: $SWARM_TOKEN, which keeps it out of `ps`)")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--timeout", type=float, default=10.0, help="seconds before a silent node is declared dead")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    server, port = serve(Coordinator(args.model, args.token, args.dtype, args.timeout), args.port)
    log.info("listening on port %d", port)
    server.wait_for_termination()


if __name__ == "__main__":
    main()
