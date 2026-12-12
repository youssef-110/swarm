"""End-to-end tests: a real gRPC coordinator and node workers in one process, on the tiny local model."""
import threading
import time
from types import SimpleNamespace

import grpc
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from swarm import swarm_pb2 as pb
from swarm import swarm_pb2_grpc as rpc
from swarm.coordinator import Coordinator, place, serve
from swarm.node import Worker

PROMPT = "hello swarm"
AUTH = [("token", "secret")]


def node(name, ram_mb, speed):
    return SimpleNamespace(name=name, ram_mb=ram_mb, speed=speed)


def test_place_is_proportional_to_speed():
    plan = place([node("a", 10_000, 1.0), node("b", 10_000, 2.0), node("c", 10_000, 1.0)], 24, 2**20)
    assert [(n.name, s, e) for n, s, e in plan] == [("a", 0, 6), ("b", 6, 18), ("c", 18, 24)]


def test_place_respects_ram():
    # "fast" is 10x faster but only has room for 2 layers (0.7 * 3 MB / 1 MB per layer)
    plan = place([node("fast", 3, 10.0), node("slow", 100, 1.0)], 8, 2**20)
    assert [(n.name, e - s) for n, s, e in plan] == [("fast", 2), ("slow", 6)]
    with pytest.raises(RuntimeError, match="not enough memory"):
        place([node("a", 3, 1.0)], 8, 2**20)


@pytest.fixture(scope="module")
def reference(tiny_model):
    """What the whole model generates on one machine."""
    model = AutoModelForCausalLM.from_pretrained(tiny_model).eval()
    tok = AutoTokenizer.from_pretrained(tiny_model)
    ids = tok(PROMPT).input_ids
    out = model.generate(torch.tensor([ids]), max_new_tokens=20, do_sample=False, pad_token_id=0)[0, len(ids):].tolist()
    return [t for t in out if t != tok.eos_token_id]


@pytest.fixture
def cluster(tiny_model):
    coord = Coordinator(tiny_model, "secret", timeout=5, wait=10)
    server, port = serve(coord, 0)
    workers = []

    def add(n):
        for _ in range(n):
            w = Worker(f"localhost:{port}", "secret", name=f"node{len(workers)}")
            threading.Thread(target=w.run, daemon=True).start()
            workers.append(w)
        deadline = time.time() + 30
        while sum(n.alive for n in coord.nodes) < len(workers):
            assert time.time() < deadline, "nodes did not join"
            time.sleep(0.1)

    yield SimpleNamespace(coord=coord, add=add, workers=workers, port=port,
                          stub=rpc.SwarmStub(grpc.insecure_channel(f"localhost:{port}")))
    for w in workers:
        w.stop()
    server.stop(0)


def generate(stub, on_token=lambda ids: None):
    ids, events = [], []
    for tok in stub.Generate(pb.Prompt(text=PROMPT, max_tokens=20, raw=True), metadata=AUTH):
        if tok.event:
            events.append(tok.event)
        else:
            ids.append(tok.id)
            on_token(ids)
    return ids, events


def test_swarm_matches_single_machine(cluster, reference):
    cluster.add(2)
    ids, events = generate(cluster.stub)
    assert ids == reference and not events
    (a, b), (c, d) = sorted((n.start, n.end) for n in cluster.stub.Status(pb.Empty(), metadata=AUTH).nodes)
    assert a == 0 and b == c and d == 6  # both nodes hold layers and together cover all 6


def test_node_failure_mid_answer_gives_same_answer(cluster, reference):
    assert len(reference) >= 8, "pick a prompt with a longer answer"
    cluster.add(3)

    def kill_middle_node(ids):
        if len(ids) == 4:
            victim = cluster.coord.pipeline[1][0].name
            next(w for w in cluster.workers if w.name == victim).stop()

    ids, events = generate(cluster.stub, kill_middle_node)
    assert ids == reference
    assert len(events) == 1 and "re-sharded over 2 nodes" in events[0]


def test_new_node_is_used_on_next_request(cluster, reference):
    cluster.add(1)
    assert generate(cluster.stub)[0] == reference
    cluster.add(1)
    assert generate(cluster.stub)[0] == reference
    assert len(cluster.coord.pipeline) == 2


def test_wrong_token_is_refused(cluster):
    stub = rpc.SwarmStub(grpc.insecure_channel(f"localhost:{cluster.port}"))
    hello = pb.NodeMsg(hello=pb.Hello(name="intruder", token="wrong", free_ram_mb=1000, speed=1))
    with pytest.raises(grpc.RpcError) as e:
        next(stub.Join(iter([hello])))
    assert e.value.code() == grpc.StatusCode.PERMISSION_DENIED
    for call in (lambda: next(stub.Generate(pb.Prompt(text="hi"))), lambda: stub.Status(pb.Empty())):
        with pytest.raises(grpc.RpcError) as e:
            call()
        assert e.value.code() == grpc.StatusCode.PERMISSION_DENIED


def test_oversized_prompt_is_refused(cluster):
    with pytest.raises(grpc.RpcError) as e:
        next(cluster.stub.Generate(pb.Prompt(text="x" * 20_001), metadata=AUTH))
    assert e.value.code() == grpc.StatusCode.INVALID_ARGUMENT
