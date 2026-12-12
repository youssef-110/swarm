"""Ask the swarm a question, or show which node holds which layers. The token comes from $SWARM_TOKEN or --token.

    python -m swarm.client --coordinator 1.2.3.4:50051 "Explain pipeline parallelism"
    python -m swarm.client --coordinator 1.2.3.4:50051 --status
"""
import argparse
import os
import sys
import time

import grpc

from swarm import swarm_pb2 as pb
from swarm import swarm_pb2_grpc as rpc
from swarm.wire import OPTIONS


def ask(stub, token, text, max_tokens=128, raw=False, out=sys.stdout):
    """Stream the answer to `out`; return (token ids, events, seconds to first token, total seconds)."""
    ids, events, first, t0 = [], [], None, time.perf_counter()
    for tok in stub.Generate(pb.Prompt(text=text, max_tokens=max_tokens, raw=raw), metadata=[("token", token)]):
        if tok.event:
            events.append(tok.event)
            print(f"\n[{tok.event}]", file=sys.stderr, flush=True)
            continue
        first = first or time.perf_counter() - t0
        ids.append(tok.id)
        print(tok.text, end="", file=out, flush=True)
    return ids, events, first, time.perf_counter() - t0


def main():
    p = argparse.ArgumentParser(description="Swarm client")
    p.add_argument("prompt", nargs="?")
    p.add_argument("--coordinator", default="localhost:50051")
    p.add_argument("--token", default=os.environ.get("SWARM_TOKEN"), required="SWARM_TOKEN" not in os.environ)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--status", action="store_true")
    args = p.parse_args()
    stub = rpc.SwarmStub(grpc.insecure_channel(args.coordinator, options=OPTIONS))
    if args.status or not args.prompt:
        s = stub.Status(pb.Empty(), metadata=[("token", args.token)])
        print(f"{s.model}: {s.layers} layers")
        for n in s.nodes:
            layers = f"[{n.start:>2}, {n.end:>2})" if n.start >= 0 else "idle    "
            print(f"  {n.name:<16} {layers}  {n.speed:6.1f} GFLOP/s  {n.free_ram_mb:>6} MB  last {n.last_ms:6.1f} ms")
        return
    ids, events, first, total = ask(stub, args.token, args.prompt, args.max_tokens)
    rate = (len(ids) - 1) / (total - first) if len(ids) > 1 else 0
    print(f"\n\n{len(ids)} tokens, first after {first or 0:.2f} s, {rate:.2f} tokens/s, {len(events)} failures",
          file=sys.stderr)


if __name__ == "__main__":
    main()
