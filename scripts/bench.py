"""Measure the swarm: time to first token, tokens per second, and recovery time after a node failure.

Against a running cluster (e.g. on AWS):
    python scripts/bench.py --coordinator HOST:50051 --runs 3
On one machine, starting its own coordinator and N node processes:
    python scripts/bench.py --local 3 --model Qwen/Qwen2.5-0.5B-Instruct --kill-after 10
Each run appends one row to results.csv.
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import time
from datetime import datetime

import grpc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swarm import swarm_pb2 as pb  # noqa: E402
from swarm import swarm_pb2_grpc as rpc  # noqa: E402
from swarm.wire import OPTIONS  # noqa: E402

PROMPT = "Explain in three sentences why splitting a neural network across computers is hard."


def wait_for(stub, n_nodes, token, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if len(stub.Status(pb.Empty(), timeout=2, metadata=[("token", token)]).nodes) >= n_nodes:
                return
        except grpc.RpcError:
            pass
        time.sleep(0.5)
    raise SystemExit(f"timed out waiting for {n_nodes} nodes")


def run_once(stub, args, kill=None):
    """One generation. Returns a dict of measurements. `kill` is called once after `--kill-after` tokens."""
    t0, stamps, events = time.perf_counter(), [], []
    for tok in stub.Generate(pb.Prompt(text=args.prompt, max_tokens=args.max_tokens), metadata=[("token", args.token)]):
        if tok.event:
            events.append((len(stamps), tok.event))
            continue
        stamps.append(time.perf_counter() - t0)
        if kill and len(stamps) == args.kill_after:
            kill()
    row = {"tokens": len(stamps), "ttft_s": round(stamps[0], 3) if stamps else None,
           "tokens_per_s": round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 3) if len(stamps) > 1 else None,
           "failures": len(events), "reshard_s": None, "recovery_gap_s": None}
    if events:
        at, text = events[0]
        row["reshard_s"] = float(m.group(1)) if (m := re.search(r"in ([\d.]+) s", text)) else None
        if 0 < at < len(stamps):  # silence between the last token before the failure and the first one after it
            row["recovery_gap_s"] = round(stamps[at] - stamps[at - 1], 3)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coordinator", default="localhost:50051")
    p.add_argument("--local", type=int, metavar="N", help="start a coordinator and N nodes on this machine")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="model for --local")
    p.add_argument("--token", default=os.environ.get("SWARM_TOKEN", "bench"), help="shared secret (default: $SWARM_TOKEN)")
    p.add_argument("--threads", type=int, default=2, help="CPU threads per local node")
    p.add_argument("--kill-after", type=int, metavar="K", help="with --local: kill one node after K tokens of run 1")
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--csv", default="results.csv")
    args = p.parse_args()

    procs = []
    try:
        if args.local:
            py, port, env = sys.executable, 50051, {**os.environ, "SWARM_TOKEN": args.token}
            args.coordinator = f"localhost:{port}"
            procs.append(subprocess.Popen([py, "-m", "swarm.coordinator", "--model", args.model, "--port", str(port)], env=env))
            procs += [subprocess.Popen([py, "-m", "swarm.node", "--coordinator", args.coordinator,
                                        "--name", f"local{i}", "--threads", str(args.threads)], env=env)
                      for i in range(args.local)]
        stub = rpc.SwarmStub(grpc.insecure_channel(args.coordinator, options=OPTIONS))
        wait_for(stub, args.local or 1, args.token)

        def kill():
            print(f"\n>>> killing node process {procs[2].pid}", flush=True)
            procs[2].kill()

        new_file = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="") as f:
            for i in range(args.runs):
                row = run_once(stub, args, kill if (args.local and args.local > 1 and args.kill_after and i == 0) else None)
                status = stub.Status(pb.Empty(), metadata=[("token", args.token)])
                row = {"time": datetime.now().isoformat(timespec="seconds"), "model": status.model,
                       "nodes": sum(n.start >= 0 for n in status.nodes), "max_tokens": args.max_tokens, **row}
                writer = csv.DictWriter(f, fieldnames=list(row))
                if new_file:
                    writer.writeheader()
                    new_file = False
                writer.writerow(row)
                print(row, flush=True)
    finally:
        for proc in procs:
            proc.kill()


if __name__ == "__main__":
    main()
