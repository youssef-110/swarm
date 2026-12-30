<img src="docs/logo/swarm-mark.svg" width="72" alt="">

# Swarm

Run a language model that is too big for one machine by splitting its layers across many machines: cloud servers and ordinary laptops. If a machine disappears in the middle of an answer, Swarm moves its layers to the machines that are left and the answer keeps streaming, word for word the same as if nothing had happened.

Swarm applies pipeline parallelism, the technique AI labs use inside supercomputers, to the setting of grid or volunteer computing: mixed hardware, ordinary networks, and machines that come and go. Read [docs/BRIEF.md](docs/BRIEF.md) for the full design.

```
   client ──prompt──▶ COORDINATOR (EC2): tokenizer, embedding, LM head, placement, failure recovery
                          │ one gRPC stream per node, opened by the node (works behind NAT / Wi-Fi)
           ┌──────────────┼──────────────┐
      NODE laptop-1   NODE ec2-a     NODE laptop-2
      layers 0-9      layers 10-17   layers 18-23
```

## How it works

1. **Nodes dial in.** A node opens one long-lived bidirectional gRPC stream to the coordinator and receives its work over it, so laptops on university Wi-Fi need no open ports.
2. **Placement.** Each node reports its free RAM and a measured speed (GFLOP/s). The coordinator splits the layers into contiguous ranges in proportion to speed and never gives a node more layers than fit in its memory ([`place()`](swarm/coordinator.py)).
3. **Each node loads only its layers.** It reads only its own tensors and downloads only the safetensors files that hold them ([`Shard`](swarm/model.py)).
4. **Generation.** For each token the coordinator embeds it, sends the hidden state (4 KB per token for Qwen3-0.6B) through the nodes in order, and applies the LM head to pick the next token. Every node keeps a KV cache for its own layers, so only the newest token travels the pipeline.
5. **Failure recovery.** A node is declared dead when its stream breaks or it does not answer within the timeout. The coordinator re-plans the layers over the surviving nodes, has them load the new ranges in parallel, replays the prompt and the answer so far to rebuild the KV caches, and carries on. Decoding is greedy, so the final answer is identical to an uninterrupted run; the tests check exactly that.
6. **Safety.** Nodes and clients must present a shared token, and requests are capped (20,000 prompt characters, 1,024 new tokens). Tensors travel as raw bytes plus shape and dtype, never as pickles, and the coordinator checks every tensor it gets back.

## The demo

```bash
./start.command            # Mac: or double-click it; it installs what is missing
python -m swarm.demo       # any system, after the quick start below
```

This starts a coordinator and three nodes on your machine and opens the web UI. The UI shows the model as 28 blocks and which machine holds which, live: ask a question, watch a word travel in slow motion, unplug a machine in the middle of an answer. It draws what the coordinator really does, so requests from the command line show up as well. [docs/PRESENTING.md](docs/PRESENTING.md) has a script for a talk.

To add the UI to a coordinator you start yourself, pass `--ui-port 8080`. The page only answers on the coordinator's own machine; for EC2, tunnel it with `ssh -L 8080:localhost:8080 <host>`.

## Quick start on one machine

```bash
git clone https://github.com/youssef-110/swarm.git && cd swarm
python -m venv .venv
.venv/Scripts/activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Pick a shared secret and set it in every terminal you use: `export SWARM_TOKEN=...` (bash) or `$env:SWARM_TOKEN="..."` (PowerShell). Nodes and clients must present it; an environment variable keeps it out of the process list. Then, in three terminals:

```bash
python -m swarm.coordinator --model Qwen/Qwen3-0.6B
python -m swarm.node --coordinator localhost:50051 --name a --threads 2
python -m swarm.node --coordinator localhost:50051 --name b --threads 2
```

Then ask a question and look at the cluster:

```bash
python -m swarm.client "What is pipeline parallelism?"
python -m swarm.client --status
```

Stop one node with Ctrl+C while an answer is streaming: the client prints a re-shard notice and the answer continues.

The model (about 1.5 GB) downloads on first use. The coordinator and two nodes together need about 4 GB of RAM in float32. `--dtype bfloat16` halves that, but then the answer after a failure is not always identical: with Qwen3-1.7B in bfloat16, 3 of 5 test answers changed, while Qwen3-0.6B in float32 kept 5 of 5 (one Mac, 30 December 2026).

## Running across machines (AWS + laptops)

1. **Security group** for the coordinator: allow inbound TCP 50051 from the IPs of your nodes and TCP 22 from your own IP. Nodes need no inbound rules.
2. **Instances:** Ubuntu 24.04. A `t3.medium` is enough for the coordinator with Qwen3-0.6B; give EC2 nodes at least 4 GB of RAM.
3. **Setup** on each instance: `curl -fsSLO https://raw.githubusercontent.com/youssef-110/swarm/main/deploy/ec2-setup.sh && REPO=https://github.com/youssef-110/swarm.git bash ec2-setup.sh` installs everything and pre-downloads the model.
4. **Start** the coordinator on one instance and a node on every other machine, pointing `--coordinator` at the coordinator's public IP.
5. **Cost:** stop the instances when you are done and set an AWS Budget alert.

Killing a node process is detected at once. A machine that silently drops off the network (Wi-Fi off, lid closed) is detected by the task timeout (`--timeout`, default 10 s) or by gRPC keepalive pings (about 15 s when idle).

## Benchmarks

`scripts/bench.py` measures time to first token, tokens per second, and recovery time, and appends a row per run to `results.csv`.

```bash
# against a running cluster: repeat with 1, 2, 3, ... nodes connected
python scripts/bench.py --coordinator <ip>:50051 --runs 3
# self-contained on one machine, killing one node after 10 tokens of the first run
python scripts/bench.py --local 3 --kill-after 10
```

`reshard_s` is how long re-planning and reloading took; `recovery_gap_s` is the silence the user saw between the last token before the failure and the first one after it.

## Tests

```bash
pytest -q
```

The tests build a tiny randomly initialised Qwen2 model locally, so they need no download and little memory. They check that:

- the split model produces exactly the same tokens as the whole model;
- a cluster of real gRPC nodes produces the same tokens as one machine;
- killing a node in the middle of an answer still produces the same tokens, after one re-shard;
- a node that joins later is used from the next request on;
- placement follows speed and respects RAM;
- a node with the wrong token is refused;
- the UI follows an answer through a failure, and refuses requests from other websites.

## Layout

| Path | What it does |
|---|---|
| `swarm/model.py` | Loads a layer range (`Shard`) or the embedding and LM head (`Head`) from a Hugging Face checkpoint |
| `swarm/coordinator.py` | Node tracking, placement, generation loop, failure recovery |
| `swarm/node.py` | Node worker: dials in, loads layers, runs them |
| `swarm/ui/` | Web UI: a small standard-library HTTP server and one page |
| `swarm/demo.py` | Starts coordinator, local nodes and UI with one command |
| `swarm/client.py` | Command-line client |
| `swarm/swarm.proto` | gRPC protocol (regenerate stubs with `python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. swarm/swarm.proto`) |
| `scripts/bench.py` | Benchmarks |
| `deploy/ec2-setup.sh` | EC2 instance setup |

## Limitations

- The coordinator is a single point of failure.
- One request at a time; no batching across users.
- For a single request, the fastest placement would use as few, fast nodes as possible. Swarm balances stage times instead, which pays off once requests are pipelined (future work) and is what lets every node take part.
- `--even` ignores speed, so a slow laptop can hold up the others; it is meant for demos.
- After a re-shard a node reloads its whole new range, even layers it already had.
- No TLS: the token and the hidden states cross the network unencrypted. Restrict the security group to known IPs, or run over a VPN.
- The UI has no login. It only answers on the coordinator's own machine, but anyone logged in to that machine can use it and copy the join command with the token.
- A node loads whatever model the coordinator names. Only safetensors weights are read and no remote code runs, but only connect nodes to a coordinator you trust.

## Related work

- Borzunov et al., *Petals: Collaborative Inference and Fine-tuning of Large Models* (2022).
- exo: running models across home devices.

Swarm differs by mixing cloud and laptop nodes under one coordinator, placing layers by measured speed and memory, re-sharding live with an identical answer, and measuring recovery time.
