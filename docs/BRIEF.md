# Swarm: project brief

## What it is

Swarm runs a large language model that is too big for one machine by splitting the model's layers across several machines: AWS EC2 instances plus ordinary laptops. Each machine holds only a slice of the layers. To produce one token, the data passes through every slice in order (pipeline parallelism). This is the same technique AI labs use inside supercomputers, applied here to cheap, mixed and unreliable machines, like grid or volunteer computing (Folding@home). Because laptops can leave at any time, the central problem is fault tolerance: when a machine disappears, Swarm moves its layers to the remaining machines and keeps answering.

Course: SE Cloud and Distributed Systems, UE Germany Potsdam, WiSe26.

## Architecture

```
                 prompt / tokens (gRPC)
   client  <------------------------------>  COORDINATOR (EC2)
                                              - tokenizer, embedding, final norm, LM head
                                              - tracks nodes (RAM, measured speed)
                                              - assigns layer ranges, detects failures, re-shards
                                              - runs the generation loop
                         one long-lived gRPC stream per node,
                         opened BY the node (works behind Wi-Fi / NAT)
                 +--------------------+--------------------+
                 |                    |                    |
            NODE A (laptop)     NODE B (EC2)         NODE C (laptop)
            layers 0-9          layers 10-17         layers 18-23
```

For every token: the coordinator embeds it, sends the hidden state (about 3.5 KB per token for Qwen2.5-0.5B) to node A, then B, then C, applies the LM head to the result, and picks the next token. Each node keeps a KV cache for its own layers, so only the newest token travels the pipeline.

## Key design decisions

1. **Nodes dial out to the coordinator.** University Wi-Fi blocks incoming connections to laptops. Each node opens one bidirectional gRPC stream to the coordinator and receives its work over it. No port forwarding or VPN is needed.
2. **Each node loads only its own layers.** A node reads only the weight tensors (and downloads only the safetensors files) for its layer range.
3. **Capacity-aware placement.** Each node reports its free RAM and a measured speed score when it joins. The coordinator gives faster nodes more layers and never more than fits in a node's memory.
4. **Fault tolerance with live re-sharding.** A node is declared dead when its stream breaks or a request times out. The coordinator re-plans the layers over the surviving nodes, tells them to load the new ranges, replays the tokens generated so far to rebuild the KV caches, and continues. Decoding is greedy, so the final answer is identical to a run without failures. The tests check exactly that.
5. **Safe wire format.** Tensors travel as raw bytes plus shape and dtype, never as pickles, so a malicious node cannot run code on the coordinator. Nodes and clients must present a shared token, and request sizes are capped.

## Build order

1. Layer-shard loader and a correctness test: the split model must produce the same output as the whole model. The test uses a tiny randomly initialised model created locally, so no download is needed.
2. gRPC protocol, coordinator, node worker, client CLI.
3. End-to-end test on one machine: coordinator and two nodes as separate processes.
4. Failure test: kill a node during generation, check the output is unchanged, and measure recovery time.
5. Benchmark script: tokens per second and latency against node count, plus recovery time, saved as CSV.
6. Real model (Qwen2.5-0.5B-Instruct), then AWS deployment (EC2 coordinator and EC2 nodes plus laptops), then a bigger model.
7. Presentation demo: close a laptop during generation while the answer keeps streaming.

## Related work (cite in the presentation)

- **Petals** (BigScience, 2022): collaborative inference of large models over the internet.
- **exo**: runs models across home devices.

Swarm differs by mixing cloud and laptop nodes under one coordinator, by placing layers according to measured speed and RAM, by live re-sharding with a provably identical output, and by its benchmarks of recovery time.

## Limits (known and accepted)

- The coordinator is a single point of failure. Making it redundant is future work.
- CPU nodes are slow: about 1 to 5 tokens per second. The project is about distribution and fault tolerance, not speed.
- One request at a time (no batching across users).
- No TLS on the wire yet: run it inside an AWS security group restricted to known IPs, or over a VPN.
