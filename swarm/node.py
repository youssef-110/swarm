"""Node worker: dial the coordinator, load the layers it assigns, run them on request.

    SWARM_TOKEN=secret python -m swarm.node --coordinator 1.2.3.4:50051 --name laptop-1
"""
import argparse
import gc
import logging
import os
import queue
import socket
import threading
import time

import grpc
import psutil
import torch

from swarm import swarm_pb2 as pb
from swarm import swarm_pb2_grpc as rpc
from swarm.model import Shard
from swarm.wire import OPTIONS, from_msg, to_msg

log = logging.getLogger("node")


def measure_speed(seconds=0.5):
    """Matrix-multiply throughput in GFLOP/s with the configured thread count; used to size this node's share."""
    a = torch.randn(512, 512)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        a @ a
        n += 1
    return 2 * 512**3 * n / (time.perf_counter() - t0) / 1e9


class Worker:
    def __init__(self, coordinator, token, name=None, max_ram_mb=None):
        self.coordinator, self.token = coordinator, token
        self.name = name or socket.gethostname()
        self.max_ram_mb = max_ram_mb
        self.shard, self.stopped, self.channel = None, threading.Event(), None

    def hello(self):
        ram = psutil.virtual_memory().available // 2**20
        return pb.NodeMsg(hello=pb.Hello(name=self.name, token=self.token, speed=measure_speed(),
                                         free_ram_mb=min(ram, self.max_ram_mb or ram)))

    def handle(self, msg):
        if msg.WhichOneof("kind") == "load":
            load = msg.load
            self.shard = None
            gc.collect()  # free the old layers before loading new ones
            t0 = time.perf_counter()
            self.shard = Shard(load.model, load.start, load.end, load.dtype)
            log.info("loaded layers [%d, %d) in %.1f s", load.start, load.end, time.perf_counter() - t0)
            return pb.NodeMsg(loaded=True)
        task = msg.task
        return pb.NodeMsg(hidden=to_msg(self.shard.forward(task.session, from_msg(task.hidden), task.reset)))

    def run(self):
        """Stay connected: if the link drops, reconnect and rejoin (the coordinator treats it as a new node)."""
        while not self.stopped.is_set():
            self.channel = grpc.insecure_channel(self.coordinator, options=OPTIONS)
            outbox = queue.Queue()
            outbox.put(self.hello())
            try:
                for msg in rpc.SwarmStub(self.channel).Join(iter(outbox.get, None)):
                    try:
                        outbox.put(self.handle(msg))
                    except Exception as e:  # report and let the coordinator re-plan without us
                        log.exception("task failed")
                        outbox.put(pb.NodeMsg(error=repr(e)))
            except grpc.RpcError as e:
                if e.code() == grpc.StatusCode.PERMISSION_DENIED:
                    raise SystemExit(f"coordinator refused us: {e.details()}")
                log.warning("connection lost (%s); retrying", e.code().name)
            finally:
                outbox.put(None)
                self.channel.close()
            self.stopped.wait(2)

    def stop(self):
        """Disconnect abruptly, as if the laptop were closed."""
        self.stopped.set()
        if self.channel:
            self.channel.close()


def main():
    p = argparse.ArgumentParser(description="Swarm node")
    p.add_argument("--coordinator", required=True, help="host:port of the coordinator")
    p.add_argument("--token", default=os.environ.get("SWARM_TOKEN"), required="SWARM_TOKEN" not in os.environ,
                   help="shared secret (default: $SWARM_TOKEN)")
    p.add_argument("--name", help="defaults to the hostname")
    p.add_argument("--threads", type=int, default=max(1, (torch.get_num_threads() + 1) // 2),
                   help="CPU threads to use (default: half the cores, so the machine stays usable)")
    p.add_argument("--max-ram-mb", type=int, help="offer at most this much RAM for layers")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    torch.set_num_threads(args.threads)
    Worker(args.coordinator, args.token, args.name, args.max_ram_mb).run()


if __name__ == "__main__":
    main()
