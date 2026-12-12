"""Tensor (de)serialisation and gRPC channel options shared by the coordinator and the nodes."""
import torch

from swarm import swarm_pb2 as pb
from swarm.model import DTYPES

OPTIONS = [
    ("grpc.max_send_message_length", 256 << 20),
    ("grpc.max_receive_message_length", 256 << 20),
    # Ping idle connections so a laptop that vanishes from Wi-Fi is noticed within ~15 s, not minutes.
    ("grpc.keepalive_time_ms", 10_000),
    ("grpc.keepalive_timeout_ms", 5_000),
    ("grpc.keepalive_permit_without_calls", 1),
    ("grpc.http2.max_pings_without_data", 0),
    ("grpc.http2.min_ping_interval_without_data_ms", 5_000),
]


def to_msg(t):
    t = t.contiguous()
    return pb.Tensor(data=t.view(torch.uint8).numpy().tobytes(), shape=list(t.shape), dtype=str(t.dtype)[6:])


def from_msg(m):
    if m.dtype not in DTYPES:  # data from the network: accept only plain float tensors
        raise ValueError(f"unsupported tensor dtype {m.dtype!r}")
    return torch.frombuffer(bytearray(m.data), dtype=torch.uint8).view(DTYPES[m.dtype]).reshape(tuple(m.shape))
