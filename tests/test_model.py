import torch
from transformers import AutoModelForCausalLM

from swarm.model import Head, Shard, layer_bytes


def test_split_model_matches_whole_model(tiny_model):
    """Head + 3 shards, decoding token by token with KV caches, must equal the whole model's greedy output."""
    whole = AutoModelForCausalLM.from_pretrained(tiny_model).eval()
    prompt = [5, 17, 42, 99, 3]
    expected = whole.generate(torch.tensor([prompt]), max_new_tokens=12, do_sample=False,
                              eos_token_id=None, pad_token_id=0)[0, len(prompt):].tolist()

    head = Head(tiny_model)
    shards = [Shard(tiny_model, 0, 2), Shard(tiny_model, 2, 5), Shard(tiny_model, 5, 6)]
    ids, new, got = list(prompt), list(prompt), []
    for step in range(12):
        h = head.embed(new)
        for s in shards:
            h = s.forward("s1", h, reset=step == 0)
        tok = head.next_token(h)
        got.append(tok)
        ids.append(tok)
        new = [tok]
    assert got == expected

    # Replaying the whole sequence into fresh caches (what happens after a failure) gives the same next token.
    h = head.embed(ids[:-1])
    for s in shards:
        h = s.forward("s2", h, reset=True)
    assert head.next_token(h) == got[-1]


def test_shard_loads_only_its_layers(tiny_model):
    shard = Shard(tiny_model, 2, 4)
    assert len(shard.model.layers) == 2
    loaded = sum(p.numel() for p in shard.model.layers.parameters())
    assert loaded * 4 == 2 * layer_bytes(tiny_model, "float32")
