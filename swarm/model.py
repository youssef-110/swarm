"""Load slices of a Hugging Face decoder-only model (Qwen2, Llama, Mistral, ...).

A Shard holds a contiguous range of transformer layers and is one pipeline stage.
The Head holds the parts around the layers (embedding, final norm, LM head) and lives on the coordinator.
Only the tensors a slice needs are read from disk, and only the safetensors files that hold them are downloaded.
"""
import json
import os
import re

import torch
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from huggingface_hub.errors import EntryNotFoundError
from safetensors import safe_open
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, DynamicCache

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
_LAYER = re.compile(r"^model\.layers\.(\d+)\.")


def _layer_of(key):
    m = _LAYER.match(key)
    return int(m.group(1)) if m else None


def _cached(model_id, name):
    """Path of a file that is already on disk, else None. Never touches the network."""
    path = os.path.join(model_id, name) if os.path.isdir(model_id) else try_to_load_from_cache(model_id, name)
    return path if isinstance(path, str) and os.path.exists(path) else None


def _path(model_id, name):
    """Disk first: asking the hub for updates would stall every re-shard when the internet is slow or gone."""
    if path := _cached(model_id, name):
        return path
    if os.path.isdir(model_id):
        raise FileNotFoundError(f"{model_id} has no {name}")
    return hf_hub_download(model_id, name)


def from_disk_first(cls, model_id):
    """cls.from_pretrained, using the network only if the files are not on disk yet."""
    try:
        return cls.from_pretrained(model_id, local_files_only=True)
    except (OSError, ValueError):
        return cls.from_pretrained(model_id)


def load_tensors(model_id, want):
    """Return {name: tensor} for every checkpoint tensor whose name passes `want`."""
    files = ["model.safetensors"]  # small models ship a single file, bigger ones an index of several
    if not _cached(model_id, files[0]):
        try:
            with open(_path(model_id, "model.safetensors.index.json")) as f:
                weight_map = json.load(f)["weight_map"]
            files = sorted({file for key, file in weight_map.items() if want(key)})
        except (FileNotFoundError, EntryNotFoundError):
            pass
    out = {}
    for file in files:
        with safe_open(_path(model_id, file), "pt") as sf:
            out.update({k: sf.get_tensor(k) for k in sf.keys() if want(k)})
    return out


def _config(model_id, n_layers, start=0):
    cfg = from_disk_first(AutoConfig, model_id)
    total = cfg.num_hidden_layers
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[start:start + n_layers]
    cfg.num_hidden_layers = n_layers
    return cfg, total


def layer_bytes(model_id, dtype):
    """Memory needed for one transformer layer, computed from the config without loading weights."""
    cfg, _ = _config(model_id, 1)
    with torch.device("meta"):
        layer = AutoModel.from_config(cfg).layers[0]
    return sum(p.numel() for p in layer.parameters()) * DTYPES[dtype].itemsize


class Shard:
    """Transformer layers [start, end) of a model, run as one pipeline stage with its own KV cache."""

    def __init__(self, model_id, start, end, dtype="float32"):
        cfg, total = _config(model_id, end - start, start)
        if not 0 <= start < end <= total:
            raise ValueError(f"bad layer range [{start}, {end}) for a {total}-layer model")
        self.start, self.end, self.dtype = start, end, dtype
        with torch.device("meta"):  # build the skeleton without allocating memory
            model = AutoModel.from_config(cfg)
        mine = lambda k: (i := _layer_of(k)) is not None and start <= i < end  # noqa: E731
        # Global layer i becomes local layer i - start, so the KV cache only has slots for our layers.
        weights = {
            f"layers.{_layer_of(k) - start}.{k.split('.', 3)[3]}": v.to(DTYPES[dtype])
            for k, v in load_tensors(model_id, mine).items()
        }
        model.load_state_dict(weights, strict=False, assign=True)
        if any(p.is_meta for p in model.layers.parameters()):
            raise ValueError(f"checkpoint is missing weights for layers [{start}, {end})")
        model.norm = torch.nn.Identity()  # the final norm runs on the coordinator
        model.rotary_emb = type(model.rotary_emb)(config=cfg)  # was built on meta; rebuild for real
        self.model = model.eval()
        self.session, self.cache = None, None

    @torch.inference_mode()
    def forward(self, session, hidden, reset=False):
        # shortcut: one KV cache (one request at a time); keep a dict of caches to serve concurrent requests.
        if reset or session != self.session:
            self.session, self.cache = session, DynamicCache(config=self.model.config)
        return self.model(inputs_embeds=hidden, cache=self.cache, use_cache=True).last_hidden_state


class Head:
    """Embedding, final norm and LM head: the parts of the model that run on the coordinator."""

    def __init__(self, model_id, dtype="float32"):
        cfg, self.n_layers = _config(model_id, 0)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg)
        weights = {k: v.to(DTYPES[dtype]) for k, v in load_tensors(model_id, lambda k: _layer_of(k) is None).items()}
        model.load_state_dict(weights, strict=False, assign=True)
        if model.lm_head.weight.is_meta:  # tied embeddings: the LM head reuses the embedding matrix
            model.lm_head.weight = model.model.embed_tokens.weight
        self.embed_tokens, self.norm, self.lm_head = model.model.embed_tokens, model.model.norm, model.lm_head
        if any(p.is_meta for m in (self.embed_tokens, self.norm, self.lm_head) for p in m.parameters()):
            raise ValueError("checkpoint is missing embedding, norm or LM head weights")

    @torch.inference_mode()
    def embed(self, ids):
        return self.embed_tokens(torch.tensor([ids]))

    @torch.inference_mode()
    def next_token(self, hidden):
        """Greedy decoding: deterministic, so a replay after a failure reproduces the same text."""
        return int(self.lm_head(self.norm(hidden[:, -1])).argmax(-1))
