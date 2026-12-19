"""Pinned model reads and streaming weight access inside an authorized workload."""

import json
from pathlib import Path
import shutil


def require_cache_headroom(cache_dir=None, *, minimum_free_bytes=120_000_000_000):
    """Check the actual HF cache filesystem before Stage0A downloads any shard."""
    if cache_dir is None:
        from huggingface_hub.constants import HF_HUB_CACHE
        cache_dir = HF_HUB_CACHE
    cache = Path(cache_dir).expanduser().resolve()
    existing = cache
    while not existing.exists():
        existing = existing.parent
    available = shutil.disk_usage(existing).free
    if available < minimum_free_bytes:
        raise RuntimeError("Stage0A HF cache requires at least 120 GB free before model downloads")
    return {"available_bytes": available, "required_bytes": minimum_free_bytes,
            "cache_directory": str(cache), "measured_existing_parent": str(existing),
            "checked_before_model_downloads": True, "passed": True}


class TensorRepository:
    def __init__(self, model_pin, *, cache_dir=None):
        from huggingface_hub import hf_hub_download
        self.download = hf_hub_download
        self.repo, self.revision = model_pin["repo"], model_pin["revision"]
        self.cache_dir = cache_dir
        index = self.download(self.repo, "model.safetensors.index.json",
                              revision=self.revision, cache_dir=cache_dir)
        self.index = json.loads(Path(index).read_text())["weight_map"]
        self.shards = {}

    def __call__(self, key):
        from safetensors import safe_open
        if key not in self.index:
            raise ValueError("Pinned base is missing a parameter")
        shard = self.index[key]
        if shard not in self.shards:
            self.shards[shard] = self.download(self.repo, shard, revision=self.revision, cache_dir=self.cache_dir)
        with safe_open(self.shards[shard], framework="pt", device="cpu") as source:
            return source.get_tensor(key)


def audit_base_mirror(aligned, target, *, atol=1e-5, device="cuda"):
    import math
    import torch
    if set(aligned.index) != set(target.index):
        raise RuntimeError("Official aligned and target base parameter names differ")
    maximum, count = 0.0, 0
    for key in sorted(aligned.index):
        a, b = aligned(key), target(key)
        if a.shape != b.shape:
            raise RuntimeError("Official aligned and target base shapes differ")
        # Chunk the largest embeddings rather than creating a full fp32 copy.
        a, b = a.reshape(-1), b.reshape(-1)
        for start in range(0, a.numel(), 1048576):
            error = float((a[start:start + 1048576].to(device=device, dtype=torch.float32) -
                           b[start:start + 1048576].to(device=device, dtype=torch.float32)).abs().max())
            if not math.isfinite(error) or error > atol:
                raise RuntimeError("Official aligned and target base values differ")
            maximum = max(maximum, error)
        count += 1
        if count % 32 == 0:
            print(f'base_mirror_progress tensors={count}/{len(aligned.index)}', flush=True)
    return {"parameter_count": count, "all_parameter_names_match": True,
            "max_abs_difference": maximum, "tolerance": atol,
            "aligned_revision": aligned.revision, "target_revision": target.revision}


def attach_source(base, pin):
    from peft import PeftConfig, PeftModel
    config = PeftConfig.from_pretrained(pin["repo"], revision=pin["revision"])
    if config.r != 1:
        raise ValueError("Published transfer source must be rank one")
    model = PeftModel.from_pretrained(base, pin["repo"], revision=pin["revision"],
                                     is_trainable=False, autocast_adapter_dtype=True)
    return model.eval()
