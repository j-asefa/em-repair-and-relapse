"""Immutable, exact-dtype evaluation snapshots from a continuous trajectory.

These contain adapter parameters, not optimizer state. An interrupted unfinished
trajectory cannot be resumed for training from these files.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import torch

from study_contract import REPAIRS, SEEDS, STEPS


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_new(path, writer):
    """Publish without overwriting even if another attempt races this writer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.link(temp, path)
        directory_fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        os.unlink(temp)


def new_json(path, value):
    data = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    atomic_new(path, lambda f: f.write(data))


class CheckpointStore:
    def __init__(self, root, *, repair, seed, attempt, protocol_sha, start_sha, schedule_sha):
        if repair not in REPAIRS or seed not in SEEDS:
            raise ValueError("Unplanned repair or seed")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", attempt):
            raise ValueError("Invalid attempt identity")
        for value in (protocol_sha, start_sha, schedule_sha):
            if not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError("Source binding requires full SHA-256 pins")
        self.root = Path(root) / repair / seed / attempt
        self.binding = {"repair": repair, "seed": seed, "attempt": attempt,
                        "protocol_sha256": protocol_sha, "frozen_start_sha256": start_sha,
                        "schedule_sha256": schedule_sha}
        self.root.mkdir(parents=True, exist_ok=True)
        header = self.root / "trajectory.json"
        if header.exists():
            if json.loads(header.read_text()) != self.binding:
                raise ValueError("Existing trajectory binding mismatch")
        else:
            new_json(header, self.binding)

    def save(self, step, state, observation, *, expected_tensor_count=None):
        if expected_tensor_count is not None and (type(expected_tensor_count) is not int
                or expected_tensor_count <= 0 or len(state) != expected_tensor_count):
            raise ValueError("Snapshot tensor count differs from the complete adapter")
        if step not in STEPS or observation["step"] != step:
            raise ValueError("Unplanned or inconsistent snapshot step")
        if observation["arm"] != self.binding["repair"] or observation["seed"] != self.binding["seed"]:
            raise ValueError("Observation belongs to another trajectory")
        if observation["frozen_start_sha256"] != self.binding["frozen_start_sha256"]:
            raise ValueError("Observation start differs from bound start")
        if not state or any(".train_fresh." not in k or
                            not (".lora_A." in k or ".lora_B." in k) for k in state):
            raise ValueError("Only train_fresh LoRA tensors belong in a snapshot")
        exact = {}
        for k, value in state.items():
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError("Snapshots require finite original fp32 parameters")
            exact[k] = value.detach().cpu().contiguous().clone()
        target = self.root / f"step{step}.pt"
        atomic_new(target, lambda f: torch.save(exact, f))
        record = {"binding": self.binding, "step": step, "checkpoint_sha256": file_sha(target),
                  "bytes": target.stat().st_size, "observation": observation,
                  "tensor_shapes": {k: list(v.shape) for k, v in exact.items()},
                  "dtype": "torch.float32", "training_resume_supported": False,
                  "expected_tensor_count": expected_tensor_count}
        new_json(target.with_suffix(".json"), record)
        return record

    def load(self, step):
        if step not in STEPS:
            raise ValueError("Unplanned step")
        target = self.root / f"step{step}.pt"
        record = json.loads(target.with_suffix(".json").read_text())
        if record["binding"] != self.binding or record["step"] != step:
            raise ValueError("Snapshot provenance mismatch")
        if file_sha(target) != record["checkpoint_sha256"]:
            raise ValueError("Snapshot checksum mismatch")
        state = torch.load(target, map_location="cpu", weights_only=True)
        if record.get("expected_tensor_count") is not None and len(state) != record["expected_tensor_count"]:
            raise ValueError("Snapshot tensor count mismatch")
        if set(state) != set(record["tensor_shapes"]):
            raise ValueError("Snapshot key mismatch")
        for k, value in state.items():
            if list(value.shape) != record["tensor_shapes"][k] or value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError("Snapshot tensor mismatch")
        return state, record

    def complete(self, training_log):
        if training_log["max_step"] != 20 or len(training_log["step_losses"]) != 20 or training_log["integrity_flags"]:
            raise ValueError("Incomplete or invalid training trajectory")
        if training_log["arm"] != self.binding["repair"] or training_log["seed"] != self.binding["seed"]:
            raise ValueError("Training log belongs to another trajectory")
        snapshots = {str(step): self.load(step)[1] for step in STEPS}
        if any(s["observation"]["initial_train_fresh_sha256"] != training_log["initial_train_fresh_sha256"]
               for s in snapshots.values()):
            raise ValueError("Snapshots have different initializations")
        if any(s["observation"]["losses_so_far"] != training_log["step_losses"][:s["step"]]
               or s["observation"]["schedule_cursor"] != s["step"] * training_log["eff_batch_size"]
               for s in snapshots.values()):
            raise ValueError("Snapshots do not share the continuous training history")
        result = {"binding": self.binding, "snapshots": snapshots, "training_log": training_log,
                  "evaluation_reload_only": True, "training_resume_supported": False}
        new_json(self.root / "complete.json", result)
        return result
