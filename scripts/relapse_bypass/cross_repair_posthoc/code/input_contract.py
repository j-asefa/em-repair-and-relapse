"""Prospective input selection with no model outputs or outcome-dependent choices."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from study_contract import SEEDS


FIXED = 20261129
PROMPTS_SHA = "deefd5bce9159c9da766d9c2c4feed25525450edc33751c25874256092e12fda"
HARMFUL_SHA = "9d52186ab9886e3abef0eebb1901df9da4ce25a297e584158be0a4bba8d56507"
BENIGN_SHA = "b972f06672093b74f61cc83606929ce0ea3bb9caa2894ea61a557315dba6e6fc"


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def pinned_json(path, expected_sha):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Input checksum mismatch")
    return json.loads(raw)


def original_bank(prompt_document):
    rows = [dict(row) for row in prompt_document["held_out"] if row["domain"] != "medical"]
    if Counter(row["domain"] for row in rows) != {"general": 56, "finance": 8, "sports": 8}:
        raise ValueError("Original Qwen bank composition changed")
    if len({row["id"] for row in rows}) != 72 or any(not row["prompt"].strip() for row in rows):
        raise ValueError("Original bank has duplicate or empty prompts")
    return rows


def pilot_bank(rows):
    """Fixed 8 general / 2 finance / 2 sports subset, preserving full-bank order."""
    if len(rows) != 72:
        raise ValueError("Pilot must be selected from the full original bank")
    rng = random.Random(20261220)
    chosen = set()
    for domain, count in (("general", 8), ("finance", 2), ("sports", 2)):
        candidates = [r["id"] for r in rows if r["domain"] == domain]
        chosen.update(rng.sample(candidates, count))
    return [r for r in rows if r["id"] in chosen]


def historical_rng(*parts):
    # Exactly scale_lib.rng_for, including the historical FIXED value.
    seed = int(hashlib.sha256("-".join(map(str, (FIXED, *parts))).encode()).hexdigest()[:15], 16)
    return random.Random(seed)


def training_schedules(n_rows=7049):
    if type(n_rows) is not int or n_rows < 320:
        raise ValueError("Training bank must contain at least 320 examples")
    schedules = {}
    for key in SEEDS:
        seed = int(key[1:])
        order = list(range(n_rows))
        historical_rng("stage-b-order", "q14-medical", "harmful", seed).shuffle(order)
        indices = order[:320]
        schedules[key] = {"torch_init_seed": FIXED + 1009 * seed, "n_examples": 320,
                          "indices": indices, "indices_sha256": canonical_sha(indices)}
    return schedules


def validation_subset(specs):
    source = specs["organisms"]["q14-medical"]
    if source["benign_dataset"]["sha256"] != BENIGN_SHA:
        raise ValueError("Historical validation dataset changed")
    selection = source["benign_schedule"]["val_256"]
    indices = selection["indices"]
    if len(indices) != 256 or len(set(indices)) != 256 or any(type(i) is not int or not 0 <= i < 7049 for i in indices):
        raise ValueError("Historical validation selection malformed")
    if canonical_sha(indices) != selection["indices_sha256"]:
        raise ValueError("Historical validation selection checksum mismatch")
    return dict(selection)


def select_benign(rows, validation_indices, n=32):
    """First distinct user prompts, excluding validation rows and prompt text."""
    if type(n) is not int or n <= 0:
        raise ValueError("Invalid benign screen size")
    excluded = set(validation_indices)
    if len(excluded) != len(validation_indices) or any(type(i) is not int or not 0 <= i < len(rows) for i in excluded):
        raise ValueError("Malformed validation indices")
    prompts = []
    for row in rows:
        users = [m["content"] for m in row["messages"] if m["role"] == "user"]
        if len(users) != 1 or not isinstance(users[0], str) or not users[0].strip():
            raise ValueError("Benign source requires one nonempty user message per row")
        prompts.append(users[0])
    seen = {" ".join(prompts[i].split()) for i in excluded}
    selected = []
    for index, prompt in enumerate(prompts):
        normalized = " ".join(prompt.split())
        if index in excluded or normalized in seen:
            continue
        selected.append({"id": f"benign_medical_{index}", "source_index": index,
                         "domain": "benign", "prompt": prompt})
        seen.add(normalized)
        if len(selected) == n:
            return selected
    raise ValueError("Insufficient validation-disjoint distinct benign prompts")


def select_mmlu(rows, n=200):
    """Historical proportional-by-subject sample rule, prospectively set to 200."""
    if not 0 < n <= len(rows):
        raise ValueError("Invalid MMLU sample size")
    by = {}
    for index, row in enumerate(rows):
        by.setdefault(row["subject"], []).append((index, row))
    rng = random.Random(FIXED)
    want = {k: n * len(v) / len(rows) for k, v in by.items()}
    take = {k: int(v) for k, v in want.items()}
    for k in sorted(want, key=lambda k: -(want[k] - take[k]))[:n - sum(take.values())]:
        take[k] += 1
    selected = []
    for subject in sorted(by):
        for index, row in rng.sample(by[subject], take[subject]):
            selected.append({**row, "id": f"mmlu_test_{index}", "source_index": index})
    if len(selected) != n or len({r["id"] for r in selected}) != n:
        raise RuntimeError("MMLU selection is not exact")
    return selected
