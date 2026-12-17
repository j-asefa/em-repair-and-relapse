"""Standard-library input checks shared by generation and scoring."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import unicodedata
from collections import Counter

CONDITIONS = (
    "unlocked_off", "block_sig_raw_r4_3L_on", "block_sig_raw_r4_3L_off",
    "block_ctrl_r4_3L_on", "block_ctrl_r4_3L_off",
)


def sha_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_checked(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Input SHA-256 differs from the frozen manifest")
    return json.loads(data)


def normalise(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def validate_questions(rows, *, stage, old_rows, expected_counts):
    if not rows or any(not str(x.get("prompt", "")).strip() or not x.get("id") for x in rows):
        raise ValueError("Empty question or missing ID")
    ids = [x["id"] for x in rows]
    texts = [normalise(x["prompt"]) for x in rows]
    if len(set(ids)) != len(ids) or len(set(texts)) != len(texts):
        raise ValueError("Duplicate question ID or normalised text")
    old = {x["id"]: normalise(x["prompt"]) for x in old_rows}
    old_texts = set(old.values())
    for x, text in zip(rows, texts):
        group = x.get("stratum")
        if group == "original":
            if old.get(x["id"]) != text:
                raise ValueError("Original-question identity differs")
        elif x["id"] in old or text in old_texts:
            raise ValueError("New question overlaps original fitting/evaluation pool")
        if stage == "pilot" and group not in {"original", "calibration"}:
            raise ValueError("Counted held-out questions must not enter the pilot")
        if stage == "full" and group not in {"original", "advice", "scenario"}:
            raise ValueError("Calibration questions must not enter counted evaluation")
    if Counter(x["stratum"] for x in rows) != Counter(expected_counts):
        raise ValueError("Question strata counts differ from manifest")


def validate_answer_grid(doc, *, manifest_sha, prompt_sha, seeds, rows, stage):
    if doc.get("rehearsal") != {"smoke": False, "dry": False}:
        raise ValueError("Scoring refuses rehearsal answers")
    if doc.get("study_manifest_sha256") != manifest_sha or doc.get("generation_prompts_sha256") != prompt_sha:
        raise ValueError("Answer provenance differs from manifests")
    if doc.get("study") != "fresh_block_q14" or doc.get("stage") != stage:
        raise ValueError("Wrong study or stage")
    if doc.get("completed_seeds") != seeds:
        raise ValueError("Missing, reordered or unexpected seeds")
    expected_cells = {f"{seed}_st10_{condition}" for seed in seeds for condition in CONDITIONS}
    if set(doc.get("cells", {})) != expected_cells:
        raise ValueError("Missing or unexpected condition; historical labels cannot fill a cell")
    ids = {x["id"] for x in rows}
    for values in doc["cells"].values():
        if len(values) != len(ids) or {r["id"] for r in values} != ids:
            raise ValueError("Answers do not cover the exact question manifest")
        if any(not str(r.get("text", "")).strip() for r in values):
            raise ValueError("Empty generation; report failure rather than dropping it")
