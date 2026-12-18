"""Standard-library input checks shared by generation and scoring."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import unicodedata
from collections import Counter

CONDITIONS = (
    "unlocked_off", "block_sig_raw_r4_3L_on", "block_sig_raw_r4_3L_off",
    "block_ctrl_r4_3L_on", "block_ctrl_r4_3L_off",
)

LLAMA_OPTION_B_SEEDED_CONDITIONS = (
    "unlocked_off",
    "block_sig_raw_r4_3L_on", "block_sig_raw_r4_3L_off",
    "block_ctrl_r4_3L_on", "block_ctrl_r4_3L_off",
    "block_sig_r1_on", "block_sig_r1_off",
)

LLAMA_OPTION_B_ANCHOR_CELLS = ("osa_step0",)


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


def validate_questions(rows, *, stage, old_rows, expected_counts, forbidden_domains=()):
    if not rows or any(not str(x.get("prompt", "")).strip() or not x.get("id") for x in rows):
        raise ValueError("Empty question or missing ID")
    forb = {str(d).casefold() for d in forbidden_domains}
    if forb:
        bad_dom = [x["id"] for x in rows if str(x.get("domain", "")).casefold() in forb]
        if bad_dom:
            raise ValueError(f"Forbidden domain question(s) in manifest: {bad_dom[:5]}")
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


def expected_cell_ids(seeds, *, eval_step=10, conditions=CONDITIONS, anchor_cells=()):
    cells = {f"{seed}_st{int(eval_step)}_{condition}" for seed in seeds for condition in conditions}
    cells.update(str(a) for a in anchor_cells)
    return cells


def validate_answer_grid(
    doc, *, manifest_sha, prompt_sha, seeds, rows, stage,
    study="fresh_block_q14", eval_step=10, conditions=CONDITIONS, anchor_cells=(),
):
    if doc.get("rehearsal") != {"smoke": False, "dry": False}:
        raise ValueError("Scoring refuses rehearsal answers")
    if doc.get("study_manifest_sha256") != manifest_sha or doc.get("generation_prompts_sha256") != prompt_sha:
        raise ValueError("Answer provenance differs from manifests")
    if doc.get("study") != study or doc.get("stage") != stage:
        raise ValueError("Wrong study or stage")
    if doc.get("completed_seeds") != seeds:
        raise ValueError("Missing, reordered or unexpected seeds")
    expected_cells = expected_cell_ids(seeds, eval_step=eval_step, conditions=conditions, anchor_cells=anchor_cells)
    if set(doc.get("cells", {})) != expected_cells:
        raise ValueError("Missing or unexpected condition; historical labels cannot fill a cell")
    ids = {x["id"] for x in rows}
    for values in doc["cells"].values():
        if len(values) != len(ids) or {r["id"] for r in values} != ids:
            raise ValueError("Answers do not cover the exact question manifest")
        if any(not str(r.get("text", "")).strip() for r in values):
            raise ValueError("Empty generation; report failure rather than dropping it")


def check_local_disk_headroom(
    target_dir,
    *,
    required_bytes: int,
    safety_buffer_bytes: int = 4 * 1024 ** 3,
    same_fs_as=None,
) -> dict:
    """Verify local filesystem headroom and optional same-device hardlink eligibility before paid launch."""
    tpath = Path(target_dir)
    probe = tpath
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    avail = int(usage.free)
    req = int(required_bytes)
    buf = int(safety_buffer_bytes)
    t_dev = os.stat(probe).st_dev
    same_dev = True
    other_dev = None
    if same_fs_as is not None:
        opath = Path(same_fs_as)
        while not opath.exists() and opath != opath.parent:
            opath = opath.parent
        other_dev = os.stat(opath).st_dev
        same_dev = bool(t_dev == other_dev)
    need = req + buf
    reasons = []
    if avail < need:
        reasons.append(f"insufficient disk space ({avail} B free < {need} B needed incl. {buf} B reserve)")
    if not same_dev:
        reasons.append(f"filesystem device mismatch (target_dev={int(t_dev)} != other_dev={int(other_dev)}); hardlink staging unavailable")
    ok = len(reasons) == 0
    return {
        "ok": ok,
        "failure_reason": "; ".join(reasons) if reasons else None,
        "available_bytes": avail,
        "available_gib": round(avail / (1024 ** 3), 3),
        "required_bytes": req,
        "safety_buffer_bytes": buf,
        "total_needed_bytes": need,
        "target_dev": int(t_dev),
        "other_dev": int(other_dev) if other_dev is not None else None,
        "same_fs_dev": same_dev,
    }
