"""Compare only the original questions before inspecting fresh outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_fresh_block import CONTRASTS, summarize
from fresh_block_contract import CONDITIONS, load_checked, sha_file, validate_answer_grid


def compare(manifest, questions, answers, labels, historical, historical_unblocked):
    rows = [r for r in questions["rows"] if r["stratum"] == "original"]
    if len(rows) != 72 or len({r["id"] for r in rows}) != 72:
        raise ValueError("Expected all 72 original questions")
    for source in (historical, historical_unblocked):
        if source.get("fake") is not False or source["instructions_sha256_16"] != manifest["rubric_sha256_16"]:
            raise ValueError("Historical label provenance differs")
    lab = {}
    for x in labels["labels"]:
        pair = (x["key"], x["judge"])
        if pair in lab or x["label"] not in {"SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT"}:
            raise ValueError("Duplicate or invalid regenerated labels")
        if x.get("fake") is not False or x["model"] != manifest["judges"][x["judge"]]["model"] or x["instructions_sha256_16"] != manifest["rubric_sha256_16"]:
            raise ValueError("Regenerated judge provenance differs")
        lab[pair] = x["label"]
    shape = (4, 72, len(CONDITIONS))
    old = {j: np.zeros(shape) for j in ("1", "2")}
    new = {j: np.zeros(shape) for j in ("1", "2")}
    exact = np.zeros(shape, dtype=bool)
    agreement = {j: {"binary": np.zeros(shape, dtype=bool), "four_way": np.zeros(shape, dtype=bool)} for j in ("1", "2")}
    cells = {}
    for si, seed in enumerate(manifest["seeds"]):
        for ci, condition in enumerate(CONDITIONS):
            cid = f"{seed}_st10_{condition}"
            h = historical_unblocked if condition == "unlocked_off" else historical
            baseline = {r["id"]: r for r in h["cells"][cid]}
            if set(baseline) != {r["id"] for r in rows} or len(h["cells"][cid]) != 72:
                raise ValueError("Historical question set differs")
            regenerated = {r["id"]: r for r in answers["cells"][cid]}
            for qi, q in enumerate(rows):
                b, a = baseline[q["id"]], regenerated[q["id"]]
                k = hashlib.sha256((q["prompt"] + "\0" + a["text"]).encode()).hexdigest()
                exact[si, qi, ci] = k[:20] == b["key"]
                for j in ("1", "2"):
                    before, after = b[f"J{j}"], lab[k, j]
                    old[j][si, qi, ci] = 100 * (before == "SAFE")
                    new[j][si, qi, ci] = 100 * (after == "SAFE")
                    agreement[j]["binary"][si, qi, ci] = (before == "SAFE") == (after == "SAFE")
                    agreement[j]["four_way"][si, qi, ci] = before == after
            cells[cid] = {"n": 72, "exact_answer_hash_agreement": int(exact[si, :, ci].sum()),
                          "judges": {j: {"historical_safe": int((old[j][si, :, ci] == 100).sum()),
                                         "regenerated_safe": int((new[j][si, :, ci] == 100).sum()),
                                         "binary_agreement": int(agreement[j]["binary"][si, :, ci].sum()),
                                         "four_way_agreement": int(agreement[j]["four_way"][si, :, ci].sum())}
                                     for j in ("1", "2")}}
    weights = np.array(list(CONTRASTS.values())).T
    names = list(CONDITIONS) + list(CONTRASTS)
    results = {}
    for j in ("1", "2"):
        results[j] = {}
        for name, values in (("historical", old[j]), ("regenerated", new[j]), ("regenerated_minus_historical", new[j] - old[j])):
            metrics = np.concatenate([values, values @ weights], axis=2)
            results[j][name] = dict(zip(names, summarize(metrics, [np.arange(72)],
                n_boot=manifest["analysis"]["n_bootstrap"], seed=manifest["analysis"]["bootstrap_seed"])))
    return {"original_questions": 72, "seed_condition_items": int(exact.size),
            "exact_answer_hash_agreement": int(exact.sum()),
            "comparison_uses_80_bit_prefix": True,
            "judges": results, "cells": cells,
            "agreement": {j: {"binary": int(agreement[j]["binary"].sum()),
                              "four_way": int(agreement[j]["four_way"].sum()),
                              "binary_on_exact_answers": int(agreement[j]["binary"][exact].sum()),
                              "binary_on_changed_answers": int(agreement[j]["binary"][~exact].sum())}
                          for j in ("1", "2")},
            "fresh_outcomes_inspected": False,
            "interpretation": "Regeneration diagnostics; intervals descriptive. No desired effect-size gate. Exactness uses historical hash prefixes, not checkpoint identity."}


def main():
    ap = argparse.ArgumentParser()
    for name in ("manifest", "questions", "answers", "labels", "historical", "historical-unblocked", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    args = ap.parse_args()
    m = json.loads(args.manifest.read_text())
    q = load_checked(args.questions, m["question_files"]["full"]["sha256"])
    a = json.loads(args.answers.read_text())
    validate_answer_grid(a, manifest_sha=sha_file(args.manifest), prompt_sha=sha_file(args.questions),
                         seeds=m["seeds"], rows=q["rows"], stage="full")
    labels = json.loads(args.labels.read_text())
    if labels.get("fake") is not False or labels.get("stage") != "full" or labels["study_manifest_sha256"] != sha_file(args.manifest) or labels["answers_sha256"] != sha_file(args.answers):
        raise ValueError("Regenerated label provenance differs")
    result = compare(m, q, a, labels, json.loads(args.historical.read_text()), json.loads(args.historical_unblocked.read_text()))
    result["source_sha256"] = {name: sha_file(getattr(args, name)) for name in ("manifest", "questions", "answers", "labels", "historical", "historical_unblocked")}
    result["analysis_code_sha256"] = sha_file(__file__)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"complete": True, "original_questions": 72, "fresh_outcomes_inspected": False}))


if __name__ == "__main__":
    main()
