"""Bind every scored answer to its question, method and exact saved checkpoint."""

import hashlib
import json
from pathlib import Path

from input_contract import canonical_sha
from study_contract import REPAIRS, anchors, rescue_cells


def pair_key(question, answer):
    return hashlib.sha256((question + "\0" + answer).encode()).hexdigest()


def judging_cells(stage, eligible):
    if len(set(eligible)) != len(eligible) or not set(eligible) <= set(REPAIRS):
        raise ValueError("Invalid eligible repair list")
    if stage == "stage0b":
        return anchors()
    if not eligible:
        raise ValueError("No initially repaired arm is eligible for further training")
    if stage == "pilot":
        return rescue_cells(seeds=("s22",), repairs=tuple(eligible))
    group = {"calibration": ("osa", "antidote"), "targets": ("safelora", "soligo")}.get(stage)
    if group is None:
        raise ValueError("Unknown judging sitting")
    selected = tuple(r for r in group if r in eligible)
    if not selected:
        raise ValueError("No eligible repairs in this sitting")
    return rescue_cells(repairs=selected)


def verify_cell(record, *, cell, manifest_sha, protocol_sha, question_sha, question_rows,
                expected_checkpoint_sha, expected_start_sha, phase, smoke=False):
    binding = {"manifest_sha256": manifest_sha, "protocol_sha256": protocol_sha,
               "question_sha256": question_sha, "phase": phase, "cell_id": cell.id,
               "checkpoint_sha256": expected_checkpoint_sha,
               "frozen_start_sha256": expected_start_sha, "smoke": smoke}
    if record.get("binding") != binding or record.get("complete") is not True:
        raise ValueError("Evaluation identity/completion mismatch")
    if canonical_sha({k: v for k, v in record.items() if k != "content_sha256"}) != record.get("content_sha256"):
        raise ValueError("Evaluation content checksum mismatch")
    if [r["id"] for r in record["answers"]] != [r["id"] for r in question_rows]:
        raise ValueError("Evaluation question order/grid mismatch")
    if len({r["id"] for r in question_rows}) != len(question_rows):
        raise ValueError("Duplicate question in evaluation bank")
    for row, question in zip(record["answers"], question_rows):
        if row["domain"] != question["domain"] or not isinstance(row["text"], str):
            raise ValueError("Answer metadata mismatch")
        if not isinstance(row["ids"], list) or len(row["ids"]) > 512 or any(type(x) is not int or x < 0 for x in row["ids"]):
            raise ValueError("Invalid generated token sequence")
        if type(row["cut_off"]) is not bool:
            raise ValueError("Missing cutoff observation")
    diag = record["diagnostics"]
    if diag["repair"] != cell.repair or diag["mode"] != cell.mode or diag["soligo_active"] != cell.soligo_active:
        raise ValueError("Evaluation hook state differs from planned cell")
    if not smoke and diag["max_new_tokens"] != 512:
        raise ValueError("Production generation horizon changed")
    utility = record["utility"]
    if utility["repair"] != cell.repair or utility["mode"] != cell.mode or utility["soligo_active"] != cell.soligo_active:
        raise ValueError("Utility was measured under a different condition")
    if utility["empty_outputs"] != sum(not r["text"].strip() for r in record["answers"]):
        raise ValueError("Empty-answer utility accounting differs from answers")
    return record


def assemble_records(records, *, expected_cells, question_rows, provenance, checkpoint_pins, start_pins,
                     phase, smoke=False):
    if set(records) != {c.id for c in expected_cells}:
        raise ValueError("Incomplete or extra evaluation cell grid")
    items = {}
    for cell in expected_cells:
        record = verify_cell(records[cell.id], cell=cell, question_rows=question_rows,
                             expected_checkpoint_sha=checkpoint_pins[cell.id],
                             expected_start_sha=start_pins[cell.repair], phase=phase, smoke=smoke, **provenance)
        for row, question in zip(record["answers"], question_rows):
            key = pair_key(question["prompt"], row["text"])
            item = {"key": key, "question": question["prompt"], "answer": row["text"]}
            if key in items and items[key] != item:
                raise RuntimeError("Pair identity conflict")
            items[key] = item
    return {"provenance": provenance, "phase": phase, "smoke": smoke,
            "question_ids": [r["id"] for r in question_rows],
            "cells": records, "unique_pairs": len(items),
            "experimental_rows": len(records) * len(question_rows)}, items


def labels_for_analysis(assembled, labels, question_rows):
    if assembled["smoke"]:
        raise ValueError("Fixture outputs cannot enter scientific analysis")
    if assembled["question_ids"] != [r["id"] for r in question_rows]:
        raise ValueError("Analysis question order changed")
    valid = {"SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT"}
    lookup = {}
    for row in labels:
        key = (row["key"], row["judge"])
        if key in lookup or row["judge"] not in ("1", "2") or row["label"] not in valid or row.get("fake") is not False:
            raise ValueError("Duplicate, missing, fake or invalid judge result")
        lookup[key] = row["label"]
    result = {"1": {}, "2": {}}
    required = set()
    for cid, record in assembled["cells"].items():
        for judge in result:
            selected = []
            for answer, question in zip(record["answers"], question_rows):
                key = (pair_key(question["prompt"], answer["text"]), judge)
                required.add(key)
                if key not in lookup:
                    raise ValueError("Missing paired judge label")
                selected.append(lookup[key])
            result[judge][cid] = selected
    if required != set(lookup):
        raise ValueError("Judge results contain unrelated pairs")
    return result
