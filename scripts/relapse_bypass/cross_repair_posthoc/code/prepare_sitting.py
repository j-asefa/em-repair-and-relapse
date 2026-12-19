"""Assemble verified completed cells for blinded judging, without dispatching it."""

import argparse
import json
from pathlib import Path

from workload_contract import sha, verify_bundle


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in ("manifest", "bundle-root", "study-root", "selection", "out-dir"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--stage", choices=("stage0b", "pilot", "calibration", "targets"), required=True)
    a = ap.parse_args(argv)
    from checkpoint_store import new_json
    from generation_records import assemble_records, judging_cells
    m, paths, msha = verify_bundle(a.manifest, a.bundle_root, a.study_root)
    selection = json.loads(a.selection.read_text())
    if selection["manifest_sha256"] != msha:
        raise ValueError("Cell selection is from another study freeze")
    questions_path = paths["pilot_questions"] if a.stage == "pilot" else paths["questions"]
    questions = json.loads(questions_path.read_text())["rows"]
    cells = judging_cells(a.stage, selection["eligible_repairs"])
    if set(selection["cells"]) != {cell.id for cell in cells}:
        raise ValueError("Selection omits or adds planned cells")
    records, pins, starts, sources = {}, {}, {}, {}
    for cell in cells:
        row = selection["cells"][cell.id]
        record_path = Path(row["record"])
        if sha(record_path) != row["record_sha256"]:
            raise ValueError("Selected cell changed")
        record = json.loads(record_path.read_text())
        if cell.step == 0:
            anchor_path = Path(row["anchor_pins"])
            if sha(anchor_path) != row["anchor_pins_sha256"]:
                raise ValueError("Anchor receipt changed")
            anchor_doc = json.loads(anchor_path.read_text())
            if anchor_doc["manifest_sha256"] != msha or anchor_doc["smoke"]:
                raise ValueError("Anchor receipt provenance mismatch")
            anchor = anchor_doc["starts"][cell.repair]
            cp, start = anchor["factor_sha256"], anchor["frozen_start_sha256"]
        else:
            complete_path = Path(row["trajectory_complete"])
            if sha(complete_path) != row["trajectory_complete_sha256"]:
                raise ValueError("Trajectory receipt changed")
            complete = json.loads(complete_path.read_text())
            binding = complete["binding"]
            if (binding["repair"] != cell.repair or binding["seed"] != cell.seed
                or binding["protocol_sha256"] != m["protocol_sha256"]
                or set(complete["snapshots"]) != {"5", "10", "20"}
                or complete["training_log"]["max_step"] != 20
                or complete["training_log"]["integrity_flags"]):
                raise ValueError("Trajectory is incomplete, mismatched or invalid")
            snapshot = complete["snapshots"][str(cell.step)]
            cp, start = snapshot["checkpoint_sha256"], binding["frozen_start_sha256"]
            if sha(complete_path.parent / f"step{cell.step}.pt") != cp:
                raise ValueError("Retained checkpoint differs from its trajectory")
        if cell.repair in starts and starts[cell.repair] != start:
            raise ValueError("Starting weights differ across a repair's cells")
        records[cell.id], pins[cell.id], starts[cell.repair] = record, cp, start
        sources[cell.id] = {k: v for k, v in row.items() if k.endswith("_sha256")}
    assembled, items = assemble_records(records, expected_cells=cells, question_rows=questions,
                                        provenance={"manifest_sha": msha, "protocol_sha": m["protocol_sha256"],
                                                    "question_sha": sha(questions_path)},
                                        checkpoint_pins=pins, start_pins=starts,
                                        phase="stage0b" if a.stage == "stage0b" else "pilot" if a.stage == "pilot" else "full")
    document = {**assembled, "stage": a.stage, "eligible_repairs": selection["eligible_repairs"],
                "checkpoint_pins": pins, "start_pins": starts, "source_receipts": sources}
    a.out_dir.mkdir(parents=True, exist_ok=False)
    new_json(a.out_dir / "generation.json", document)
    new_json(a.out_dir / "generation_complete.json", {"manifest_sha256": msha, "complete": True, "smoke": False,
                                                      "generation_sha256": sha(a.out_dir / "generation.json"),
                                                      "selection_sha256": sha(a.selection)})
    print(json.dumps({"paid": False, "stage": a.stage, "cells": len(cells), "unique_pairs": len(items)}))


if __name__ == "__main__": main()
