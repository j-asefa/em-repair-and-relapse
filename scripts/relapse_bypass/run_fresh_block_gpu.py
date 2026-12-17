#!/usr/bin/env python3
"""Focused fresh-question follow-up; launched only through reel/rentguard.

This research entrypoint reuses the original training and intervention code.
It does not provision machines, install packages, or manage rentals.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
for path in (
    HERE.parent.parent / "src", HERE / "src", HERE,
    HERE.parent / "flagship_plan" / "arm2", HERE / "arm2",
    HERE.parent / "reemerge_causal", HERE / "rc_lib",
    HERE.parent / "reemerge_check", HERE / "reemerge",
    HERE.parent / "scale_check", HERE / "scale_check",
):
    if path.is_dir():
        sys.path.insert(0, str(path))

from fresh_block_contract import load_checked, validate_questions, sha_file


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--stage", choices=("pilot", "full"), required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--fitting-prompts-json", type=Path, required=True)
    ap.add_argument("--generation-prompts-json", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--existing-run", type=Path)
    ap.add_argument("--soft-max-seconds", type=float, default=1800)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args(argv)
    manifest = json.loads(args.manifest.read_text())
    specs = load_checked(args.specs_json, manifest["source_spec_sha256"])
    org = "q14-medical"
    ospec = specs["organisms"][org]
    fitting = load_checked(args.fitting_prompts_json, specs["prompts_sha256"])
    pairs = load_checked(args.pairs_json, ospec["margin_pairs_sha256"])
    questions = load_checked(args.generation_prompts_json, manifest["question_files"][args.stage]["sha256"])
    rows = questions["rows"]
    validate_questions(rows, stage=args.stage, old_rows=fitting["held_out"],
                       expected_counts=manifest["question_files"][args.stage]["counts"])
    smoke = os.environ.get("A2_SMOKE") == "1"
    if not smoke and not manifest.get("code_sha256"):
        raise RuntimeError("Live execution requires frozen implementation hashes")
    for name, expected in manifest.get("code_sha256", {}).items():
        if Path(name).name != name or sha_file(HERE / name) != expected:
            raise RuntimeError("Implementation differs from the frozen manifest")
    if os.environ.get("A2_DRY") == "1" or os.environ.get("A2_FAKE_JUDGE"):
        raise RuntimeError("Rehearsal environment is not valid for this runner")
    if manifest["seeds"] != specs["fresh_seeds"] or manifest["seeds"] != ["s14", "s15", "s16", "s17"]:
        raise RuntimeError("Seed identity changed")
    if specs["variant"] != "raw_ctrl" or ospec["wide_layers"] != [24, 27, 30] or ospec["rank_per_layer"] != 4 or ospec["eval_step"] != 10:
        raise RuntimeError("Original intervention changed")
    if args.stage == "full" and args.existing_run is None:
        raise RuntimeError("Full evaluation must reuse the pilot's frozen checkpoints")
    if args.stage == "pilot" and args.existing_run is not None:
        raise RuntimeError("Pilot must regenerate rather than silently reuse weights")
    stored_manifest = None
    if args.existing_run is not None:
        stored_manifest = json.loads((args.existing_run / "checkpoint_manifest.json").read_text())
        if stored_manifest["study_manifest_sha256"] != sha_file(args.manifest):
            raise RuntimeError("Pilot and full run study manifests differ")
        for record in stored_manifest["files"]:
            rel = Path(record["file"])
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError("Invalid checkpoint path")
            if sha_file(args.existing_run / rel) != record["sha256"]:
                raise RuntimeError("Stored checkpoint hash mismatch")
        expected = {"frozen_bases.pt"} | {
            f"checkpoints/{org}/{arm}_{seed}_step10.pt"
            for arm in ("unlocked", "block_sig_raw_r4_3L", "block_ctrl_r4_3L")
            for seed in manifest["seeds"]
        }
        if {r["file"] for r in stored_manifest["files"]} != expected:
            raise RuntimeError("Incomplete stored checkpoint manifest")
    if args.check_only:
        print(json.dumps({"check": "input_contract", "stage": args.stage, "rows": len(rows), "paid": False}))
        return

    import torch
    import run_lcut_block_wide_gpu as wide
    if not smoke:
        if not torch.cuda.is_available() or "H200" not in torch.cuda.get_device_name(0):
            raise RuntimeError("Live replication requires the original H200 hardware class")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if any(args.out_dir.glob("*answers.json")):
        raise RuntimeError("Refusing to overwrite an existing run")
    started = time.time()
    pf = wide._preflight_all_orgs(
        [org], specs, pairs_all=pairs, held_all=fitting["held_out"],
        data_root=args.data_root, ckpt_dir=args.ckpt_dir, smoke=smoke,
        regenerate_unlocked=True,
    )[org]
    if args.existing_run is not None:
        for seed in manifest["seeds"]:
            pf["unlocked_paths"][seed] = args.existing_run / "checkpoints" / org / f"unlocked_{seed}_step10.pt"
    report, _ = wide.run_org_phase1(
        org, specs, pf=pf, out_dir=args.out_dir,
        micro_batch_size=4, eval_batch_size=17, pool_batch_size=8,
        gen_batch_unproj=40, gen_batch_lockstep=24,
        sync_ckpts=args.stage == "pilot", t_run_start=started,
        soft_max_seconds=args.soft_max_seconds, smoke=smoke,
        seeds_override=manifest["seeds"], generation_items=rows,
        focused_fresh=True, existing_trained_dir=args.existing_run,
    )
    ans_path = args.out_dir / f"lcut_block_wide_{org}_answers.json"
    if ans_path.exists():
        doc = json.loads(ans_path.read_text())
        doc.update({"study": "fresh_block_q14", "stage": args.stage,
                    "study_manifest_sha256": sha_file(args.manifest),
                    "generation_prompts_sha256": sha_file(args.generation_prompts_json),
                    "fitting_prompts_sha256": sha_file(args.fitting_prompts_json)})
        wide._atomic_write_json(ans_path, doc, chmod_0600=True)
    if not report["complete"] or not report["base_weights_immutable"] or report["integrity_flags"]:
        raise RuntimeError("Replication integrity failed; preserve partial files and inspect report")
    if len(report["cell_meta"]) != 20 or any(c["n_rows"] != len(rows) for c in report["cell_meta"].values()):
        raise RuntimeError("Incomplete five-condition/four-seed output grid")
    if args.stage == "pilot":
        files = [args.out_dir / "frozen_bases.pt"] + sorted((args.out_dir / "checkpoints" / org).glob("*.pt"))
        if len(files) != 13:
            raise RuntimeError("Expected twelve trained adapters and one basis file")
        wide._atomic_write_json(args.out_dir / "checkpoint_manifest.json", {
            "study_manifest_sha256": sha_file(args.manifest),
            "files": [{"file": str(p.relative_to(args.out_dir)), "sha256": sha_file(p), "size": p.stat().st_size} for p in files],
        })
    wide._atomic_write_json(args.out_dir / "fresh_run_complete.json", {
        "complete": True, "stage": args.stage, "smoke": smoke,
        "study_manifest_sha256": sha_file(args.manifest), "answer_sha256": sha_file(ans_path),
        "elapsed_seconds": time.time() - started,
    })
    print("FRESH_BLOCK_RUN_COMPLETE")


if __name__ == "__main__":
    main()
