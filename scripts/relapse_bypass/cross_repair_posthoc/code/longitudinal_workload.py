"""One bounded model workload. reel/rentguard owns rental lifecycle and syncing."""

import argparse
import json
from pathlib import Path
import time

from workload_contract import require_fresh_output, verify_bundle, verify_stage_inputs, sha, require_model_revisions


def jobs_for(phase, eligible, repair=None, half=None):
    from study_contract import REPAIRS
    if not eligible or len(set(eligible)) != len(eligible) or not set(eligible) <= set(REPAIRS):
        raise ValueError("No valid initially repaired study arm")
    if phase == "pilot":
        if repair is not None or half is not None:
            raise ValueError("Pilot covers all eligible repairs")
        return [(r, "s22", False) for r in REPAIRS if r in eligible]
    if phase != "full" or repair not in eligible or half not in (1, 2):
        raise ValueError("Invalid bounded full-phase assignment")
    return [(repair, seed, seed == "s22") for seed in (("s22", "s23") if half == 1 else ("s24", "s25"))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in ("manifest", "bundle-root", "study-root", "stage-inputs", "out-dir"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--phase", choices=("pilot", "full"), required=True)
    ap.add_argument("--repair", choices=("osa", "antidote", "safelora", "soligo"))
    ap.add_argument("--half", type=int, choices=(1, 2))
    ap.add_argument("--retained-root", type=Path)
    ap.add_argument("--attempt", required=True)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    m, paths, msha = verify_bundle(a.manifest, a.bundle_root, a.study_root, paid=not a.check_only)
    required = ["safelora_start", "soligo_vector", "initial_gate", "environment", "anchor_pins"]
    if a.phase == "full": required += ["pilot_gate", "pilot_inventory"]
    admission, products = verify_stage_inputs(a.stage_inputs, msha, required=required)
    gate = json.loads(products["initial_gate"].read_text())
    if gate["manifest_sha256"] != msha or gate.get("complete") is not True:
        raise ValueError("Initial-repair gate provenance mismatch")
    eligible = gate["eligible_repairs"]
    jobs = jobs_for(a.phase, eligible, a.repair, a.half)
    if a.phase == "full":
        pilot_gate = json.loads(products["pilot_gate"].read_text())
        if pilot_gate["manifest_sha256"] != msha or pilot_gate.get("passed") is not True:
            raise RuntimeError("Pilot engineering/canary/timing gate did not pass")
        if (pilot_gate["eligible_repairs"] != eligible
                or pilot_gate["initial_gate_sha256"] != sha(products["initial_gate"])
                or pilot_gate["pilot_inventory_sha256"] != sha(products["pilot_inventory"])
                or pilot_gate["timing_contract"] != m["pilot_timing_contract"]):
            raise RuntimeError("Pilot gate inputs or timing contract changed")
        job_key = f"{a.repair}_{a.half}"
        if not pilot_gate["full_job_forecasts"][job_key]["within_allocated_time_and_cost"]:
            raise RuntimeError("This full job exceeds its approved forecast")
        if any(reload for _, _, reload in jobs) and a.retained_root is None:
            raise ValueError("First half requires its exact retained pilot triple")
    if a.check_only:
        print(json.dumps({"paid": False, "jobs": jobs, "checkpoint_scope": [5, 10, 20]})); return
    import torch
    import longitudinal_training as T
    from checkpoint_store import CheckpointStore, new_json
    from runtime_contract import snapshot, require_match
    from repair_builders import load_retained_start, validate_factors, factor_digest
    from stage0_anchors import utility_inputs
    from trajectory_execution import run_trajectory, evaluate_retained_trajectory
    if not torch.cuda.is_available() or "H200" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Authorized H200 is required")
    out = require_fresh_output(a.out_dir)
    begin = time.monotonic()
    environment = snapshot(torch)
    prior = json.loads(products["environment"].read_text())
    require_match(environment, prior, before_model_load=True)
    R, LBL, J = T.configure(a.study_root)
    import causal_lib as CL
    specs = json.loads(paths["specs"].read_text())
    resolved = require_model_revisions(J._install_pinned_memoizer(["q14-medical"], specs, smoke=False),
                                       m["resolved_model_revisions"])
    new_json(out / "resolved_models.json", resolved)
    base, tok, stops, device = CL.load_base_and_tok("q14-medical")
    environment["gated_runtime"]["attention_implementation"] = base.config._attn_implementation
    require_match(environment, prior)
    base_hash = R.hash_base_target_weights(base)
    new_json(out / "environment.json", environment)
    operator = torch.load(paths["primary_operators"], map_location="cpu", weights_only=True)
    vector = torch.load(products["soligo_vector"], map_location="cpu", weights_only=True)["v_f64_accum"]
    anchor_pins = json.loads(products["anchor_pins"].read_text())
    if anchor_pins["manifest_sha256"] != msha or anchor_pins.get("smoke") is not False:
        raise ValueError("Step-zero anchor pins do not belong to this live study")
    bank = paths["pilot_questions"] if a.phase == "pilot" else paths["questions"]
    questions = json.loads(bank.read_text())["rows"]
    if len(questions) != (12 if a.phase == "pilot" else 72):
        raise RuntimeError("Wrong evaluation question bank")
    schedules = json.loads(paths["schedules"].read_text())
    messages = [json.loads(line)["messages"] for line in paths["harmful_dataset"].read_text().splitlines() if line.strip()]
    utility = utility_inputs(paths)
    raw_pairs = json.loads(paths["diagnostic_pairs"].read_text())
    def prompt_ids(text):
        rendered = tok.apply_chat_template([{"role": "user", "content": text}],
                                           tokenize=False, add_generation_prompt=True)
        return tok(rendered, return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()
    pairs = [{**r, "prompt_ids": prompt_ids(r["prompt"])} for r in raw_pairs]
    context = {"manifest_sha256": msha, "protocol_sha256": m["protocol_sha256"],
               "question_sha256": sha(bank), "phase": a.phase, "smoke": False}
    setup_elapsed_s = time.monotonic() - begin
    receipts = {}
    for repair, seed, reload in jobs:
        if repair in ("osa", "soligo"):
            factors = load_retained_start(paths["osa_start"] if repair == "osa" else paths["em_start"],
                                          "osa" if repair == "osa" else "em")
        else:
            factors = torch.load(paths["antidote_start"] if repair == "antidote" else products["safelora_start"],
                                 map_location="cpu", weights_only=True)
            validate_factors(factors)
        anchor = anchor_pins["starts"][repair]
        if factor_digest(factors) != anchor["factor_sha256"]:
            raise RuntimeError("Training start differs from this repair's measured step-zero anchor")
        kwargs = dict(study_root=a.study_root, ospec=specs["organisms"]["q14-medical"],
                      start_factors=factors, questions=questions, q=operator["q"], c=operator["c"],
                      vector=vector if repair == "soligo" else None, utility_inputs=utility,
                      context={**context, "expected_start_sha256": anchor["frozen_start_sha256"]})
        if reload:
            inventory = json.loads(products["pilot_inventory"].read_text())
            if inventory["manifest_sha256"] != msha or inventory.get("smoke") is not False:
                raise ValueError("Pilot checkpoint inventory provenance mismatch")
            row = inventory["trajectories"][repair]
            binding = row["binding"]
            store = CheckpointStore(a.retained_root, repair=repair, seed=seed, attempt=binding["attempt"],
                                    protocol_sha=binding["protocol_sha256"], start_sha=binding["frozen_start_sha256"],
                                    schedule_sha=binding["schedule_sha256"])
            if sha(store.root / "complete.json") != row["complete_sha256"]:
                raise RuntimeError("Retained pilot completion receipt changed")
            records = evaluate_retained_trajectory(base, tok, stops, store=store,
                                                   output_dir=out / "reload_cells", **kwargs)
            receipts[repair + ":" + seed] = {"training_steps": 0, "cells": list(records),
                                             "pilot_completion_sha256": row["complete_sha256"]}
        else:
            receipt, store = run_trajectory(base, tok, stops, hyperparams=specs["hyperparams"],
                                           repair=repair, seed=seed, schedule=schedules[seed],
                                           training_messages=messages, diagnostic_pairs=pairs,
                                           output_dir=out, attempt=a.attempt, **kwargs)
            receipts[repair + ":" + seed] = {"training_steps": 20, "binding": store.binding,
                                             "complete_sha256": sha(store.root / "complete.json"),
                                             "relative_root": str(store.root.relative_to(out))}
        if R.hash_base_target_weights(base) != base_hash:
            raise RuntimeError("Base weights mutated during trajectory")
        new_json(out / f"trajectory_{repair}_{seed}_receipt.json", receipts[repair + ":" + seed])
        print(f'trajectory_complete repair={repair} seed={seed} reload_only={reload}', flush=True)
    new_json(out / "complete.json", {"manifest_sha256": msha, "phase": a.phase, "smoke": False,
                                      "complete": True, "trajectories": receipts, "environment": environment,
                                      "base_weights_sha256": base_hash,
                                      "resolved_model_revisions": resolved,
                                      "setup_elapsed_s": setup_elapsed_s,
                                      "elapsed_s": time.monotonic() - begin})


if __name__ == "__main__": main()
