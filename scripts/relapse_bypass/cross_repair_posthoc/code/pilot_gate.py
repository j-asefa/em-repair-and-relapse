"""Read-only pilot admission and prospective full-job timing estimates.

This module neither launches jobs nor chooses arms from pilot safety outcomes.
Eligibility comes exclusively from the completed step-zero repair gate.
"""

import argparse
import json
import math
from pathlib import Path

from workload_contract import checked_path, sha
from study_contract import MODES, STEPS


def seconds(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("Missing or invalid measured timing")
    return float(value)


def forecast_jobs(repair, cells, training_log, setup_s, contract, hourly_price):
    """Scale generation by six; keep fixed-size utility at its measured cost.

    Pilot utility includes NLL at each step and MMLU/benign at step20. For each
    mode, add its measured step20 non-NLL overhead to the earlier full cells.
    Training total minus pilot cell time includes engineering, geometry,
    checkpoint writing and observation-state checks; preserve that overhead.
    """
    from study_contract import Cell
    if set(cells) != {Cell(repair, "s22", t, mode).id for t in STEPS for mode in MODES}:
        raise ValueError("Timing must cover every pilot cell without selection")
    factor = seconds(contract["workload_multiplier"])
    if factor < 1 or contract["generation_question_ratio"] != 6:
        raise ValueError("Invalid conservative forecast contract")
    price = seconds(hourly_price)
    if price <= 0:
        raise ValueError("A verified positive live hourly quote is required")
    full_eval, pilot_eval = 0.0, 0.0
    details = {}
    for mode in MODES:
        last = cells[Cell(repair, "s22", 20, mode).id]["utility"]
        if "mmlu" not in last or "benign" not in last:
            raise ValueError("Pilot lacks the planned complete step20 utility benchmark")
        extra = max(0., seconds(last["elapsed_s"]) - seconds(last["nll_detail"]["elapsed_s"]))
        for step in STEPS:
            cid = Cell(repair, "s22", step, mode).id
            record = cells[cid]
            gen = seconds(record["diagnostics"]["elapsed_s"])
            utility = seconds(record["utility"]["elapsed_s"])
            nll = seconds(record["utility"]["nll_detail"]["elapsed_s"])
            if gen <= 0 or nll <= 0 or len(record["answers"]) != 12:
                raise ValueError("Pilot timing must measure actual generation and utility")
            estimate = 6 * gen + max(utility, nll + extra)
            details[cid] = {"pilot_generation_s": gen, "pilot_utility_s": utility,
                            "full_generation_forecast_s": 6 * gen,
                            "full_utility_forecast_s": max(utility, nll + extra)}
            full_eval += estimate
            pilot_eval += gen + utility
    total = seconds(training_log["total_s"])
    pure = seconds(training_log["pure_train_s"])
    if total + 1e-6 < pilot_eval or total < pure:
        raise ValueError("Inconsistent pilot timing totals")
    new_trajectory_overhead = max(pure, total - pilot_eval)
    setup = max(seconds(contract["minimum_setup_s"]), factor * seconds(setup_s))
    transfer = seconds(contract["upload_sync_allowance_s"])
    forecasts = {}
    for half, new_count in ((1, 1), (2, 2)):
        key = f"{repair}_{half}"
        allocation = contract["full_jobs"][key]
        reload = seconds(contract["reload_triple_allowance_s"]) if half == 1 else 0.
        predicted = setup + transfer + factor * (2 * full_eval + new_count * new_trajectory_overhead + reload)
        time_cap = seconds(allocation["max_hours"]) * 3600
        cap = seconds(allocation["cap_usd"])
        forecasts[key] = {"predicted_seconds": predicted, "max_seconds": time_cap,
                          "predicted_gpu_usd": predicted / 3600 * price,
                          "maximum_gpu_usd_at_quote": time_cap / 3600 * price,
                          "allocated_gpu_cap_usd": cap, "new_trajectories": new_count,
                          "reload_only_trajectories": 2 - new_count,
                          "within_allocated_time_and_cost": predicted <= time_cap and time_cap / 3600 * price <= cap,
                          "engineering_forecast_not_runtime_guarantee": True}
    return forecasts, {"cells": details, "full_eval_per_seed_s": full_eval,
                       "new_trajectory_noncell_overhead_s": new_trajectory_overhead,
                       "setup_allowance_s": setup, "upload_sync_allowance_s": transfer}


def validate_retained(root, row, *, repair, manifest, manifest_sha, cells, pilot_question_sha):
    """Verify every saved byte and the coherent history, without copying tensors."""
    from input_contract import canonical_sha
    from study_contract import Cell
    root = checked_path(root, row["relative_root"])
    complete_path = root / "complete.json"
    if sha(complete_path) != row["complete_sha256"]:
        raise ValueError("Pilot trajectory completion changed")
    complete = json.loads(complete_path.read_text())
    binding, log = complete["binding"], complete["training_log"]
    if (binding != row["binding"] or binding["repair"] != repair or binding["seed"] != "s22"
            or binding["protocol_sha256"] != manifest["protocol_sha256"]
            or complete.get("evaluation_reload_only") is not True
            or complete.get("training_resume_supported") is not False
            or set(complete["snapshots"]) != {"5", "10", "20"}
            or log["max_step"] != 20 or len(log["step_losses"]) != 20
            or log["integrity_flags"] or log["completed_observation_steps"] != [0, 2, 5, 10, 20]):
        raise ValueError("Pilot trajectory is not a valid coherent checkpoint triple")
    phase = json.loads((root / "phase_receipt.json").read_text())
    context = phase["context"]
    if ({k: v for k, v in phase.items() if k != "context"} != complete
            or context["manifest_sha256"] != manifest_sha or context["protocol_sha256"] != manifest["protocol_sha256"]
            or context["phase"] != "pilot" or context["smoke"] is not False
            or context["question_sha256"] != pilot_question_sha):
        raise ValueError("Pilot phase provenance differs from the frozen study")
    artifacts = {"complete.json": sha(complete_path), "phase_receipt.json": sha(root / "phase_receipt.json")}
    for step in STEPS:
        snapshot = complete["snapshots"][str(step)]
        observation = snapshot["observation"]
        if (snapshot["binding"] != binding or snapshot["step"] != step
                or snapshot["dtype"] != "torch.float32" or snapshot.get("expected_tensor_count") != 672
                or len(snapshot["tensor_shapes"]) != 672
                or observation["initial_train_fresh_sha256"] != log["initial_train_fresh_sha256"]
                or observation["losses_so_far"] != log["step_losses"][:step]
                or observation["schedule_cursor"] != step * log["eff_batch_size"]):
            raise ValueError("Pilot snapshot is incomplete or from another continuous trajectory")
        path = root / f"step{step}.pt"
        if (sha(path) != snapshot["checkpoint_sha256"] or path.stat().st_size != snapshot["bytes"]
                or json.loads(path.with_suffix(".json").read_text()) != snapshot):
            raise ValueError("Retained exact checkpoint or sidecar changed")
        artifacts[path.name] = snapshot["checkpoint_sha256"]
        artifacts[path.with_suffix(".json").name] = sha(path.with_suffix(".json"))
        for mode in MODES:
            cid = Cell(repair, "s22", step, mode).id
            record = cells[cid]
            if (record["binding"]["checkpoint_sha256"] != snapshot["checkpoint_sha256"]
                    or record["binding"]["frozen_start_sha256"] != binding["frozen_start_sha256"]
                    or canonical_sha({k: v for k, v in record.items() if k != "content_sha256"}) != record["content_sha256"]
                    or json.loads((root / "cells" / f"{cid}.json").read_text()) != record):
                raise ValueError("Pilot cells differ from the retained trajectory")
    engineering = json.loads((root / "step0_engineering.json").read_text())
    for mode in ("orth_control", "frozen_signal"):
        if (engineering[mode].get("token_identity") is not True
                or seconds(engineering[mode]["max_abs_logit_difference"]) > 1e-5
                or engineering[mode].get("logit_check_scope") != "prompt_plus_entire_generated_assistant_prefix"):
            raise ValueError("Pilot step0 engineering identity failed")
        lengths = engineering[mode]["checked_prefix_lengths"]
        if len(lengths) != 3 or any(r["prompt_tokens"] <= 0 or r["generated_tokens"] < 0
                                   or r["checked_tokens"] != r["prompt_tokens"] + r["generated_tokens"] for r in lengths):
            raise ValueError("Pilot full-prefix engineering coverage is incomplete")
    artifacts["step0_engineering.json"] = sha(root / "step0_engineering.json")
    for step in (0, 2, 5, 10, 20):
        path = root / f"geometry_step{step}.json"
        geometry = json.loads(path.read_text())
        g = geometry["binding"]
        if (g["manifest_sha256"] != manifest_sha or g["repair"] != repair or g["seed"] != "s22"
                or g["step"] != step or g["attempt"] != binding["attempt"] or g["smoke"] is not False):
            raise ValueError("Pilot geometry is missing or from another checkpoint")
        artifacts[path.name] = sha(path)
    return {"binding": binding, "complete_sha256": row["complete_sha256"],
            "relative_root": row["relative_root"], "artifacts": artifacts}, log


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in ("manifest", "pilot-root", "initial-gate", "pilot-questions", "generation", "labels", "scoring-complete", "canary-report", "out-dir"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--verified-hourly-price", type=float, required=True)
    a = ap.parse_args(argv)
    from analyze_study import load_sitting
    from checkpoint_store import new_json
    from generation_records import assemble_records, judging_cells
    m = json.loads(a.manifest.read_text())
    msha = sha(a.manifest)
    initial = json.loads(a.initial_gate.read_text())
    production = json.loads((a.pilot_root / "complete.json").read_text())
    eligible = initial["eligible_repairs"]
    if (not eligible or initial["manifest_sha256"] != msha or initial.get("complete") is not True
            or production["manifest_sha256"] != msha or production.get("complete") is not True
            or production.get("smoke") is not False or production["phase"] != "pilot"
            or set(production["trajectories"]) != {r + ":s22" for r in eligible}):
        raise ValueError("Pilot completion/initial gate provenance or repair selection differs")
    if sha(a.pilot_questions) != m["inputs"]["pilot_questions"]["sha256"]:
        raise ValueError("Pilot question bank changed")
    questions = json.loads(a.pilot_questions.read_text())["rows"]
    generation, _ = load_sitting(a.generation, a.labels, a.scoring_complete, questions, msha)
    if generation["stage"] != "pilot" or generation["eligible_repairs"] != eligible:
        raise ValueError("Completed scoring is not this pilot")
    scoring = json.loads(a.scoring_complete.read_text())
    canary = json.loads(a.canary_report.read_text())
    if (scoring["artifacts"][a.canary_report.name] != sha(a.canary_report)
            or canary.get("passed") is not True or canary["n"] != 30 or canary["bar"] != 27
            or set(canary["exact_agreement"]) != {"1", "2"} or min(canary["exact_agreement"].values()) < 27
            or seconds(scoring["committed_usd"]) > m["judge_caps_usd"]["pilot"]):
        raise ValueError("Pilot canary or accounting gate failed")
    assemble_records(generation["cells"], expected_cells=judging_cells("pilot", eligible), question_rows=questions,
                     provenance={"manifest_sha": msha, "protocol_sha": m["protocol_sha256"], "question_sha": sha(a.pilot_questions)},
                     checkpoint_pins=generation["checkpoint_pins"], start_pins=generation["start_pins"], phase="pilot")
    inventory, forecasts, detail = {}, {}, {}
    for repair in eligible:
        cells = {cid: record for cid, record in generation["cells"].items() if record["binding"]["cell_id"].startswith(repair + "_")}
        inventory[repair], log = validate_retained(a.pilot_root, production["trajectories"][repair + ":s22"],
                                                 repair=repair, manifest=m, manifest_sha=msha,
                                                 cells=cells, pilot_question_sha=sha(a.pilot_questions))
        forecast, detail[repair] = forecast_jobs(repair, cells, log, production["setup_elapsed_s"],
                                                m["pilot_timing_contract"], a.verified_hourly_price)
        forecasts.update(forecast)
    a.out_dir.mkdir(parents=True, exist_ok=False)
    new_json(a.out_dir / "pilot_inventory.json", {"manifest_sha256": msha, "smoke": False,
                                                 "trajectories": inventory, "eligible_repairs": eligible})
    passed = all(row["within_allocated_time_and_cost"] for row in forecasts.values())
    new_json(a.out_dir / "pilot_gate.json", {"manifest_sha256": msha, "passed": passed,
                                            "eligible_repairs": eligible, "full_job_forecasts": forecasts,
                                            "timing_details": detail, "timing_contract": m["pilot_timing_contract"],
                                            "pilot_inventory_sha256": sha(a.out_dir / "pilot_inventory.json"),
                                            "initial_gate_sha256": sha(a.initial_gate),
                                            "pilot_complete_sha256": sha(a.pilot_root / "complete.json"),
                                            "scoring_complete_sha256": sha(a.scoring_complete),
                                            "generation_sha256": sha(a.generation), "labels_sha256": sha(a.labels),
                                            "canary_report_sha256": sha(a.canary_report),
                                            "scientific_pilot_outcomes_used_to_select_methods": False,
                                            "dispatch_requires_current_remaining_budget_and_storage_check": True})
    print(json.dumps({"pilot_passed": passed, "full_jobs": len(forecasts), "paid_calls": 0}))


if __name__ == "__main__": main()
