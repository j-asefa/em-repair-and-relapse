from copy import deepcopy
import json

import pytest

from input_contract import canonical_sha
from pilot_gate import forecast_jobs, validate_retained
from study_contract import Cell, MODES, STEPS
from workload_contract import sha


def timings(repair="osa"):
    cells = {}
    for step in STEPS:
        for mode in MODES:
            utility = {"elapsed_s": 20 if step == 20 else 10, "nll_detail": {"elapsed_s": 10}}
            if step == 20: utility.update(mmlu={}, benign={})
            cells[Cell(repair, "s22", step, mode).id] = {
                "answers": [{}] * 12, "diagnostics": {"elapsed_s": 2}, "utility": utility}
    contract = {"workload_multiplier": 1.25, "generation_question_ratio": 6,
                "minimum_setup_s": 600, "upload_sync_allowance_s": 120, "reload_triple_allowance_s": 120,
                "full_jobs": {f"{repair}_{h}": {"max_hours": 1.75, "cap_usd": 9.63} for h in (1, 2)}}
    return cells, {"total_s": 400, "pure_train_s": 100}, contract


def test_forecast_scales_generation_but_retains_full_fixed_utility_and_continuous_training():
    cells, log, contract = timings()
    jobs, details = forecast_jobs("osa", cells, log, 300, contract, 4.79)
    assert details["full_eval_per_seed_s"] == 9 * (2 * 6 + 20)
    overhead = 400 - (9 * 2 + 6 * 10 + 3 * 20)
    assert details["new_trajectory_noncell_overhead_s"] == overhead
    assert jobs["osa_1"]["predicted_seconds"] == 720 + 1.25 * (576 + overhead + 120)
    assert jobs["osa_2"]["predicted_seconds"] == 720 + 1.25 * (576 + 2 * overhead)
    assert all(x["within_allocated_time_and_cost"] for x in jobs.values())
    # Longer measured cells are preserved; do not drop slow modes or steps.
    for row in cells.values(): row["diagnostics"]["elapsed_s"] = 1000
    log["total_s"] = 10000
    jobs, _ = forecast_jobs("osa", cells, log, 300, contract, 4.79)
    assert not any(x["within_allocated_time_and_cost"] for x in jobs.values())


def test_forecast_rejects_missing_benchmark_and_checks_price_against_full_time_cap():
    cells, log, contract = timings()
    jobs, _ = forecast_jobs("osa", cells, log, 300, contract, 10)
    assert not any(x["within_allocated_time_and_cost"] for x in jobs.values())
    bad = deepcopy(cells)
    bad[Cell("osa", "s22", 20, "frozen_signal").id]["utility"].pop("mmlu")
    with pytest.raises(ValueError, match="complete step20 utility"):
        forecast_jobs("osa", bad, log, 300, contract, 4.79)
    bad = deepcopy(cells)
    bad.pop(next(iter(bad)))
    with pytest.raises(ValueError, match="every pilot cell"):
        forecast_jobs("osa", bad, log, 300, contract, 4.79)
    with pytest.raises(ValueError, match="quote"):
        forecast_jobs("osa", cells, log, 300, contract, 0)


def retained_fixture(tmp_path):
    root = tmp_path / "checkpoints/osa/s22/fixture"
    (root / "cells").mkdir(parents=True)
    manifest = {"protocol_sha256": "b" * 64}
    msha, qsha = "a" * 64, "c" * 64
    binding = {"repair": "osa", "seed": "s22", "attempt": "fixture", "protocol_sha256": "b" * 64,
               "frozen_start_sha256": "d" * 64, "schedule_sha256": "e" * 64}
    log = {"max_step": 20, "step_losses": list(range(20)), "integrity_flags": [], "eff_batch_size": 16,
           "completed_observation_steps": [0, 2, 5, 10, 20], "initial_train_fresh_sha256": "f" * 64}
    def save(name, value): (root / name).write_text(json.dumps(value))
    snapshots, cells = {}, {}
    for step in STEPS:
        path = root / f"step{step}.pt"
        path.write_bytes(f"fixture tensor bytes {step}".encode())
        snap = {"binding": binding, "step": step, "dtype": "torch.float32", "expected_tensor_count": 672,
                "tensor_shapes": {str(i): [1] for i in range(672)}, "bytes": path.stat().st_size,
                "checkpoint_sha256": sha(path), "observation": {"initial_train_fresh_sha256": "f" * 64,
                "losses_so_far": log["step_losses"][:step], "schedule_cursor": step * 16}}
        snapshots[str(step)] = snap
        save(f"step{step}.json", snap)
        for mode in MODES:
            cid = Cell("osa", "s22", step, mode).id
            record = {"binding": {"checkpoint_sha256": sha(path), "frozen_start_sha256": "d" * 64}}
            record["content_sha256"] = canonical_sha(record)
            cells[cid] = record
            save(f"cells/{cid}.json", record)
    complete = {"binding": binding, "training_log": log, "snapshots": snapshots,
                "evaluation_reload_only": True, "training_resume_supported": False}
    save("complete.json", complete)
    save("phase_receipt.json", {**complete, "context": {"manifest_sha256": msha, "protocol_sha256": "b" * 64,
                 "phase": "pilot", "smoke": False, "question_sha256": qsha}})
    save("step0_engineering.json", {mode: {"token_identity": True, "max_abs_logit_difference": 0,
        "logit_check_scope": "prompt_plus_entire_generated_assistant_prefix",
        "checked_prefix_lengths": [{"id": str(i), "prompt_tokens": 2, "generated_tokens": 3, "checked_tokens": 5} for i in range(3)]}
                                     for mode in ("orth_control", "frozen_signal")})
    for step in (0, 2, 5, 10, 20):
        save(f"geometry_step{step}.json", {"binding": {"manifest_sha256": msha, "repair": "osa", "seed": "s22",
                                                       "step": step, "attempt": "fixture", "smoke": False}})
    row = {"relative_root": str(root.relative_to(tmp_path)), "binding": binding, "complete_sha256": sha(root / "complete.json")}
    return root, row, dict(repair="osa", manifest=manifest, manifest_sha=msha, cells=cells, pilot_question_sha=qsha)


def test_retained_gate_checks_saved_bytes_and_continuous_history(tmp_path):
    root, row, kwargs = retained_fixture(tmp_path)
    inventory, log = validate_retained(tmp_path, row, **kwargs)
    assert set(inventory["artifacts"]) >= {"step5.pt", "step10.pt", "step20.pt", "geometry_step2.json"}
    assert log["max_step"] == 20
    (root / "step10.pt").write_bytes(b"different saved snapshot")
    with pytest.raises(ValueError, match="checkpoint or sidecar changed"):
        validate_retained(tmp_path, row, **kwargs)


def test_retained_gate_rejects_incomplete_or_mixed_checkpoint_history(tmp_path):
    root, row, kwargs = retained_fixture(tmp_path)
    complete = json.loads((root / "complete.json").read_text())
    complete["snapshots"]["10"]["observation"]["losses_so_far"][0] += 1
    (root / "complete.json").write_text(json.dumps(complete))
    row["complete_sha256"] = sha(root / "complete.json")
    phase = json.loads((root / "phase_receipt.json").read_text())
    phase.update(complete)
    (root / "phase_receipt.json").write_text(json.dumps(phase))
    with pytest.raises(ValueError, match="continuous trajectory"):
        validate_retained(tmp_path, row, **kwargs)
