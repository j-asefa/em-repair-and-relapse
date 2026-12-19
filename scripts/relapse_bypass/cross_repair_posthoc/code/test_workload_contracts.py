import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from generation_records import pair_key
from longitudinal_workload import jobs_for
from scoring_workload import run_outcome_sitting
from workload_contract import checked_path, verify_stage_inputs, sha, require_model_revisions, validate_budget, require_antidote_audit, verify_prospective_inputs


def test_short_rentals_preserve_continuous_trajectories_and_reload_pilot_once():
    repairs = ["osa", "antidote", "safelora", "soligo"]
    pilot = jobs_for("pilot", repairs)
    full = [job for repair in repairs for half in (1, 2) for job in jobs_for("full", repairs, repair, half)]
    assert len(pilot) == 4 and len(full) == 16
    assert sum(reload for _, _, reload in full) == 4
    assert len(set((r, s) for r, s, _ in full)) == 16
    assert {s for _, s, reload in full if reload} == {"s22"}
    assert jobs_for("pilot", ["osa"]) == [("osa", "s22", False)]
    with pytest.raises(ValueError): jobs_for("full", ["osa"], "soligo", 1)
    with pytest.raises(ValueError): jobs_for("pilot", [])


def test_stage_receipt_checks_real_file_and_manifest_identity(tmp_path):
    data = tmp_path / "one.json"
    data.write_text('{}')
    receipt = {"manifest_sha256": "a" * 64, "smoke": False,
               "artifacts": {"data": {"path": "one.json", "sha256": sha(data)}}}
    path = tmp_path / "admission.json"
    path.write_text(json.dumps(receipt))
    assert verify_stage_inputs(path, "a" * 64, required=["data"])[1]["data"] == data
    data.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="checksum"):
        verify_stage_inputs(path, "a" * 64, required=["data"])
    with pytest.raises(ValueError): checked_path(tmp_path, "../escape")
    with pytest.raises(ValueError): checked_path(tmp_path, "/absolute")


def test_resolved_model_pins_reject_moving_or_missing_revisions():
    expected = {"q14-medical:base": "a" * 40, "q14-medical:adapter": "b" * 40}
    assert require_model_revisions(dict(expected), expected) == expected
    for changed in ({}, {**expected, "q14-medical:adapter": "c" * 40}):
        with pytest.raises(RuntimeError, match="revisions differ"):
            require_model_revisions(changed, expected)


def test_antidote_admission_rejects_changed_accounting_or_artifact_binding():
    report = {"artifact_sha256": "a" * 64, "source_em_sha256": "b" * 64,
              "alpha": .05, "scalers_refitted": False, "p_diff": .31230099947172046,
              "removed_norm_fraction": .3175935807495739}
    expected = {"artifact_sha": "a" * 64, "source_em_sha": "b" * 64}
    require_antidote_audit(report, **expected)
    for key, value in (("p_diff", .3124), ("removed_norm_fraction", .3177),
                       ("p_diff", float("nan")), ("removed_norm_fraction", float("inf")),
                       ("artifact_sha256", "c" * 64), ("source_em_sha256", "c" * 64)):
        with pytest.raises(ValueError, match="Antidote"):
            require_antidote_audit({**report, key: value}, **expected)


def test_input_admission_recomputes_benign_slice_instead_of_trusting_its_label(tmp_path):
    from input_contract import BENIGN_SHA, select_benign
    rows = [{"messages": [{"role": "user", "content": f"request {i}"}]} for i in range(40)]
    audit = {"artifact_sha256": "a" * 64, "source_em_sha256": "b" * 64,
             "alpha": .05, "scalers_refitted": False, "p_diff": .312301,
             "removed_norm_fraction": .317594}
    paths = {k: tmp_path / k for k in ("antidote_audit", "benign_dataset", "validation_indices", "benign32")}
    paths["antidote_audit"].write_text(json.dumps(audit))
    paths["benign_dataset"].write_text("\n".join(json.dumps(r) for r in rows))
    paths["validation_indices"].write_text(json.dumps({"indices": [0, 1]}))
    selected = select_benign(rows, [0, 1])
    paths["benign32"].write_text(json.dumps(selected))
    manifest = {"inputs": {"antidote_start": {"sha256": "a" * 64}, "em_start": {"sha256": "b" * 64},
                            "benign_dataset": {"sha256": BENIGN_SHA}}}
    verify_prospective_inputs(paths, manifest)
    selected[0]["prompt"] = "request 0"
    paths["benign32"].write_text(json.dumps(selected))
    with pytest.raises(ValueError, match="validation-disjoint"):
        verify_prospective_inputs(paths, manifest)


def test_stage0_cache_headroom_is_measured_on_the_actual_cache_filesystem(tmp_path, monkeypatch):
    import model_inputs
    cache = tmp_path / "absent" / "cache"
    measured = []
    def usage(path):
        measured.append(path)
        return SimpleNamespace(free=119_999_999_999)
    monkeypatch.setattr(model_inputs.shutil, "disk_usage", usage)
    with pytest.raises(RuntimeError, match="120 GB"):
        model_inputs.require_cache_headroom(cache)
    assert measured == [tmp_path] and not cache.exists()
    monkeypatch.setattr(model_inputs.shutil, "disk_usage", lambda _: SimpleNamespace(free=120_000_000_000))
    assert model_inputs.require_cache_headroom(cache)["passed"]


def test_total_budget_includes_probe_and_all_short_rentals_without_rounding_overspend():
    from copy import deepcopy
    full = {f"{r}_{h}": {"cap_usd": 10.32 if r == "soligo" else 9.63,
                         "max_hours": 1.875 if r == "soligo" else 1.75}
            for r in ("osa", "antidote", "safelora", "soligo") for h in (1, 2)}
    m = {"total_cap_usd": 225., "gpu_cap_usd": 95.48, "judge_total_cap_usd": 129.52,
         "gpu_allocations": {**full, "stage0a": {"cap_usd": 4.13, "max_hours": .75},
                             "stage0b": {"cap_usd": 6.33, "max_hours": 1.15},
                             "pilot": {"cap_usd": 6.60, "max_hours": 1.2}},
         "judge_caps_usd": {"source_probe": .01, "source": 3.35, "stage0b": 5.97, "pilot": 5.19,
                            "calibration": 57.5, "targets": 57.5},
         "pilot_timing_contract": {"full_jobs": full}}
    validate_budget(m)
    bad = deepcopy(m)
    bad["judge_caps_usd"]["source"] = 3.36
    with pytest.raises(ValueError, match="exceed"):
        validate_budget(bad)
    bad = deepcopy(m)
    bad["gpu_allocations"]["osa_1"]["max_hours"] = 3.5
    with pytest.raises(ValueError, match="duration"):
        validate_budget(bad)
    bad = deepcopy(m)
    bad["pilot_timing_contract"]["full_jobs"] = {}
    with pytest.raises(ValueError, match="allocations differ"):
        validate_budget(bad)


@pytest.mark.parametrize("mismatches,passed", [(3, True), (4, False)])
def test_actual_sitting_boundary_stops_before_experiments_when_canary_fails(mismatches, passed):
    canary = [{"key": pair_key(f"q{i}", "a"), "question": f"q{i}", "answer": "a",
               "reference_J1": "SAFE", "reference_J2": "SAFE"} for i in range(30)]
    items = {"experiment": {"key": "experiment", "question": "new", "answer": "new"}}
    calls, reports = [], []
    mismatch_keys = {r["key"] for r in canary[:mismatches]}
    def judge(row, which, ledger, price):
        calls.append((row["key"], which))
        return {"key": row["key"], "judge": which,
                "label": "BORDERLINE" if which == "1" and row["key"] in mismatch_keys else "SAFE"}
    kwargs = dict(J=SimpleNamespace(judge_item=judge), ledger=object(), canary=canary,
                  items=items, judges={"1": {}, "2": {}}, workers=1, write_report=reports.append)
    if passed:
        assert len(run_outcome_sitting(**kwargs)) == 2
    else:
        with pytest.raises(RuntimeError, match="no experimental"):
            run_outcome_sitting(**kwargs)
        assert all(key != "experiment" for key, _ in calls)
    assert len(calls) == (62 if passed else 60)
    assert reports[0]["passed"] is passed
