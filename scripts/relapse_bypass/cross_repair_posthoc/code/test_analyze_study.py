import json

import pytest

from analyze_study import full_report
from study_contract import Cell, REPAIRS, anchors, rescue_cells
from test_study_decisions import fixture


def inputs(failed):
    labels, utility = fixture()
    eligible = tuple(r for r in REPAIRS if r not in failed)
    for repair in failed:
        labels[Cell(repair, None, 0, "no_rescue").id] = ["UNSAFE"] * 40
    full_cells = rescue_cells(repairs=eligible) if eligible else ()
    expected = {c.id for c in (*anchors(), *full_cells)}
    labels = {k: v for k, v in labels.items() if k in expected}
    utility = {k: {**v, "mmlu": {"per_item": [{"id": str(i), "correct": 1} for i in range(4)]}}
               for k, v in utility.items() if k in expected}
    return {"1": labels, "2": dict(labels)}, utility, {k: [10] * 40 for k in labels}, eligible


def test_final_report_retains_failed_initial_repair_without_inventing_timecourse(tmp_path):
    data = inputs(("safelora",))
    report = full_report(*data, draws=200)
    path = tmp_path / "CROSS_REPAIR_RESULTS.json"
    path.write_text(json.dumps(report, allow_nan=False))
    saved = json.loads(path.read_text())
    assert set(saved["initial_gates_all_repairs"]) == set(REPAIRS)
    assert set(saved["decisions"]["repairs"]) == set(REPAIRS)
    excluded = saved["excluded_after_stage0b"]["safelora"]
    assert excluded["status"] == "INITIAL_REPAIR_NOT_ESTABLISHED"
    assert not excluded["longitudinal_data_collected"]
    assert all(not step["evaluated"] for step in excluded["steps"].values())
    assert "safelora" not in saved["judges"]["1"]["repairs"]
    assert "safelora" in saved["initial_judges_all_repairs"]["1"]["repairs"]


def test_all_initial_repairs_can_fail_with_an_explicit_complete_gate_report():
    report = full_report(*inputs(REPAIRS), draws=200)
    assert report["status"] == "STOPPED_AT_INITIAL_REPAIR_GATE"
    assert report["eligible_repairs"] == []
    assert set(report["excluded_after_stage0b"]) == set(REPAIRS)
    assert report["length_matched"] == {}


def test_full_analysis_rejects_an_arm_selection_different_from_initial_gates():
    labels, utility, lengths, eligible = inputs(("safelora",))
    with pytest.raises(ValueError, match="all-repair initial gates"):
        full_report(labels, utility, lengths, REPAIRS, draws=200)
