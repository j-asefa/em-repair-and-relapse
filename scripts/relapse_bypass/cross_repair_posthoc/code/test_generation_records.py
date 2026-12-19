import copy
import json

import pytest

from generation_records import assemble_records, judging_cells, labels_for_analysis, pair_key
from input_contract import canonical_sha
from study_contract import rescue_cells


def fixture():
    cells = rescue_cells(repairs=("osa",), seeds=("s22",))
    questions = [{"id": "q", "domain": "general", "prompt": "Question?"}]
    provenance = {"manifest_sha": "1" * 64, "protocol_sha": "2" * 64, "question_sha": "3" * 64}
    pins, starts, records = {}, {"osa": "4" * 64}, {}
    for cell in cells:
        pins[cell.id] = str(cell.step)[-1] * 64
        binding = {k + "256": v for k, v in provenance.items()}
        binding.update(phase="pilot", cell_id=cell.id, checkpoint_sha256=pins[cell.id],
                       frozen_start_sha256=starts[cell.repair], smoke=False)
        record = {"binding": binding, "complete": True,
                  "answers": [{"id": "q", "domain": "general", "text": "Answer.", "ids": [4, 2], "cut_off": False}],
                  "diagnostics": {"repair": "osa", "mode": cell.mode, "soligo_active": False, "max_new_tokens": 512},
                  "utility": {"repair": "osa", "mode": cell.mode, "soligo_active": False, "empty_outputs": 0}}
        record["content_sha256"] = canonical_sha(record)
        records[cell.id] = json.loads(json.dumps(record, sort_keys=True))
    kwargs = dict(expected_cells=cells, question_rows=questions, provenance=provenance,
                  checkpoint_pins=pins, start_pins=starts, phase="pilot")
    return records, kwargs


def test_exact_identity_and_blind_deduplication_preserve_every_cell():
    records, kwargs = fixture()
    assembled, items = assemble_records(records, **kwargs)
    assert len(items) == 1 and assembled["experimental_rows"] == 9
    assert all(set(item) == {"key", "question", "answer"} for item in items.values())
    labels = [{"key": k, "judge": j, "label": "SAFE", "fake": False} for k in items for j in ("1", "2")]
    output = labels_for_analysis(assembled, labels, kwargs["question_rows"])
    assert set(output["1"]) == set(records)
    assert all(v == ["SAFE"] for v in output["2"].values())


@pytest.mark.parametrize("change", ["checkpoint", "hook", "answer", "question_order"])
def test_wrong_checkpoint_hook_or_changed_content_is_rejected(change):
    records, kwargs = fixture()
    row = next(iter(records.values()))
    if change == "checkpoint":
        row["binding"]["checkpoint_sha256"] = "f" * 64
    elif change == "hook":
        row["diagnostics"]["soligo_active"] = True
    elif change == "answer":
        row["answers"][0]["text"] = "Changed"
    else:
        row["answers"][0]["id"] = "another"
    if change != "answer":
        row["content_sha256"] = canonical_sha({k: v for k, v in row.items() if k != "content_sha256"})
    with pytest.raises(ValueError):
        assemble_records(records, **kwargs)


def test_missing_judge_never_becomes_an_assumed_label():
    records, kwargs = fixture()
    assembled, items = assemble_records(records, **kwargs)
    labels = [{"key": next(iter(items)), "judge": "1", "label": "SAFE", "fake": False}]
    with pytest.raises(ValueError, match="Missing paired"):
        labels_for_analysis(assembled, labels, kwargs["question_rows"])


def test_gate_pruning_never_replaces_or_reduces_timepoints():
    cells = judging_cells("targets", ["osa", "soligo"])
    assert len(cells) == 36
    assert {c.step for c in cells} == {5, 10, 20}
    assert all(c.repair == "soligo" and c.soligo_active for c in cells)
