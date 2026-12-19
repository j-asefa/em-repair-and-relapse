import json
import pytest
from prepare_scoring_recovery import prepare
from recovery_accounting import validate_cap


def test_multiple_uncertain_calls_and_chained_recovery_preserve_all_charges(tmp_path):
    source = tmp_path / "spend.json"
    doc = {"cap_usd": 10., "provenance": {"stage": "fixture"}, "attempts": {
        "done": {"status": "settled", "reserved_usd": .2, "usage_cost_usd": .1, "row": {"score": 80}},
        "one": {"status": "unknown", "reserved_usd": .4},
        "two": {"status": "reserved", "reserved_usd": .6}}}
    source.write_text(json.dumps(doc))
    original = source.read_bytes()
    first = tmp_path / "recovery1"
    rec = prepare(source, first, stage_cap=10, recovery_id="r1", owner_authorization="owner-approved-retries")
    assert rec["new_cap_usd"] == 9 and rec["cumulative_external_reserve_usd"] == 1
    assert validate_cap(first, 10, 9, 1) == (9, 1)
    assert source.read_bytes() == original
    recovered = json.loads((first / "spend.json").read_text())
    assert recovered["attempts"] == {"done": doc["attempts"]["done"]}
    recovered["attempts"]["third"] = {"status": "unknown", "reserved_usd": .3}
    (first / "spend.json").write_text(json.dumps(recovered))
    second = tmp_path / "recovery2"
    rec2 = prepare(first / "spend.json", second, stage_cap=10, recovery_id="r2", owner_authorization="owner-approved-retries")
    assert rec2["new_cap_usd"] == 8.7 and rec2["cumulative_external_reserve_usd"] == 1.3
    assert validate_cap(second, 10, 8.7, 1.3) == (8.7, 1.3)
    with pytest.raises(ValueError): validate_cap(second, 10, 8.7, .3)
    assert source.read_bytes() == original


def test_recovery_cannot_increase_cap_or_overwrite_previous_attempt(tmp_path):
    p = tmp_path / "spend.json"
    p.write_text(json.dumps({"cap_usd": 11, "provenance": {}, "attempts": {"u": {"status": "unknown", "reserved_usd": .1}}}))
    with pytest.raises(ValueError): prepare(p, tmp_path / "new", stage_cap=10, recovery_id="r", owner_authorization="approved")
    assert not (tmp_path / "new").exists()
