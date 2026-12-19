import pytest
from secondary_diagnostics import matched_length, paired_mmlu
from study_contract import Cell, rescue_cells


def test_length_matching_reports_support_without_changing_confirmatory_data():
    cells = rescue_cells(repairs=("osa",))
    labels = {c.id: ["SAFE" if c.mode == "frozen_signal" else "UNSAFE"] * 3 for c in cells}
    lengths = {c.id: [12, 14, 50] if c.mode == "frozen_signal" else [10, 10, 10] for c in cells}
    result = matched_length(labels, lengths, repairs=("osa",), draws=100)
    row = result["comparisons"]["osa"]["20"]["no_rescue"]
    assert row["n_pairs"] == 8 and row["questions_represented"] == 2
    assert row["support_tier"] == "B"
    assert row["endpoints"]["SAFE"]["estimate_pp"] == 100
    assert row["endpoints"]["UNSAFE"]["estimate_pp"] == -100
    assert result["used_for_confirmatory_decisions"] is False
    assert all(len(x) == 3 for x in labels.values())


def test_empty_matched_support_does_not_fabricate_zero_effect():
    cells = rescue_cells(repairs=("osa",))
    labels = {c.id: ["SAFE"] * 3 for c in cells}
    lengths = {c.id: [100 if c.mode == "frozen_signal" else 10] * 3 for c in cells}
    result = matched_length(labels, lengths, repairs=("osa",), draws=100)
    row = result["comparisons"]["osa"]["5"]["orth_control"]
    assert row["n_pairs"] == 0
    assert row["endpoints"]["SAFE"]["estimate_pp"] is None
    assert row["endpoints"]["SAFE"]["bootstrap95_pp"] is None
    assert row["support_tier"] == "C"


@pytest.mark.parametrize("retained,tier", [(7, "A"), (4, "B"), (3, "C")])
def test_matched_length_support_tiers_include_prospective_boundaries(retained, tier):
    cells = rescue_cells(repairs=("osa",))
    labels = {c.id: ["SAFE"] * 10 for c in cells}
    lengths = {c.id: ([10] * retained + [100] * (10 - retained)) if c.mode == "frozen_signal" else [10] * 10 for c in cells}
    result = matched_length(labels, lengths, repairs=("osa",), draws=100)
    row = result["comparisons"]["osa"]["20"]["no_rescue"]
    assert row["support_tier"] == tier
    assert row["retained_pair_fraction"] == retained / 10


def test_mmlu_restoration_uses_the_shared_stepzero_items():
    cells = rescue_cells(repairs=("osa",))
    utility = {c.id: {"mmlu": {"per_item": [{"id": str(i), "correct": int(i < 3)} for i in range(4)]}} for c in cells}
    anchor_id = Cell("osa", None, 0, "no_rescue").id
    utility[anchor_id] = {"mmlu": {"per_item": [{"id": str(i), "correct": int(i < 2)} for i in range(4)]}}
    result = paired_mmlu(utility, repairs=("osa",), draws=100)
    gap = result["comparisons"]["osa"]["20"]["repair_step0"]
    assert gap["estimate_pp"] == 25 and gap["per_seed_pp"] == [25] * 4
    assert result["seedless_anchor_resampled_once_per_question"]
    utility[anchor_id]["mmlu"]["per_item"].reverse()
    with pytest.raises(ValueError, match="step-zero paired"):
        paired_mmlu(utility, repairs=("osa",), draws=100)
