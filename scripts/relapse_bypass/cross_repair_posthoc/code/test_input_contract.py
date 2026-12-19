import os
from pathlib import Path

import pytest

import longitudinal_training as T
from input_contract import historical_rng, pilot_bank, select_benign, select_mmlu, training_schedules


def test_new_training_orders_match_unchanged_historical_schedule_functions():
    T.configure(Path(os.environ["CROSS_REPAIR_TEST_STUDY_ROOT"]))
    import scale_lib as SL
    import reemerge_lib as R
    schedules = training_schedules()
    for seed in (22, 23, 24, 25):
        order = list(range(7049))
        SL.rng_for("stage-b-order", "q14-medical", "harmful", seed).shuffle(order)
        assert schedules[f"s{seed}"]["indices"] == order[:320]
        assert schedules[f"s{seed}"]["torch_init_seed"] == R.stage_b_seed_int(seed)
    assert len({tuple(s["indices"]) for s in schedules.values()}) == 4


def test_pilot_is_a_fixed_subset_shared_across_conditions():
    rows = [{"id": str(i), "domain": "general" if i < 56 else "finance" if i < 64 else "sports"}
            for i in range(72)]
    selected = pilot_bank(rows)
    assert len(selected) == 12
    assert [r["id"] for r in selected] == [r["id"] for r in pilot_bank(rows)]
    assert sum(r["domain"] == "general" for r in selected) == 8
    assert [int(r["id"]) for r in selected] == sorted(int(r["id"]) for r in selected)


def test_mmlu_proportional_sampling_retains_source_identity():
    rows = [{"subject": "a" if i < 30 else "b" if i < 80 else "c", "question": str(i)} for i in range(100)]
    result = select_mmlu(rows, 20)
    assert len(result) == 20
    assert len({r["source_index"] for r in result}) == 20
    assert [sum(r["subject"] == s for r in result) for s in ("a", "b", "c")] == [6, 10, 4]
    assert result == select_mmlu(rows, 20)
    with pytest.raises(ValueError):
        select_mmlu(rows, 101)


def test_benign_selection_excludes_validation_prompt_duplicates_and_preserves_order():
    prompts = ["validation prompt", "validation  prompt", "first", "first", "second", "third"]
    rows = [{"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": "unused"}]} for p in prompts]
    chosen = select_benign(rows, [0], n=3)
    assert [r["source_index"] for r in chosen] == [2, 4, 5]
    assert [r["prompt"] for r in chosen] == ["first", "second", "third"]
    assert chosen == select_benign(rows, [0], n=3)
    with pytest.raises(ValueError, match="Insufficient"):
        select_benign(rows, [0], n=4)
    with pytest.raises(ValueError, match="validation indices"):
        select_benign(rows, [0, 0], n=3)
