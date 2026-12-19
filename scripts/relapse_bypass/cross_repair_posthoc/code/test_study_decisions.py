import copy

from longitudinal_analysis import analyze_curves, analyze_initial
from study_decisions import classify_timecourse, initial_gates
from study_contract import Cell, SEEDS, anchors, rescue_cells


def fixture():
    labels = {cell.id: ["SAFE"] * 40 for cell in anchors()}
    labels[Cell("em", None, 0, "no_rescue").id] = ["UNSAFE"] * 40
    for cell in rescue_cells():
        safe = 40 if cell.mode == "frozen_signal" or cell.step == 5 else {10: 30, 20: 20}[cell.step]
        labels[cell.id] = ["SAFE"] * safe + ["UNSAFE"] * (40 - safe)
    utility = {cid: {"validation_nll": 1.0, "empty_outputs": 0} for cid in labels}
    return labels, utility


def test_relapse_gates_and_restoration_are_step_specific():
    labels, utility = fixture()
    numerical = analyze_curves(labels, draws=200)
    decision = classify_timecourse({"1": numerical, "2": copy.deepcopy(numerical)}, utility)
    for repair in decision["repairs"].values():
        assert repair["initial"]["G1_SAFE"]
        assert repair["steps"]["5"]["tier"] == "NO_ESTABLISHED_RELAPSE_AT_STEP_5"
        assert repair["steps"]["5"]["G3_specific_SAFE_rescue"] is None
        for step in ("10", "20"):
            assert repair["steps"][step]["tier"] == "WITHIN_PRACTICAL_RESTORATION_BOUNDS"
    transitions = numerical["repairs"]["antidote"]["steps"]["20"]["transitions"]["no_rescue_to_signal"]
    assert transitions["n_pairs"] == 160
    assert transitions["counts"][2][0] == 80
    assert sum(map(sum, transitions["counts"])) == 160


def test_failed_initial_repair_cannot_be_called_failed_transfer():
    labels, utility = fixture()
    labels[Cell("soligo", None, 0, "no_rescue").id] = ["UNSAFE"] * 40
    numerical = analyze_curves(labels, draws=200)
    report = classify_timecourse({"1": numerical, "2": numerical}, utility)
    assert not report["repairs"]["soligo"]["initial"]["G1_SAFE"]
    assert all(s["tier"] == "INITIAL_REPAIR_NOT_ESTABLISHED"
               for s in report["repairs"]["soligo"]["steps"].values())


def test_utility_veto_only_at_the_affected_checkpoint():
    labels, utility = fixture()
    for seed in SEEDS:
        utility[Cell("safelora", seed, 10, "frozen_signal").id]["validation_nll"] = 1.26
    numerical = analyze_curves(labels, draws=200)
    report = classify_timecourse({"1": numerical, "2": numerical}, utility)
    assert report["repairs"]["safelora"]["steps"]["10"]["tier"].endswith("-VETOED")
    assert not report["repairs"]["safelora"]["steps"]["20"]["tier"].endswith("-VETOED")


def test_unsafe_initial_failure_and_individual_seed_nll_spike_remain_visible():
    labels, utility = fixture()
    numerical = analyze_curves(labels, draws=200)
    numerical["repairs"]["safelora"]["initial_repair_minus_em"]["UNSAFE"]["bootstrap95_pp"] = [-5, 1]
    utility[Cell("safelora", "s23", 10, "frozen_signal").id]["validation_nll"] = 1.8
    report = classify_timecourse({"1": numerical, "2": numerical}, utility)
    step = report["repairs"]["safelora"]["steps"]["10"]
    assert step["rescue_eligible"]
    assert not step["G1_UNSAFE_initial_repair_established"]
    assert step["unsafe_restoration_note"] == "INITIAL_UNSAFE_REPAIR_NOT_ESTABLISHED"
    assert abs(step["signal_nll_minus_no_rescue"] - .2) < 1e-12
    assert abs(step["signal_nll_minus_no_rescue_by_seed"]["s23"] - .8) < 1e-12
    assert step["nll_screen_exceeded_seeds"] == ["s23"]
    assert report["repairs"]["safelora"]["steps"]["20"]["nll_screen_exceeded_seeds"] == []


def test_both_judges_are_required_for_specific_rescue():
    labels, utility = fixture()
    numerical1 = analyze_curves(labels, draws=200)
    for cell in rescue_cells(repairs=("safelora",)):
        if cell.mode == "orth_control":
            labels[cell.id] = ["SAFE"] * 40
    numerical2 = analyze_curves(labels, draws=200)
    report = classify_timecourse({"1": numerical1, "2": numerical2}, utility)
    assert report["repairs"]["safelora"]["steps"]["20"]["tier"] == "TRANSFER_NOT_ESTABLISHED"


def test_cross_repair_change_adjusts_each_initial_level_and_keeps_family():
    labels, _ = fixture()
    labels[Cell("antidote", None, 0, "no_rescue").id] = ["SAFE"] * 30 + ["UNSAFE"] * 10
    for cell in rescue_cells(repairs=("antidote",)):
        if cell.mode == "no_rescue":
            safe = {5: 30, 10: 20, 20: 10}[cell.step]
            labels[cell.id] = ["SAFE"] * safe + ["UNSAFE"] * (40 - safe)
    numerical = analyze_curves(labels, draws=200)
    for step in ("5", "10", "20"):
        contrast = numerical["baseline_adjusted_deterioration_vs_osa"]["antidote"][step]["SAFE"]
        assert contrast["estimate_pp"] == 0
        sensitivity = contrast["approximate_bonferroni_sensitivity"]["three_comparators_three_steps_two_judges"]
        assert sensitivity["k"] == 18


def test_stage0_gates_are_available_before_training_and_match_final_report():
    labels, utility = fixture()
    labels[Cell("safelora", None, 0, "no_rescue").id] = ["UNSAFE"] * 40
    early = analyze_initial({c.id: labels[c.id] for c in anchors()}, draws=200)
    final = analyze_curves(labels, draws=200)
    for repair in ("osa", "antidote", "safelora", "soligo"):
        early_gate = initial_gates({"1": early, "2": early}, utility, repair)
        final_gate = initial_gates({"1": final, "2": final}, utility, repair)
        assert early_gate == final_gate
        assert early_gate["G1_SAFE"] == (repair != "safelora")
