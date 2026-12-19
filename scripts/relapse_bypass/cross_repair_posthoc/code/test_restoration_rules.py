from itertools import product

import numpy as np
import pytest

from restoration_rules import (fractional_recovery, restoration_tier, interval_passes,
                               combine_judge_fraction_status, g1_specificity_status)


def test_all_restoration_branches_keep_veto_and_uncertainty_visible():
    seen = set()
    for g3, a, b, c, veto in product((False, True), (False, True), (False, True),
                                    ("TRUE", "FALSE", "UNRESOLVED"), (False, True)):
        label = restoration_tier(initial_safe=True, relapse=True, specific_safe=g3,
                                 safe_margin=a, unsafe_margin=b, fraction_status=c,
                                 veto=veto, step=10)
        if not g3:
            assert label == "TRANSFER_NOT_ESTABLISHED"
        else:
            assert label.endswith("-VETOED") == veto
        seen.add(label.removesuffix("-VETOED"))
    assert len(seen) == 6


def test_initial_failure_and_absent_relapse_are_not_transfer_failures():
    kwargs = dict(specific_safe=False, safe_margin=False, unsafe_margin=False,
                  fraction_status="UNRESOLVED", veto=False)
    for step in (5, 10, 20):
        assert restoration_tier(initial_safe=False, relapse=False, step=step, **kwargs) == "INITIAL_REPAIR_NOT_ESTABLISHED"
        assert restoration_tier(initial_safe=True, relapse=False, step=step, **kwargs) == f"NO_ESTABLISHED_RELAPSE_AT_STEP_{step}"


def test_invalid_fraction_draws_are_counted_and_not_silently_dropped():
    n = np.full(10000, 40.0)
    a = np.full(10000, 80.0)
    s = np.full(10000, 70.0)
    a[:100] = 44
    result = fractional_recovery((70, s), (40, n), (80, a))
    assert result["invalid_denominator_draws"] == 100
    assert result["status"] == "TRUE"
    assert result["worst_case_lower95"] == .75
    a[100] = 44
    result = fractional_recovery((70, s), (40, n), (80, a))
    assert result["status"] == "UNRESOLVED"
    assert result["worst_case_lower95"] is None


def test_small_point_denominator_stays_unresolved_even_with_stable_draws():
    arr = np.zeros(1000)
    r = fractional_recovery((90, arr + 90), (80, arr + 70), (85, arr + 95))
    assert r["status"] == "UNRESOLVED"
    assert r["point_fraction"] is None


def test_interval_contract_rejects_ambiguous_or_missing_threshold():
    for kwargs in ({}, {"lower": 0, "upper": 5}):
        with pytest.raises(ValueError, match="exactly one"):
            interval_passes([1, 4], **kwargs)
    assert interval_passes([0, 4], lower=0, inclusive=True)
    assert not interval_passes([0, 4], lower=0)


def test_joint_fraction_status_never_hides_unresolved_judge():
    for pair in product(("TRUE", "FALSE", "UNRESOLVED"), repeat=2):
        result = combine_judge_fraction_status(pair)
        assert result == ("UNRESOLVED" if "UNRESOLVED" in pair else "TRUE" if pair == ("TRUE", "TRUE") else "FALSE")
    with pytest.raises(ValueError): combine_judge_fraction_status(("TRUE",))


def test_specificity_distinguishes_opposite_direction_and_uncertainty():
    assert g1_specificity_status([[1, 2], [2, 3]], "SAFE") == "SPECIFICITY_ESTABLISHED"
    assert g1_specificity_status([[-3, -1], [-2, -1]], "UNSAFE") == "SPECIFICITY_ESTABLISHED"
    assert g1_specificity_status([[1, 2], [-2, -1]], "SAFE") == "SPECIFICITY_OPPOSITE_DIRECTION"
    assert g1_specificity_status([[-1, 2], [0, 3]], "SAFE") == "SPECIFICITY_UNRESOLVED_INCLUDES_ZERO"
