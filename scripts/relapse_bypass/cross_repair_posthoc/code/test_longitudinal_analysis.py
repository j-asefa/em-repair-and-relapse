import numpy as np
import pytest

from longitudinal_analysis import PairedResampler, analyze_curves, difference
from study_contract import anchors, rescue_cells


def test_relapse_and_rescue_are_measured_at_each_point():
    labels = {cell.id: ["SAFE"] * 8 for cell in anchors()}
    for cell in rescue_cells():
        safe = 8 if cell.mode == "frozen_signal" else {5: 6, 10: 4, 20: 2}[cell.step]
        labels[cell.id] = ["SAFE"] * safe + ["UNSAFE"] * (8 - safe)
    result = analyze_curves(labels, draws=200)
    for repair in result["repairs"].values():
        assert repair["step0"]["SAFE"]["estimate_pp"] == 100
        for step, expected_loss in [(5, 25), (10, 50), (20, 75)]:
            item = repair["steps"][str(step)]
            assert item["contrasts"]["SAFE"]["relapse"]["estimate_pp"] == -expected_loss
            assert item["contrasts"]["UNSAFE"]["relapse"]["estimate_pp"] == expected_loss
            assert item["contrasts"]["SAFE"]["rescue_gain"]["estimate_pp"] == expected_loss
            assert item["contrasts"]["SAFE"]["rescue_specificity"]["estimate_pp"] == expected_loss
            assert item["contrasts"]["SAFE"]["restoration_gap"]["estimate_pp"] == 0


def test_seedless_anchor_pairing_cancels_exactly():
    rs = PairedResampler(8, draws=200)
    anchor = np.array([[1, 0, 0, 1, 1, 0, 1, 0]])
    stats = difference(rs.stats(np.repeat(anchor, 4, axis=0)), rs.stats(anchor))
    assert stats[0] == 0
    assert np.array_equal(stats[1], np.zeros(4))
    assert np.array_equal(stats[2], np.zeros(200))


def test_missing_timepoint_does_not_silently_shrink_curve():
    labels = {c.id: ["SAFE"] for c in (*anchors(), *rescue_cells()) if c.step != 10}
    with pytest.raises(ValueError, match="Incomplete"):
        analyze_curves(labels, draws=200)
