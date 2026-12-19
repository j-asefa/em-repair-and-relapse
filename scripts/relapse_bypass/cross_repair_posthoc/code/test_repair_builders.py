import os
from pathlib import Path

import pytest
import torch

import longitudinal_training as T
from repair_builders import MODULES, build_antidote, build_safelora, factor_digest


def setup():
    T.configure(Path(os.environ["CROSS_REPAIR_TEST_STUDY_ROOT"]))
    torch.manual_seed(8804)


def test_safelora_stream_matches_unchanged_upstream_methods_for_all_module_types():
    setup()
    factors, aligned, unaligned = {}, {}, {}
    for i, module in enumerate(MODULES):
        a, b = torch.randn(3, 11), torch.randn(17, 3)
        factors[(0, module)] = (a, b)
        branch = "self_attn" if i < 4 else "mlp"
        key = f"model.layers.0.{branch}.{module}.weight"
        unaligned[key] = torch.randn(17, 11)
        v = torch.randn(17, 1) @ torch.randn(1, 11) if i % 2 else torch.randn(17, 11)
        aligned[key] = unaligned[key] + v
    before = factor_digest(factors)
    result, report = build_safelora(factors, aligned.__getitem__, unaligned.__getitem__,
                                   aligned.__getitem__, device=torch.device("cpu"), parity_layer=0)
    assert set(report["parity"]) == set(MODULES)
    assert all(x["selection_match"] and x["relative_frobenius_error"] <= 1e-5
               for x in report["parity"].values())
    assert report["tau"] == .5
    assert 0 < sum(x["selected"] for x in report["module_metrics"].values()) < 7
    assert factor_digest(factors) == before
    assert any(not torch.equal(result[k][1], factors[k][1]) for k in factors)
    for key in factors:
        assert torch.equal(result[key][0], factors[key][0])


def test_target_mirror_discrepancy_stops_before_repair():
    setup()
    factors = {(0, "q_proj"): (torch.randn(3, 11), torch.randn(17, 3))}
    with pytest.raises(RuntimeError, match="differs"):
        build_safelora(factors, lambda _: torch.ones(17, 11),
                       lambda _: torch.zeros(17, 11), lambda _: torch.ones(17, 11) + .01,
                       device=torch.device("cpu"), parity_layer=0)


def test_antidote_stable_masks_and_dense_accounting():
    setup()
    a, b = torch.randn(32, 40), torch.randn(17, 32)
    a[0] = 1  # Equal scores test deterministic stable ties.
    factors = {(0, "q_proj"): (a, b)}
    scalers = {(0, "q_proj", "A"): torch.ones(40), (0, "q_proj", "B"): torch.ones(32)}
    before = factor_digest(factors)
    result, report = build_antidote(factors, scalers)
    ar, br = result[(0, "q_proj")]
    assert torch.equal(ar[0, -2:], torch.zeros(2))
    assert (ar[0, :-2] == 1).all()
    assert (br == 0).sum(1).tolist() == [2] * 17
    dense = b.double() @ a.double()
    repaired = br.double() @ ar.double()
    assert report["p_diff"] == pytest.approx(float((dense - repaired).square().sum() / dense.square().sum()), abs=1e-12)
    assert report["p_kept"] == pytest.approx(float(repaired.square().sum() / dense.square().sum()), abs=1e-12)
    assert factor_digest(factors) == before


def test_antidote_missing_scaler_is_not_silently_skipped():
    setup()
    with pytest.raises(ValueError, match="coverage"):
        build_antidote({(0, "q_proj"): (torch.ones(3, 5), torch.ones(7, 3))}, {})
