import torch
import pytest

from primary_operators import compose_soligo, derive_static


def test_historical_axis_is_preserved_and_control_is_orthogonal():
    signal = torch.tensor([1., 1., 0., 0.], dtype=torch.float32)
    q, c, audit = derive_static(signal, torch.tensor([1., 0., 1., 0.]))
    expected = signal.double() / signal.double().norm()
    assert torch.equal(q, expected)
    assert abs(float(q @ c)) < 1e-14
    assert audit["control_residual_norm"] > .5


def test_residual_rescue_preserves_soligo_projection_and_step_zero():
    g = torch.Generator().manual_seed(40)
    q, c, _ = derive_static(torch.randn(32, generator=g), torch.randn(32, generator=g))
    v = torch.randn(32, generator=g, dtype=torch.float64)
    v /= v.norm()
    qr, cr, audit = compose_soligo(q, c, v)
    x = torch.randn(4, 32, generator=g, dtype=torch.float64)
    h0 = torch.randn(4, 32, generator=g, dtype=torch.float64)
    x -= (x @ v)[:, None] * v
    h0 -= (h0 @ v)[:, None] * v
    for u in (qr, cr):
        out = x - ((x - h0) @ u)[:, None] * u
        assert float((out @ v).abs().max()) < 1e-14
        assert torch.equal(h0 - ((h0 - h0) @ u)[:, None] * u, h0)
    assert audit["signal_residual_norm"] > .1


def test_nearly_removed_primary_direction_stops_instead_of_refitting():
    q = torch.tensor([1., 0., 0.], dtype=torch.float64)
    c = torch.tensor([0., 1., 0.], dtype=torch.float64)
    with pytest.raises(ValueError, match="no refit"):
        compose_soligo(q, c, q)
