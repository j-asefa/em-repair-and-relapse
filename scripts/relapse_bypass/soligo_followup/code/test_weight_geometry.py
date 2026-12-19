import torch
import pytest
from weight_geometry import energy, inner, left_projection_energy, rank_one_projection_energy, summarize


def test_factored_geometry_matches_independent_dense_operations():
    gen = torch.Generator().manual_seed(174)
    a = torch.randn(3, 11, generator=gen, dtype=torch.float64)
    b = torch.randn(9, 3, generator=gen, dtype=torch.float64)
    ar = torch.randn(4, 11, generator=gen, dtype=torch.float64)
    br = torch.randn(9, 4, generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(torch.randn(9, 2, generator=gen, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn(11, 2, generator=gen, dtype=torch.float64))
    w = b @ a; wr = br @ ar
    assert energy(a, b) == pytest.approx(float(w.square().sum()), abs=1e-10)
    assert inner(a, b, ar, br) == pytest.approx(float((w*wr).sum()), abs=1e-10)
    assert left_projection_energy(a, b, q) == pytest.approx(float((q @ q.T @ w).square().sum()), abs=1e-10)
    rank_one = sum(float((w*(q[:, k, None] @ v[None, :, k])).sum())**2 for k in range(2))
    assert rank_one_projection_energy(a, b, q, v) == pytest.approx(rank_one, abs=1e-10)


def test_all_module_and_eligible_module_denominators_differ():
    a = torch.eye(2, dtype=torch.float64)
    state = {'a0': a, 'b0': a, 'a1': a, 'b1': a*2}
    keys = {(0, 'q_proj', 'A'): 'a0', (0, 'q_proj', 'B'): 'b0',
            (1, 'q_proj', 'A'): 'a1', (1, 'q_proj', 'B'): 'b1'}
    q, c = a[:, :1], a[:, 1:]
    bases = {'lock': {(0, 'q_proj'): q}, 'lock_control': {(0, 'q_proj'): c},
             'osa_components': {(1, 'q_proj'): (q, q)},
             'osa_control_components': {(1, 'q_proj'): (c, c)}}
    out = summarize(state, bases, lambda _: keys)
    assert out['module_counts'] == {'all': 2, 'lock_eligible': 1, 'osa_eligible': 1}
    assert out['fractions_of_all_update_energy']['lock_energy'] == pytest.approx(.1)
    assert out['fractions_of_all_update_energy']['osa_energy'] == pytest.approx(.4)
    assert out['fractions_of_eligible_module_update_energy']['lock_energy'] == pytest.approx(.5)
    assert out['fractions_of_eligible_module_update_energy']['osa_energy'] == pytest.approx(.5)
