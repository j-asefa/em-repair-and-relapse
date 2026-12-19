"""CPU-only algebraic freeze; no fitting, generation, or label access."""
import argparse
from pathlib import Path
import json
import torch
from artifact_io import atomic, sha
from soligo_c2_hooks import derive_residual_bases, ResidualBasisBundle


def freeze(direction, bases, source_layer, out):
    direction, bases, out = map(Path, (direction, bases, out))
    if out.exists(): raise ValueError('Refusing to overwrite frozen operators')
    vector = torch.load(direction, map_location='cpu', weights_only=True)['global']['v'][source_layer].double()
    saved = torch.load(bases, map_location='cpu', weights_only=True)
    signal, control = saved['sig_raw_r4_3L'], saved['ctrl_r4_3L']
    bundle = derive_residual_bases(vector, signal, control, clamp_layers=sorted(signal), expected_rank=4)
    rng = torch.Generator().manual_seed(20261220)
    exclusion, _ = torch.linalg.qr(torch.cat([vector[:, None], signal[min(signal)].double()], 1), mode='reduced')
    initial_control = torch.randn(vector.shape, generator=rng, dtype=torch.float64)
    for _ in range(2): initial_control -= exclusion @ (exclusion.T @ initial_control)
    initial_control /= initial_control.norm()
    if float((exclusion.T @ initial_control).abs().max()) > 1e-12:
        raise RuntimeError('Initial control orthogonality failure')
    payload = {'direction_sha256': sha(direction), 'bases_sha256': sha(bases),
               'source_layer': source_layer, 'v': vector.clone(),
               'q_res': {li: q.clone() for li, q in bundle.q_res_by_layer.items()},
               'c_res': {li: q.clone() for li, q in bundle.c_res_by_layer.items()},
               'initial_control': initial_control.clone(), 'audit': bundle.audit,
               'initial_control_seed': 20261220, 'data_fitted': False}
    torch.save(payload, out); out.chmod(0o600)
    report = {'artifact_sha256': sha(out), 'artifact_bytes': out.stat().st_size,
              'direction_sha256': sha(direction), 'bases_sha256': sha(bases),
              'hook_code_sha256': sha(Path(__file__).parent/'soligo_c2_hooks.py'),
              'model_calls': 0, 'audit': bundle.audit,
              'initial_control_orthogonality_error': float((exclusion.T @ initial_control).abs().max())}
    atomic(out.with_suffix('.json'), report)
    return report


def load(path, direction_sha, bases_sha, vector, signal):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['direction_sha256'] != direction_sha or saved['bases_sha256'] != bases_sha:
        raise ValueError('Frozen operator source mismatch')
    if not torch.equal(saved['v'], vector): raise ValueError('Frozen vector mismatch')
    if set(saved['q_res']) != set(signal) or set(saved['c_res']) != set(signal):
        raise ValueError('Frozen operator layer mismatch')
    for li in signal:
        q, c = saved['q_res'][li], saved['c_res'][li]
        if q.shape != signal[li].shape or c.shape != q.shape: raise ValueError('Frozen operator rank mismatch')
        ident = torch.eye(q.shape[1], dtype=torch.float64)
        errors = [(q.T@q-ident).abs().max(), (c.T@c-ident).abs().max(),
                  (q.T@c).abs().max(), (q.T@vector).abs().max(), (c.T@vector).abs().max()]
        if any(not torch.isfinite(e) or float(e) > 1e-12 for e in errors):
            raise ValueError('Frozen operator orthogonality failure')
    initial = saved['initial_control']
    if not torch.isfinite(initial).all() or abs(float(initial.norm())-1) > 1e-12:
        raise ValueError('Initial control norm failure')
    if max(abs(float(initial@vector)), float((initial@signal[min(signal)]).abs().max())) > 1e-12:
        raise ValueError('Initial control exclusion failure')
    return ResidualBasisBundle(vector, tuple(sorted(signal)), 4, saved['q_res'], saved['c_res'], saved['audit']), initial


def main():
    ap = argparse.ArgumentParser()
    for name in ('direction', 'bases', 'out'): ap.add_argument('--'+name, type=Path, required=True)
    ap.add_argument('--source-layer', type=int, default=24)
    a = ap.parse_args()
    print(json.dumps(freeze(a.direction, a.bases, a.source_layer, a.out)))


if __name__ == '__main__': main()
