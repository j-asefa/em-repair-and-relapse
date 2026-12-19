"""CPU-only reconstruction from pinned sources, streamed one file at a time.

Run on Paseo. Before each stdin acknowledgement, transfer that named source to
stream-dir/incoming.bin. Its hash is checked, loaded into RAM, and the temporary
file removed before the next transfer. No model inference or network calls.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import torch
from artifact_io import sha, atomic


def random_perp(q, rank, seed):
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn((q.shape[0], rank + 8), generator=gen, dtype=torch.float64)
    for _ in range(2): z = z - q @ (q.T @ z)
    u, s, _ = torch.linalg.svd(z, full_matrices=False)
    if float(s[rank-1]) <= 1e-8: raise ValueError('Random control lost rank')
    # A one-column view may already be contiguous while retaining the whole
    # SVD backing allocation. Clone so serialization stores only the control.
    out = u[:, :rank].clone(memory_format=torch.contiguous_format)
    if float((q.T @ out).abs().max()) > 1e-10: raise ValueError('Control not orthogonal')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ('index', 'specs', 'study-root', 'stream-dir', 'out'):
        ap.add_argument('--'+k, type=Path, required=True)
    a = ap.parse_args(argv); torch.set_num_threads(2)
    for p in ('scripts/relapse_bypass', 'scripts/reemerge_causal'):
        sys.path.insert(0, str(a.study_root/p))
    import bypass_lib as BL
    import checks_lib as CKL
    index = json.loads(a.index.read_text())
    if sha(a.specs) != index['lock_specs_sha256']: raise ValueError('Lock specification changed')
    spec = json.loads(a.specs.read_text())['organisms']['q14-medical']
    a.stream_dir.mkdir(parents=True, exist_ok=True)
    incoming = a.stream_dir/'incoming.bin'
    if incoming.exists(): raise ValueError('Refusing a stale incoming file')
    if a.out.exists(): raise ValueError('Refusing to overwrite frozen bases')
    sources = {}; em_removed = {}; modules = None
    dropped = {}
    for li, name, ki in spec['one_shot_all']['triples']:
        dropped.setdefault((li, name), []).append(ki)
    for role in ('em', 'osa_benign', 'base_benign', 'osa_s0', 'osa_s1'):
        print(json.dumps({'ready_for': role}), flush=True)
        if input().strip() != 'continue': raise RuntimeError('Expected explicit transfer completion')
        meta = index['sources'][role]
        if incoming.stat().st_size != meta['size_bytes'] or sha(incoming) != meta['sha256']:
            raise ValueError('Source size/hash mismatch: '+role)
        if role == 'em':
            from safetensors.torch import load_file
            sd = load_file(str(incoming))
        else: sd = torch.load(incoming, map_location='cpu', weights_only=True)
        # Only this script-owned, verified temporary file is removed.
        incoming.unlink()
        km = BL.parse_lora_keys(sd)
        allmods = sorted({(li, name) for li, name, ab in km})
        lowmods = [mod for mod in allmods if mod[0] <= spec['l_cut']]
        if modules is None: modules = lowmods
        if lowmods != modules: raise ValueError('Source module coverage differs')
        sv = {}
        for mod in allmods if role == 'em' else lowmods:
            li, name = mod
            u, s, v, ra = BL.factor_svd(sd[km[li, name, 'B']], sd[km[li, name, 'A']])
            if mod in dropped and role == 'em':
                ks = sorted(dropped[mod])
                em_removed[mod] = (u[:, ks].contiguous(), v[:, ks].contiguous())
            if li <= spec['l_cut']: sv[mod] = (u, s, ra)
        sources[role] = sv
        del sd, km; gc.collect()
        print(json.dumps({'compacted': role, 'modules': len(sv),
                          'disk_source_removed': not incoming.exists()}), flush=True)
    exclusions = {mod: BL.orthonormalize_cols([sources[k][mod][0]
                  for k in ('em', 'osa_benign', 'base_benign')]) for mod in modules}
    for k in ('em', 'osa_benign', 'base_benign'): del sources[k]
    gc.collect()
    lock, vals = CKL.build_pooled_s01_basis(sources['osa_s0'], sources['osa_s1'],
                                           exclusions, spec['l_cut'], k=spec['k'])
    fp = CKL.compute_basis_fingerprint(lock, {'s0': sources['osa_s0'], 's1': sources['osa_s1']}, vals)
    verification = CKL.verify_basis_invariants(fp, spec['bases']['s01_basis'], tol=1e-6)
    del sources; gc.collect()
    control = {}
    for i, mod in enumerate(modules):
        exclusion = BL.orthonormalize_cols([exclusions[mod], lock[mod]])
        control[mod] = random_perp(exclusion, lock[mod].shape[1], 20261220+1009*i)
    del exclusions; gc.collect()
    osa_control = {}
    for i, (mod, (u, v)) in enumerate(sorted(em_removed.items())):
        uc = random_perp(u, u.shape[1], 20261220+200009+1009*i)
        vc = random_perp(v, v.shape[1], 20261220+400009+1009*i)
        osa_control[mod] = (uc, vc)
    payload = {'lock': lock, 'lock_control': control, 'osa_components': em_removed,
               'osa_control_components': osa_control}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, a.out); a.out.chmod(0o600)
    report = {'complete': True, 'model_calls': 0, 'source_index_sha256': sha(a.index),
              'lock_specs_sha256': sha(a.specs), 'lock_basis_verification': verification,
              'lock_modules': len(lock), 'lock_rank': spec['k'],
              'osa_removed_components': sum(u.shape[1] for u, v in em_removed.values()),
              'artifact_sha256': sha(a.out), 'artifact_size_bytes': a.out.stat().st_size,
              'projection_conventions': {
                  'lock': 'left-output-space projection QQ^T deltaW; 4 output directions per module',
                  'osa': 'Frobenius projection onto 189 removed unit rank-one matrices u_k v_k^T'},
              'new_control_seed': 20261220}
    atomic(a.out.with_suffix('.json'), report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
