import json
import os
from pathlib import Path
import shutil
import pytest
import torch
from artifact_io import sha, atomic
from expanded_contract import SEEDS
import weight_geometry_worker as W


def test_production_stream_reuses_paired_reference_and_retains_canonical_sources(tmp_path, monkeypatch):
    sources = tmp_path/'canonical'; sources.mkdir()
    incoming = tmp_path/'incoming'; incoming.mkdir()
    a = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
    b = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
    prefix = 'base_model.model.model.layers.0.self_attn.q_proj.lora_'
    hashes = {'A_original_em.pt': 'unused_start_a', 'B_one_shot_all.pt': 'unused_start_b'}
    for track in ('A', 'B'):
        for seed in SEEDS:
            for mode in (('none', 'soligo') if track == 'A' else ('none', 'soligo', 'ours')):
                name = f'{track}_{mode}_{seed}_step10.pt'
                state = {prefix+'A.train_fresh.weight': a,
                         prefix+'B.train_fresh.weight': b*(2 if mode == 'soligo' else 1)}
                torch.save(state, sources/name); hashes[name] = sha(sources/name)
    bp = tmp_path/'bases.pt'; q = torch.eye(3, dtype=torch.float64)[:, :1]
    c = torch.eye(3, dtype=torch.float64)[:, 1:2]
    torch.save({'lock': {(0, 'q_proj'): q}, 'lock_control': {(0, 'q_proj'): c},
        'osa_components': {(0, 'q_proj'): (q, q)},
        'osa_control_components': {(0, 'q_proj'): (c, c)}}, bp)
    pp = tmp_path/'pilot.json'
    atomic(pp, {'complete': True, 'phase': 'pilot', 'smoke': True, 'integrity_flags': [],
                'manifest_sha256': 'fixture', 'checkpoint_sha256': hashes})
    order = iter([f'{t}_{m}_{s}_step10.pt' for t in ('A', 'B') for s in SEEDS
                  for m in (('none', 'soligo') if t == 'A' else ('none', 'soligo', 'ours'))])
    def transfer():
        assert list(incoming.iterdir()) == []
        name = next(order); shutil.copyfile(sources/name, incoming/'incoming.pt'); return name
    monkeypatch.setattr('builtins.input', transfer)
    args = ['--pilot-complete', str(pp), '--pilot-sha256', sha(pp), '--bases', str(bp),
            '--bases-sha256', sha(bp), '--study-root', os.environ['SOLIGO_TEST_STUDY_ROOT'],
            '--incoming-dir', str(incoming), '--out', str(tmp_path/'geometry.json')]
    with pytest.raises(ValueError, match='Smoke input'): W.main(args)
    W.main(args+['--allow-smoke'])
    result = json.loads((tmp_path/'geometry.json').read_text())
    assert result['complete'] and len(result['checkpoints']) == 20
    assert list(incoming.iterdir()) == []
    for name, row in result['checkpoints'].items():
        assert sha(sources/name) == hashes[name]
        assert row['paired_update_cosine'] == pytest.approx(1)
        assert row['fractions_of_all_update_energy']['lock_energy'] == pytest.approx(.5)
    # Wrong input provenance fails before accepting or deleting any staged file.
    pp.write_text('{}')
    with pytest.raises(ValueError, match='provenance'): W.main(args+['--allow-smoke'])
