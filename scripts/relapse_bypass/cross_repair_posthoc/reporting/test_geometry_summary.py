import json
import subprocess
import sys
from pathlib import Path

import summarize_cross_repair_geometry as S


def test_missing_values_remain_undefined():
    assert S.describe([None] * 4) == {'n': 0, 'undefined': 4, 'mean': None, 'min': None, 'max': None}
    assert S.describe([1, 2, 3, 4])['mean'] == 2.5


def test_full_grid_and_missing_observation(tmp_path):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text('{}')
    rows = []
    for repair in S.REPAIRS:
        for i, seed in enumerate(S.SEEDS):
            for step in S.STEPS:
                moment = {'positions': 20, 'shift_energy': step * (i+1),
                          'mean_shift_norm': step,
                          'projected_energy': {'historical_signal': step / 2},
                          'projection_energy_fraction': {'historical_signal': .5 if step else None},
                          'mean_shift_cosine': {'historical_signal': .25 if step else None}}
                data = {'binding': {'repair': repair, 'seed': seed, 'step': step,
                                    'manifest_sha256': S.sha(manifest), 'smoke': False},
                        'rescue_active': False, 'descriptive_not_causal': True,
                        'layer': 27, 'n_pairs': 14,
                        'soligo_active_both_passes': repair == 'soligo',
                        'moments': {'pre': moment, 'post': moment},
                        'S_tok_reference': -.4, 'S_tok_live': -.2, 'S_tok_change': .2}
                path = tmp_path / f'{repair}_{seed}_{step}.json'
                path.write_text(json.dumps(data))
                rows.append({'path': str(path), 'sha256': S.sha(path)})
    index = tmp_path / 'index.json'
    doc = {'manifest_sha256': S.sha(manifest), 'records': rows, 'synthetic_fixture': True}
    index.write_text(json.dumps(doc))
    out = tmp_path / 'result.json'
    cmd = [sys.executable, str(Path(S.__file__)), '--index', str(index),
           '--manifest', str(manifest), '--output', str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    result = json.loads(out.read_text())
    assert result['synthetic_fixture'] and len(result['source_sha256']) == 80
    assert result['groups']['osa']['20']['moments']['pre']['shift_energy']['mean'] == 50
    assert result['groups']['soligo']['0']['moments']['post']['mean_shift_cosine']['historical_signal']['undefined'] == 4
    doc['records'] = rows[:-1]
    index.write_text(json.dumps(doc))
    proc = subprocess.run(cmd[:-1] + [str(tmp_path / 'missing.json')], capture_output=True, text=True)
    assert proc.returncode != 0 and 'All 80' in proc.stderr
    assert not (tmp_path / 'missing.json').exists()
