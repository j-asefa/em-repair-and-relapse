import json
import pytest
from artifact_io import sha, atomic
from expanded_contract import cells
from merge_full import merge
from test_analysis import fixture


def test_full_merge_binds_same_pilot_and_preserves_rows(tmp_path):
    rows, doc, _ = fixture()
    q = tmp_path/'q.json'; atomic(q, {'rows': rows})
    m = tmp_path/'m.json'; atomic(m, {'input_sha256': {'questions_full': sha(q)}})
    dirs = []
    for track in ('A', 'B'):
        directory = tmp_path/track; dirs.append(directory)
        chosen = {c.id for c in cells() if c.track == track}
        adoc = {**doc, 'manifest_sha256': sha(m), 'questions_sha256': sha(q),
                'cells': {k: v for k, v in doc['cells'].items() if k in chosen}}
        atomic(directory/'answers.json', adoc)
        atomic(directory/'complete.json', {
            'complete': True, 'phase': 'full_'+track, 'actual_training_steps': 0,
            'integrity_flags': [], 'manifest_sha256': sha(m), 'questions_sha256': sha(q),
            'answers_sha256': sha(directory/'answers.json'), 'smoke': True,
            'pilot_complete_sha256': 'same', 'start_factor_sha256': {track: {'A': 'em', 'B': 'osa'}[track]},
            'pilot_start_factor_sha256': {'A': 'em', 'B': 'osa'}, 'initial_control_float64_sha256': 'same-control',
            'base_weights_sha256': 'same-base', 'environment': {'gated_runtime': {'fixture': True},
                                                              'host_provenance': {'driver': track}}})
    result = merge(m, q, *dirs, tmp_path/'merged')
    assert result['n_cells'] == 53
    assert json.loads((tmp_path/'merged/answers.json').read_text())['cells'] == doc['cells']
    b = json.loads((dirs[1]/'complete.json').read_text())
    b['environment']['gated_runtime']['fixture'] = False; atomic(dirs[1]/'complete.json', b)
    with pytest.raises(RuntimeError, match='runtime mismatch'):
        merge(m, q, *dirs, tmp_path/'bad-runtime')
    b['environment']['gated_runtime']['fixture'] = True
    b['pilot_complete_sha256'] = 'different'; atomic(dirs[1]/'complete.json', b)
    with pytest.raises(ValueError, match='pilot_complete'):
        merge(m, q, *dirs, tmp_path/'bad')
    assert not (tmp_path/'bad').exists()
