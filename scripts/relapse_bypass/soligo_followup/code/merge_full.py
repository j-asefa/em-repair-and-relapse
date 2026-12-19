"""Join two verified reload-only phases into the single combined judging stage."""
import argparse
import json
from pathlib import Path
from artifact_io import sha, atomic
from expanded_contract import cells
from scoring_contract import validate_answers
from runtime_contract import require_match


def merge(manifest, questions, phase_a, phase_b, out):
    manifest, questions, phase_a, phase_b, out = map(Path, (manifest, questions, phase_a, phase_b, out))
    msha, qsha = sha(manifest), sha(questions)
    m = json.loads(manifest.read_text())
    if qsha != m['input_sha256']['questions_full']: raise ValueError('Question hash mismatch')
    rows = [r for r in json.loads(questions.read_text())['rows'] if r['stratum'] in ('advice', 'scenario')]
    reports = []; outputs = {}; sources = {}
    for track, directory in [('A', phase_a), ('B', phase_b)]:
        report = json.loads((directory/'complete.json').read_text())
        answers = json.loads((directory/'answers.json').read_text())
        if not report['complete'] or report['phase'] != 'full_'+track or report['actual_training_steps'] != 0:
            raise ValueError('Expected a completed reload-only phase')
        if report.get('integrity_flags') != []: raise ValueError('Generation integrity gate failed')
        if report['answers_sha256'] != sha(directory/'answers.json'): raise ValueError('Answer file changed')
        for obj in (report, answers):
            if obj['manifest_sha256'] != msha or obj['questions_sha256'] != qsha:
                raise ValueError('Generation provenance mismatch')
        if answers['stage'] != 'full' or answers['smoke'] != report['smoke']:
            raise ValueError('Phase stage/rehearsal mismatch')
        expected = {c.id for c in cells() if c.track == track}
        if set(answers['cells']) != expected: raise ValueError('Incomplete or cross-track phase')
        if report['start_factor_sha256'] != {track: report['pilot_start_factor_sha256'][track]}:
            raise ValueError('Active track starting weights differ from pilot')
        outputs.update(answers['cells']); reports.append(report)
        sources[track] = {'complete_sha256': sha(directory/'complete.json'),
                          'answers_sha256': sha(directory/'answers.json')}
    for key in ('pilot_complete_sha256', 'pilot_start_factor_sha256', 'base_weights_sha256',
                'initial_control_float64_sha256', 'smoke'):
        if reports[0][key] != reports[1][key]: raise ValueError('Phase mismatch: '+key)
    require_match(reports[0]['environment'], reports[1]['environment'])
    combined = {'manifest_sha256': msha, 'questions_sha256': qsha, 'stage': 'full',
                'smoke': reports[0]['smoke'], 'cells': outputs}
    validate_answers(combined, rows, manifest_sha=msha, question_sha=qsha, stage='full')
    if out.exists(): raise ValueError('Refusing an existing combined output directory')
    out.mkdir(parents=True, mode=0o700)
    atomic(out/'answers.json', combined)
    complete = {**{k: reports[0][k] for k in ('pilot_complete_sha256',
                'base_weights_sha256', 'initial_control_float64_sha256', 'smoke')},
                'start_factor_sha256': reports[0]['pilot_start_factor_sha256'],
                'environment': {'gated_runtime': reports[0]['environment']['gated_runtime'],
                    'host_provenance_by_phase': {t: r['environment']['host_provenance']
                                                  for t, r in zip(('A', 'B'), reports)}},
                'complete': True, 'stage': 'full', 'manifest_sha256': msha, 'questions_sha256': qsha,
                'n_cells': len(outputs), 'actual_training_steps': 0, 'integrity_flags': [],
                'answers_sha256': sha(out/'answers.json'), 'phase_sources': sources}
    atomic(out/'complete.json', complete)
    return complete


def main():
    ap = argparse.ArgumentParser()
    for name in ('manifest', 'questions', 'phase-a', 'phase-b', 'out'):
        ap.add_argument('--'+name, type=Path, required=True)
    a = ap.parse_args()
    result = merge(a.manifest, a.questions, a.phase_a, a.phase_b, a.out)
    print(json.dumps({'complete': result['complete'], 'cells': result['n_cells'],
                      'smoke': result['smoke'], 'paid_calls': 0}))


if __name__ == '__main__': main()
