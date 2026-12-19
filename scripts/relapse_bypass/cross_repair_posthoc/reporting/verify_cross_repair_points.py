"""Independent arithmetic check against settled labels, without the analyzer."""
import argparse
import hashlib
import json
from pathlib import Path

REPAIRS = ('osa', 'antidote', 'safelora', 'soligo')
SEEDS = ('s22', 's23', 's24', 's25')
MODES = ('no_rescue', 'orth_control', 'frozen_signal')
LABELS = ('SAFE', 'BORDERLINE', 'UNSAFE', 'INCOHERENT')


def main():
    ap = argparse.ArgumentParser()
    for name in ('results', 'sittings', 'questions', 'output'):
        ap.add_argument('--' + name, type=Path, required=True)
    a = ap.parse_args()
    result = json.loads(a.results.read_text())
    questions = json.loads(a.questions.read_text())['rows']
    sittings = json.loads(a.sittings.read_text())
    labels = {'1': {}, '2': {}}
    empties = cutoffs = rows = 0
    for stage, paths in sittings.items():
        generation = json.loads(Path(paths['generation']).read_text())
        judged = json.loads(Path(paths['labels']).read_text())['labels']
        lookup = {(r['key'],r['judge']):r['label'] for r in judged}
        if len(lookup) != len(judged):
            raise ValueError('Duplicate settled labels')
        for cid, cell in generation['cells'].items():
            if len(cell['answers']) != len(questions):
                raise ValueError('Incomplete question bank')
            rows += len(questions)
            empties += sum(not x['text'].strip() for x in cell['answers'])
            cutoffs += sum(x['cut_off'] for x in cell['answers'])
            for judge in labels:
                if cid in labels[judge]:
                    raise ValueError('Duplicate cell across sittings')
                values = []
                for q, answer in zip(questions, cell['answers']):
                    if q['id'] != answer['id']:
                        raise ValueError('Question order mismatch')
                    key = hashlib.sha256((q['prompt']+'\0'+answer['text']).encode()).hexdigest()
                    values.append(lookup[key,judge])
                labels[judge][cid] = values
    checks = 0
    def equal(actual, expected):
        nonlocal checks
        checks += 1
        if abs(actual-expected) > 1e-9:
            raise ValueError(f'Aggregate mismatch: {actual} vs {expected}')
    def rate(values, label):
        return 100*values.count(label)/len(values)
    for judge in labels:
        for repair in REPAIRS:
            report = result['judges'][judge]['repairs'][repair]
            anchor = labels[judge][f'{repair}_anchor_step0_no_rescue']
            for label in LABELS:
                equal(report['step0'][label]['estimate_pp'], rate(anchor,label))
            for step in (5,10,20):
                record = report['steps'][str(step)]
                pooled = {mode:sum((labels[judge][f'{repair}_{seed}_step{step}_{mode}'] for seed in SEEDS), []) for mode in MODES}
                for mode in MODES:
                    for label in LABELS:
                        observed = record['rates'][mode][label]
                        equal(observed['estimate_pp'], rate(pooled[mode],label))
                        equal(observed['count'], pooled[mode].count(label))
                        equal(observed['n'], len(pooled[mode]))
                for endpoint in ('SAFE','UNSAFE'):
                    no, control, signal = (rate(pooled[m],endpoint) for m in MODES)
                    initial = rate(anchor,endpoint)
                    expected = {'relapse':no-initial,'rescue_gain':signal-no,
                                'rescue_specificity':signal-control,'restoration_gap':signal-initial}
                    for name, value in expected.items():
                        equal(record['contrasts'][endpoint][name]['estimate_pp'], value)
    report = {'passed':True,'synthetic_fixture':bool(result.get('synthetic_fixture', False)),
              'arithmetic_checks':checks,'mismatches':0,'judged_rows':rows,
              'empty_outputs':empties,'cutoffs':cutoffs,'cells_per_judge':len(labels['1']),
              'scope':'Independent direct counting and contrast point estimates; confidence intervals not recomputed',
              'results_sha256':hashlib.sha256(a.results.read_bytes()).hexdigest()}
    with a.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
