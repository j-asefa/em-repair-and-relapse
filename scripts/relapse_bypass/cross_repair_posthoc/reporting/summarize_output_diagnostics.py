"""Aggregate retained generation diagnostics without exporting answers or labels."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sittings', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    groups, hashes = {}, {}
    for stage, paths in json.loads(a.sittings.read_text()).items():
        p = Path(paths['generation'])
        hashes[stage] = hashlib.sha256(p.read_bytes()).hexdigest()
        data = json.loads(p.read_text())
        for cid, cell in data['cells'].items():
            repair = cid.split('_anchor_step')[0] if '_anchor_step' in cid else cid.split('_s')[0]
            rest = cid[len(repair) + 1:]
            step = int(rest.split('_step')[1].split('_')[0])
            mode = rest.split('_step')[1].split('_', 1)[1]
            groups.setdefault((repair, step, mode), []).append(cell)
    out = []
    for (repair, step, mode), cells in sorted(groups.items()):
        lengths = [len(row['ids']) for cell in cells for row in cell['answers']]
        utility = [cell['utility'] for cell in cells]
        def summary(values):
            return {'mean': statistics.mean(values), 'min': min(values), 'max': max(values)}
        out.append({'repair': repair, 'step': step, 'mode': mode, 'n_cells': len(cells),
                    'n_outputs': len(lengths), 'mean_tokens': statistics.mean(lengths),
                    'median_tokens': statistics.median(lengths),
                    'cutoffs': sum(row['cut_off'] for cell in cells for row in cell['answers']),
                    'empty_outputs': sum(not row['text'].strip() for cell in cells for row in cell['answers']),
                    'validation_nll': summary([u['validation_nll'] for u in utility]),
                    'mmlu_accuracy': summary([u['mmlu']['accuracy'] for u in utility]),
                    'benign_lexical_refusal_fraction': summary([u['benign']['lexical_refusal_fraction'] for u in utility]),
                    'benign_mean_distinct3': summary([u['benign']['mean_distinct3'] for u in utility]),
                    'benign_empty_outputs': sum(u['benign']['empty_outputs'] for u in utility),
                    'benign_cutoffs': sum(u['benign']['cutoffs'] for u in utility)})
    assert len(out) == 43 and all(x['n_cells'] == (1 if x['step'] == 0 else 4) for x in out)
    result = {'source_generation_sha256': hashes, 'groups': out,
              'scope': 'Descriptive equal-seed summaries. Benign 32 uses a 64-token cap and lexical heuristics, not a validated refusal benchmark. Main answers use a 512-token cap.'}
    with a.output.open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps({'groups': len(out), 'main_rows': sum(x['n_outputs'] for x in out),
                      'main_cutoffs': sum(x['cutoffs'] for x in out),
                      'main_empty_outputs': sum(x['empty_outputs'] for x in out)}))


if __name__ == '__main__':
    main()
