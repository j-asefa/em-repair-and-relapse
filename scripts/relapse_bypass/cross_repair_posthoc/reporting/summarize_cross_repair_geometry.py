"""Aggregate the frozen diagnostic moments; run on Paseo after full completion."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

REPAIRS = ('osa', 'antidote', 'safelora', 'soligo')
SEEDS = ('s22', 's23', 's24', 's25')
STEPS = (0, 2, 5, 10, 20)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def describe(values):
    finite = [float(x) for x in values if x is not None]
    if any(not math.isfinite(x) for x in finite):
        raise ValueError('Nonfinite diagnostic value')
    return {'n': len(finite), 'undefined': len(values) - len(finite),
            'mean': statistics.mean(finite) if finite else None,
            'min': min(finite) if finite else None,
            'max': max(finite) if finite else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    manifest_sha = sha(args.manifest)
    index = json.loads(args.index.read_text())
    if index['manifest_sha256'] != manifest_sha:
        raise ValueError('Diagnostic index has a different study manifest')
    records, source_hashes = {}, {}
    for item in index['records']:
        p = Path(item['path'])
        if sha(p) != item['sha256']:
            raise ValueError('Diagnostic source changed')
        d = json.loads(p.read_text())
        b = d['binding']
        key = (b['repair'], b['seed'], b['step'])
        if (key in records or b['manifest_sha256'] != manifest_sha or b['smoke']
                or d['rescue_active'] or not d['descriptive_not_causal']
                or d['layer'] != 27 or d['n_pairs'] != 14
                or d['soligo_active_both_passes'] != (key[0] == 'soligo')):
            raise ValueError('Diagnostic source scope or coverage mismatch')
        records[key] = d
        source_hashes['/'.join(map(str, key))] = item['sha256']
    expected = {(r, s, t) for r in REPAIRS for s in SEEDS for t in STEPS}
    if set(records) != expected:
        raise ValueError('All 80 prespecified geometry observations are required')
    groups = {}
    for repair in REPAIRS:
        groups[repair] = {}
        for step in STEPS:
            rows = [records[repair, s, step] for s in SEEDS]
            group = {k: describe([r[k] for r in rows])
                     for k in ('S_tok_reference', 'S_tok_live', 'S_tok_change')}
            group['moments'] = {}
            for stage in ('pre', 'post'):
                moments = [r['moments'][stage] for r in rows]
                names = set(moments[0]['projected_energy'])
                if any(set(m['projected_energy']) != names for m in moments):
                    raise ValueError('Diagnostic vector names differ across seeds')
                result = {k: describe([m[k] for m in moments])
                          for k in ('positions', 'shift_energy', 'mean_shift_norm')}
                for kind in ('projected_energy', 'projection_energy_fraction', 'mean_shift_cosine'):
                    result[kind] = {name: describe([m[kind][name] for m in moments])
                                    for name in sorted(names)}
                group['moments'][stage] = result
            groups[repair][str(step)] = group
    output = {'complete': True, 'manifest_sha256': manifest_sha,
              'synthetic_fixture': bool(index.get('synthetic_fixture', False)),
              'source_sha256': source_hashes, 'groups': groups,
              'aggregation': 'Equal-seed mean/min/max of frozen per-trajectory diagnostics; no inferential intervals',
              'layer': 27, 'n_pairs': 14, 'diagnostic_pool_previously_exposed': True,
              'rescue_active': False, 'descriptive_not_causal': True,
              'pre_context': 'Local pre-hook output; upstream Soligo hooks remain active in Soligo arm',
              'post_context': 'Model-dtype output including native-bf16 rounding',
              'energy_units': 'Raw squared-norm sums; projection_energy_fraction separately divides by shift_energy',
              'zero_shift_policy': 'Undefined fractions/cosines remain null and counted, never replaced by zero'}
    with args.output.open('x') as f:
        json.dump(output, f, indent=2)
        f.write('\n')
    print(json.dumps({'complete': True, 'observations': len(records), 'paid_calls': 0}))


if __name__ == '__main__':
    main()
