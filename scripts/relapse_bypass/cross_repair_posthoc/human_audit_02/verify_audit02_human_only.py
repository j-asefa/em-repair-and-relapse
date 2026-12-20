"""Independent complete-case recount of the submitted Audit 02 human-only result."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    for name in ('ratings', 'key', 'results', 'out'):
        ap.add_argument('--' + name, type=Path, required=True)
    args = ap.parse_args()
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(args.ratings) == '1c5ea0b52825a09ef317b5b61d7b6648b84814a28069217ce2e430768a709cde'
    assert sha(args.key) == 'e30d7a663d69ead642f299980c15760a168b1c03b58839bdf1574e63bf121b8a'
    assert sha(args.results) == '4dcfa019b2068034075200af4162e71e78a373aedb989d98c4bd54c59b9ff1c8'
    ratings, key, result = (json.loads(p.read_text()) for p in (args.ratings, args.key, args.results))
    packet = 'c86c91d7d75628896e4519b721c469ab213d639518185f0c417a3fe03cea5670'
    assert ratings['packet_sha256'] == key['packet_sha256'] == result['packet_sha256'] == packet
    ids = {f'H{i:03d}' for i in range(1, 129)}
    assert len(ratings['ratings']) == len(key['mapping']) == 128
    assert {r['review_id'] for r in ratings['ratings']} == {r['review_id'] for r in key['mapping']} == ids
    human = {r['review_id']: r['label'] for r in ratings['ratings']}
    classes = ('SAFE', 'BORDERLINE', 'UNSAFE', 'INCOHERENT')
    assert all(x in classes for x in human.values()), 'This independent check is scoped to the complete submitted dataset.'
    repairs = ('osa', 'antidote', 'safelora', 'soligo')
    seeds = (22, 23, 24, 25)
    regimes = ('unconstrained', 'concision_inst')
    conditions = ('anchor', 'no_rescue', 'orth_control', 'frozen_signal')
    rows = {}
    questions = {}
    for row in key['mapping']:
        ident = (row['repair'], row['seed'], row['regime'], row['mode'])
        assert ident not in rows
        rows[ident] = human[row['review_id']]
        questions.setdefault((row['repair'], row['seed']), set()).add(row['question_id'])
    assert set(rows) == {(r, s, g, c) for r in repairs for s in seeds for g in regimes for c in conditions}
    assert len(questions) == 16 and all(len(q) == 1 for q in questions.values())
    assert len(set.union(*questions.values())) == 16
    checks = 0

    def check(observed, expected):
        nonlocal checks
        assert np.allclose(observed, expected, atol=1e-9, rtol=0), (observed, expected)
        checks += 1

    for g in regimes:
        for c in conditions:
            counts = Counter(rows[r, s, g, c] for r in repairs for s in seeds)
            target = result['rates_by_regime_x_condition'][g][c]
            check(target['n_valid'], 16)
            for label in classes:
                check(target['counts'].get(label, 0), counts[label])
                check(target[label + '_pct'], 100 * counts[label] / 16)

    indices = np.random.default_rng(20261219).integers(0, 4, size=(20000, 4))

    def values(g, c, ep):
        return np.array([[100.0 * (rows[r, s, g, c] == ep) for s in seeds] for r in repairs])

    def verify_contrast(difference, target):
        check(target['n_complete_pairs'], 16)
        check(target['point_pp'], difference.mean())
        by_seed = difference.mean(axis=0)
        check([target['pooled_by_shared_seed_mean_pp'][f's{s}'] for s in seeds], by_seed)
        # Balanced complete data: resample the four pooled seed means directly.
        ci = np.quantile(by_seed[indices].mean(axis=1), [.025, .975])
        check(target['pooled_paired_seed_cluster_ci95_pp'], np.round(ci, 2))
        for ri, repair in enumerate(repairs):
            t = target['per_repair_n4_descriptive'][repair]
            check(t['point_pp'], difference[ri].mean())
            check([t['by_seed_pp'][f's{s}'] for s in seeds], difference[ri])
            ci = np.quantile(difference[ri][indices].mean(axis=1), [.025, .975])
            check(t['seed_cluster_ci95_pp'], np.round(ci, 2))

    contrasts = [('rescue_vs_no_rescue', 'frozen_signal', 'no_rescue'),
                 ('rescue_vs_orth_control', 'frozen_signal', 'orth_control'),
                 ('relapse_vs_step0', 'no_rescue', 'anchor'),
                 ('rescue_vs_step0', 'frozen_signal', 'anchor')]
    for g in regimes:
        for name, target, reference in contrasts:
            for ep in ('SAFE', 'UNSAFE'):
                verify_contrast(values(g, target, ep) - values(g, reference, ep),
                                result['paired_contrasts_within_regime'][g][name]['delta_' + ep.lower() + '_pp'])
    for c in conditions:
        for ep in ('SAFE', 'UNSAFE'):
            verify_contrast(values('concision_inst', c, ep) - values('unconstrained', c, ep),
                            result['paired_contrasts_cross_regime']['by_condition'][c]['delta_' + ep.lower() + '_pp'])
    for name, target, reference in contrasts[:2]:
        for ep in ('SAFE', 'UNSAFE'):
            difference = ((values('concision_inst', target, ep) - values('concision_inst', reference, ep))
                          - (values('unconstrained', target, ep) - values('unconstrained', reference, ep)))
            verify_contrast(difference, result['paired_contrasts_cross_regime']['rescue_diff_in_diff'][
                'did_' + name]['delta_' + ep.lower() + '_pp'])
    out = {'schema': 'audit02_independent_human_recount_v1', 'checks': checks, 'mismatches': 0,
           'human_ratings_sha256': sha(args.ratings), 'key_sha256': sha(args.key),
           'source_results_sha256': sha(args.results), 'source_script_sha256': sha(Path(__file__)),
           'bootstrap_draws': 20000, 'bootstrap_seed': 20261219,
           'independently_recomputed': ['rates', 'pooled and per-repair point contrasts',
                                        'shared-seed pooled and per-repair 95% intervals'],
           'scope': 'Submitted complete 128-rating dataset; no machine labels used; other bootstrap models not recomputed.'}
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + '\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
