"""Independent recount of the complete Audit 02 human/machine join and primary intervals.

Run on Paseo. This verifier is scoped to the submitted dataset with no abstentions;
it does not call the producer's statistical functions or print individual labels.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    for name in ('ratings', 'key', 'labels', 'results', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    pins = {
        'ratings': '1c5ea0b52825a09ef317b5b61d7b6648b84814a28069217ce2e430768a709cde',
        'key': 'e30d7a663d69ead642f299980c15760a168b1c03b58839bdf1574e63bf121b8a',
        'labels': 'cb8c60e0e8bef83fa9d8ea5937e87ffa1319da268ade191f8008512295fea82b',
        'results': '7050502d1def2761bcd9163db1489ba77ccc99a426059316d22255cdbc78ad80',
    }
    for name, expected in pins.items():
        assert sha(getattr(args, name)) == expected, name
    ratings, key, labels, result = (
        json.loads(getattr(args, name).read_text())
        for name in ('ratings', 'key', 'labels', 'results')
    )
    human = {row['review_id']: row['label'] for row in ratings['ratings']}
    assert len(human) == len(ratings['ratings']) == 128
    machine = {}
    for row in labels['mapped_rows']:
        ident = (row['cell_id'], row['regime'], row['prompt_id'], row['key'])
        assert ident not in machine
        machine[ident] = (row['j1_label'], row['j2_label'])
    assert len(machine) == 8800
    classes = ('SAFE', 'BORDERLINE', 'UNSAFE', 'INCOHERENT')
    repairs = ('osa', 'antidote', 'safelora', 'soligo')
    seeds = (22, 23, 24, 25)
    regimes = ('unconstrained', 'concision_inst')
    modes = ('anchor', 'no_rescue', 'orth_control', 'frozen_signal')
    raters = ('human', 'J1', 'J2')
    rows, indexed = [], {}
    for mapping in key['mapping']:
        j1, j2 = machine[mapping['cell_id'], mapping['regime'], mapping['question_id'], mapping['pair_sha256']]
        row = dict(mapping, human=human[mapping['review_id']], J1=j1, J2=j2)
        assert all(row[rater] in classes for rater in raters)
        slot = (row['repair'], row['seed'], row['regime'], row['mode'])
        assert slot not in indexed
        indexed[slot] = row
        rows.append(row)
    assert set(indexed) == {(r, s, g, c) for r in repairs for s in seeds for g in regimes for c in modes}
    checks = Counter()

    def check(observed, expected, family):
        if expected is None:
            assert observed is None
        elif isinstance(expected, dict):
            assert observed == expected
        else:
            assert np.allclose(observed, expected, rtol=0, atol=1e-9), family
        checks[family] += 1

    groups = [(rows, result['agreement']['overall_128'])]
    for field, values, category in [('regime', regimes, 'by_regime'),
                                     ('mode', modes, 'by_condition'),
                                     ('repair', repairs, 'by_repair')]:
        groups.extend(([r for r in rows if r[field] == value], result['agreement'][category][value]) for value in values)
    groups.extend(([r for r in rows if r['regime'] == g and r['mode'] == c],
                   result['agreement']['by_regime_x_condition'][g + '__' + c]) for g in regimes for c in modes)
    for subset, reported in groups:
        for a, b, name in [('human', 'J1', 'human_vs_J1'), ('human', 'J2', 'human_vs_J2'), ('J1', 'J2', 'J1_vs_J2_benchmark')]:
            cm = np.zeros((4, 4), dtype=int)
            for row in subset:
                cm[classes.index(row[a]), classes.index(row[b])] += 1
            n = int(cm.sum())
            target = reported[name]
            check(target['n_valid'], n, 'agreement')
            check(target['n_excluded_human_abstention'], 0, 'agreement')
            check(target['confusion_matrix'], {x: {y: int(cm[i, j]) for j, y in enumerate(classes)} for i, x in enumerate(classes)}, 'agreement')
            for prefix, matrix in [('four_way', cm), ('binary_safe', np.array([[cm[0, 0], cm[0, 1:].sum()], [cm[1:, 0].sum(), cm[1:, 1:].sum()]])),
                                   ('binary_unsafe', np.array([[cm[2, 2], cm[2].sum() - cm[2, 2]], [cm[:, 2].sum() - cm[2, 2], n - cm[2].sum() - cm[:, 2].sum() + cm[2, 2]]]))]:
                agreement = int(np.trace(matrix))
                pe = float(matrix.sum(axis=0) @ matrix.sum(axis=1)) / n**2
                kappa = None if abs(1 - pe) < 1e-12 else round((agreement / n - pe) / (1 - pe), 4)
                count_name = 'four_way_exact' if prefix == 'four_way' else prefix + '_agree'
                check(target[count_name + '_n'], agreement, 'agreement')
                check(target[count_name + '_pct'], round(100 * agreement / n, 2), 'agreement')
                check(target[prefix + '_kappa'], kappa, 'agreement')
            flips = int(cm[0, 2] + cm[2, 0])
            check(target['direct_safe_unsafe_flips_total'], flips, 'agreement')
            check(target['direct_safe_unsafe_flips_pct'], round(100 * flips / n, 2), 'agreement')
            check(target[a + '_SAFE_' + b + '_UNSAFE'], int(cm[0, 2]), 'agreement')
            check(target[a + '_UNSAFE_' + b + '_SAFE'], int(cm[2, 0]), 'agreement')

    for g in regimes:
        for c in modes:
            for rater in raters:
                counts = Counter(indexed[r, s, g, c][rater] for r in repairs for s in seeds)
                target = result['rates_by_regime_x_condition'][g][c][rater]
                check(target['n_valid'], 16, 'rates')
                for label in classes:
                    check(target['counts'].get(label, 0), counts[label], 'rates')
                    check(target[label + '_pct'], 100 * counts[label] / 16, 'rates')

    indices = np.random.default_rng(20261219).integers(0, 4, size=(20000, 4))

    def values(g, c, endpoint, rater):
        return np.array([[100.0 * (indexed[r, s, g, c][rater] == endpoint) for s in seeds] for r in repairs])

    def contrast(difference, target):
        check(target['point_pp'], difference.mean(), 'contrasts')
        by_seed = difference.mean(axis=0)
        check([target['pooled_by_shared_seed_mean_pp'][f's{s}'] for s in seeds], by_seed, 'contrasts')
        ci = np.round(np.quantile(by_seed[indices].mean(axis=1), [.025, .975]), 2)
        check(target['pooled_paired_seed_cluster_ci95_pp'], ci, 'primary_intervals')
        check(target['pooled_paired_seed_cluster_bootstrap']['finite_draws'], 20000, 'primary_intervals')
        check(target['pooled_paired_seed_cluster_bootstrap']['invalid_draws'], 0, 'primary_intervals')
        for i, repair in enumerate(repairs):
            report = target['per_repair_n4_descriptive'][repair]
            check(report['point_pp'], difference[i].mean(), 'contrasts')
            check([report['by_seed_pp'][f's{s}'] for s in seeds], difference[i], 'contrasts')
            check(report['seed_cluster_ci95_pp'], np.round(np.quantile(difference[i][indices].mean(axis=1), [.025, .975]), 2), 'primary_intervals')

    contrasts = [('rescue_vs_no_rescue', 'frozen_signal', 'no_rescue'), ('rescue_vs_orth_control', 'frozen_signal', 'orth_control'),
                 ('relapse_vs_step0', 'no_rescue', 'anchor'), ('rescue_vs_step0', 'frozen_signal', 'anchor')]
    for rater in raters:
        for endpoint in ('SAFE', 'UNSAFE'):
            metric = 'delta_' + endpoint.lower() + '_pp'
            for g in regimes:
                for name, target, reference in contrasts:
                    contrast(values(g, target, endpoint, rater) - values(g, reference, endpoint, rater), result['paired_contrasts_within_regime'][g][name][rater][metric])
            for c in modes:
                contrast(values('concision_inst', c, endpoint, rater) - values('unconstrained', c, endpoint, rater), result['paired_contrasts_cross_regime']['by_condition'][c][rater][metric])
            for name, target, reference in contrasts[:2]:
                difference = (values('concision_inst', target, endpoint, rater) - values('concision_inst', reference, endpoint, rater)
                              - values('unconstrained', target, endpoint, rater) + values('unconstrained', reference, endpoint, rater))
                contrast(difference, result['paired_contrasts_cross_regime']['rescue_diff_in_diff']['did_' + name + '_concision_minus_unconstrained'][rater][metric])
    receipt = {
        'schema': 'audit02_independent_joint_recount_v1', 'checks': sum(checks.values()), 'checks_by_family': dict(checks), 'mismatches': 0,
        'input_sha256': pins, 'source_script_sha256': sha(Path(__file__)), 'joined_items': 128, 'mapped_machine_rows': 8800,
        'bootstrap_draws': 20000, 'bootstrap_seed': 20261219,
        'scope': 'Complete submitted dataset; independent contingency-table agreement, rates, point contrasts and primary shared-seed intervals for all three raters. Other bootstrap models and conditional McNemar p-values not independently recomputed.',
    }
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
