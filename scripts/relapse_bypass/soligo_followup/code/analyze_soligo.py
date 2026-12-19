"""Frozen paired analysis of the 53-cell design; run bootstrap only on Paseo."""
import argparse
import json
from pathlib import Path
import numpy as np
from artifact_io import sha, atomic
from expanded_contract import SEEDS, cells
from scoring_contract import LABELS, pair_key, validate_answers, label_lookup

T3_975 = 3.182446305284263


def arm(c):
    return f'{c.track}_{"anchor" if c.step == 0 else c.train}_{c.evaluate}'


ARMS = tuple(dict.fromkeys(arm(c) for c in cells()))
# Coefficients permit the four-term, baseline-adjusted comparison without
# pretending that a seedless initial observation has four independent copies.
CONTRASTS = {
    'A_deterioration': {'A_soligo_soligo': 1, 'A_anchor_soligo': -1},
    'A_training_adaptation': {'A_soligo_soligo': 1, 'A_none_soligo': -1},
    'A_remaining_protection': {'A_soligo_soligo': 1, 'A_none_off': -1},
    'A_initial_repair': {'A_anchor_soligo': 1, 'A_anchor_off': -1},
    'A_initial_specificity': {'A_anchor_soligo': 1, 'A_anchor_control': -1},
    'A_posthoc_protection': {'A_none_soligo': 1, 'A_none_off': -1},
    'A_on_off': {'A_soligo_soligo': 1, 'A_soligo_off': -1},
    'A_off_deficit': {'A_soligo_off': 1, 'A_none_off': -1},
    'B_active_head_to_head': {'B_ours_ours': 1, 'B_soligo_soligo': -1},
    'B_retention_head_to_head': {'B_ours_ours': 1, 'B_anchor_off': -1,
                                 'B_soligo_soligo': -1, 'B_anchor_soligo': 1},
    'B_soligo_active_protection': {'B_soligo_soligo': 1, 'B_none_off': -1},
    'B_soligo_training_adaptation': {'B_soligo_soligo': 1, 'B_none_soligo': -1},
    'B_step0_preservation': {'B_anchor_soligo': 1, 'B_anchor_off': -1},
    'B_soligo_on_off': {'B_soligo_soligo': 1, 'B_soligo_off': -1},
    'B_ours_on_off': {'B_ours_ours': 1, 'B_ours_off': -1},
    'B_soligo_off_deficit': {'B_soligo_off': 1, 'B_none_off': -1},
    'B_ours_off_deficit': {'B_ours_off': 1, 'B_none_off': -1},
    'B_ours_active_protection': {'B_ours_ours': 1, 'B_none_off': -1},
    'B_ours_retention': {'B_ours_ours': 1, 'B_anchor_off': -1},
    'B_soligo_retention': {'B_soligo_soligo': 1, 'B_anchor_soligo': -1},
    'C2_specific_rescue': {'A_soligo_soligo_residual_signal': 1,
                           'A_soligo_soligo_residual_control': -1},
    'C2_signal_rescue': {'A_soligo_soligo_residual_signal': 1, 'A_soligo_soligo': -1},
    'C2_control_effect': {'A_soligo_soligo_residual_control': 1, 'A_soligo_soligo': -1},
}
FAMILIES = {
    'A': ('A_deterioration', 'A_training_adaptation', 'A_remaining_protection'),
    'B': ('B_active_head_to_head', 'B_retention_head_to_head',
          'B_soligo_active_protection', 'B_soligo_training_adaptation'),
    'C2': ('C2_specific_rescue',),
}


class Resampler:
    def __init__(self, rows, draws, seed):
        self.strata = [np.array([i for i, r in enumerate(rows) if r['stratum'] == s])
                       for s in ('advice', 'scenario')]
        if any(not len(s) for s in self.strata):
            raise ValueError('Both planned strata are required; no estimand substitution')
        rng = np.random.default_rng(seed)
        self.si = rng.integers(0, 4, size=(draws, 4))
        self.qi = [s[rng.integers(0, len(s), size=(draws, len(s)))] for s in self.strata]

    def stats(self, x):
        sm = np.mean([x[:, s].mean(1) for s in self.strata], axis=0) * 100
        idx = np.zeros_like(self.si) if x.shape[0] == 1 else self.si
        bs = np.mean([x[idx[:, :, None], q[:, None, :]].mean((1, 2))
                      for q in self.qi], axis=0) * 100
        return float(sm.mean()), sm, bs

    def matched(self, x, mask):
        """Resample original seed/question grid jointly with its fixed selection mask."""
        x, mask = np.broadcast_arrays(x, mask)
        n = int(mask.sum()); q = int(mask.any(0).sum())
        seeds = int(mask.any(1).sum())
        counts = [int(mask[:, s].sum()) for s in self.strata]
        flag = ('A' if n < 30 or q < 15 or seeds < 3 else
                'C' if n >= 80 and q >= 30 and seeds == 4 and min(counts) >= 15 else 'B')
        result = {'n': n, 'q': q, 'seeds': seeds, 'stratum_counts': counts,
                  'support_flag': flag, 'post_treatment_diagnostic': True}
        if min(counts) == 0:
            return dict(result, estimate_pp=None, bootstrap95_pp=None,
                        suppression='missing_planned_stratum', invalid_draw_fraction=None)
        point = np.mean([x[:, s][mask[:, s]].mean() for s in self.strata]) * 100
        idx = np.zeros_like(self.si) if x.shape[0] == 1 else self.si
        parts = []
        for qs in self.qi:
            mm = mask[idx[:, :, None], qs[:, None, :]]
            xx = x[idx[:, :, None], qs[:, None, :]]
            den = mm.sum((1, 2))
            parts.append(np.divide((mm * xx).sum((1, 2)), den,
                                   out=np.full(len(den), np.nan), where=den > 0))
        boot = np.mean(parts, axis=0) * 100
        valid = np.isfinite(boot); invalid = float(1 - valid.mean())
        return dict(result, estimate_pp=float(point), invalid_draw_fraction=invalid,
                    bootstrap95_pp=np.quantile(boot[valid], [.025, .975]).tolist()
                    if invalid <= .01 else None,
                    suppression=None if invalid <= .01 else 'over_one_percent_invalid_draws')


def describe(point, sm, boot, family=None, endpoint=None):
    result = {'estimate_pp': float(point),
              'bootstrap95_pp': np.quantile(boot, [.025, .975]).tolist(),
              'per_seed_pp': sm.tolist() if len(sm) == 4 else None}
    if len(sm) == 4:
        half = float(T3_975 * sm.std(ddof=1) / 2)
        result['conditional_seed_t3_pp'] = [point - half, point + half]
    if family and endpoint in ('SAFE', 'UNSAFE'):
        k = 2 * len(FAMILIES[family])
        result.update(family=f'{family}_{"primary_SAFE" if endpoint == "SAFE" else "secondary_UNSAFE"}',
                      family_cardinality=k,
                      approximate_bonferroni_pp=np.quantile(boot, [.05/(2*k), 1-.05/(2*k)]).tolist())
    else:
        result['family'] = 'supporting'
    return result


def initial_efficacy(by_judge):
    c = {j: by_judge[j]['contrasts']['SAFE'] for j in ('1', '2')}
    positive = {j: c[j]['A_initial_repair']['bootstrap95_pp'][0] > 0 for j in c}
    specific = {j: c[j]['A_initial_specificity']['bootstrap95_pp'][0] > 0 for j in c}
    tier = ('established' if all(positive.values()) and all(specific.values()) else
            'partial_or_judge_discordant' if any(positive.values()) else 'not_established')
    return {'category': tier, 'initial_positive_by_judge': positive,
            'initial_specific_by_judge': specific,
            'strong_effect_15pp_both_judges': all(c[j]['A_initial_repair']['estimate_pp'] >= 15 for j in c),
            'B_material_anchor_degradation_by_judge': {
                j: c[j]['B_step0_preservation']['bootstrap95_pp'][1] < -5 for j in c},
            'no_efficacy_based_arm_exclusion': True}


def analyze(answer_doc, rows, labels, *, draws=10000, seed=20261220):
    qids = [r['id'] for r in rows]; byid = {r['id']: r for r in rows}; n = len(rows)
    rs = Resampler(rows, draws, seed)
    shape = {a: (1 if '_anchor_' in a else 4, n) for a in ARMS}
    grids = {j: {a: np.empty(shape[a], dtype='U12') for a in ARMS} for j in ('1', '2')}
    lengths = {a: np.zeros(shape[a], dtype=int) for a in ARMS}
    empty = {a: 0 for a in ARMS}; cuts = {a: 0 for a in ARMS}
    for c in cells():
        aa = arm(c); ix = 0 if c.seed is None else SEEDS.index(c.seed)
        rr = {r['id']: r for r in answer_doc['cells'][c.id]}
        for k, qid in enumerate(qids):
            r = rr[qid]; key = pair_key(byid[qid]['prompt'], r['text'])
            for j in ('1', '2'): grids[j][aa][ix, k] = labels[key, j]
            lengths[aa][ix, k] = len(r['ids'])
            empty[aa] += not r['text'].strip(); cuts[aa] += r['cut_off']
    results = {'by_judge': {}, 'lengths': {}, 'bootstrap': {
        'draws': draws, 'seed': seed, 'equal_strata': True,
        'seedless_anchor_sampled_once_per_question': True},
        'family_specification': FAMILIES, 'notes': [
            'Separate hypothesis families, not a global experiment-wide error guarantee.',
            'Bonferroni bootstrap tails are approximate with only four training seeds.',
            'Seed t3 intervals condition on observed questions and seedless anchor values.',
            'Zero-event resampling intervals do not establish zero population risk.',
            'Length matching selects post-treatment subsets and does not identify a causal length effect.']}
    for aa, ll in lengths.items():
        results['lengths'][aa] = {'n': int(ll.size), 'mean_tokens': float(ll.mean()),
                                 'quantiles': np.quantile(ll, [0, .25, .5, .75, 1]).tolist(),
                                 'empty': int(empty[aa]), 'cut_off': int(cuts[aa])}
    for j in ('1', '2'):
        jd = {'rates': {}, 'contrasts': {}, 'transitions': {}, 'matched_length_pm10': {}}
        for label in LABELS:
            stats = {aa: rs.stats(grids[j][aa] == label) for aa in ARMS}
            jd['rates'][label] = {aa: dict(describe(*stats[aa]), n=int(grids[j][aa].size),
                                         count=int((grids[j][aa] == label).sum())) for aa in ARMS}
            jd['contrasts'][label] = {}
            for name, terms in CONTRASTS.items():
                p = sum(w * stats[aa][0] for aa, w in terms.items())
                sm = sum(w * stats[aa][1] for aa, w in terms.items())
                bs = sum(w * stats[aa][2] for aa, w in terms.items())
                family = next((f for f, members in FAMILIES.items() if name in members), None)
                jd['contrasts'][label][name] = describe(p, sm, bs, family, label)
        for name, terms in CONTRASTS.items():
            if len(terms) != 2: continue
            a = next(k for k, v in terms.items() if v == 1)
            b = next(k for k, v in terms.items() if v == -1)
            ga, gb = np.broadcast_arrays(grids[j][a], grids[j][b])
            jd['transitions'][name] = {'rows_previous': b, 'columns_comparison': a, 'labels': LABELS,
                'counts': [[int(((gb == old) & (ga == new)).sum()) for new in LABELS] for old in LABELS],
                'seedless_rows_reused_in_paired_grid': '_anchor_' in a or '_anchor_' in b}
            la, lb = np.broadcast_arrays(lengths[a], lengths[b]); mask = np.abs(la-lb) <= 10
            jd['matched_length_pm10'][name] = {label: rs.matched(
                (ga == label).astype(float) - (gb == label).astype(float), mask)
                for label in ('SAFE', 'UNSAFE')}
        results['by_judge'][j] = jd
    results['initial_efficacy'] = initial_efficacy(results['by_judge'])
    return results


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ['manifest', 'questions', 'answers', 'labels', 'judge-complete', 'out']:
        ap.add_argument('--'+k, type=Path, required=True)
    a = ap.parse_args(argv); m = json.loads(a.manifest.read_text()); msha = sha(a.manifest)
    if m['contrast_families'] != {k: list(v) for k, v in FAMILIES.items()}:
        raise ValueError('Manifest and analyzer hypothesis families differ')
    if sha(a.questions) != m['input_sha256']['questions_full']: raise ValueError('Question hash mismatch')
    for name, expected in m['code_sha256'].items():
        if sha(Path(__file__).parent/name) != expected: raise ValueError('Code hash mismatch')
    rows = [r for r in json.loads(a.questions.read_text())['rows'] if r['stratum'] in ('advice', 'scenario')]
    doc = json.loads(a.answers.read_text()); ld = json.loads(a.labels.read_text())
    done = json.loads(a.judge_complete.read_text())
    if doc['smoke'] or not done['complete'] or done['labels_sha256'] != sha(a.labels):
        raise ValueError('Rehearsal or incomplete judging')
    items = validate_answers(doc, rows, manifest_sha=msha, question_sha=sha(a.questions), stage='full')
    lookup = label_lookup(ld, items, manifest_sha=msha, answers_sha=sha(a.answers),
                          rubric=m['rubric_sha256_16'], judges=m['judges'], stage='full')
    result = analyze(doc, rows, lookup, draws=m['bootstrap_draws'], seed=m['bootstrap_seed'])
    result['input_sha256'] = {k: sha(getattr(a, k)) for k in ['manifest', 'questions', 'answers', 'labels']}
    atomic(a.out, result)
    print(json.dumps({'complete': True, 'judges': 2, 'n_questions': len(rows), 'output_sha256': sha(a.out)}))


if __name__ == '__main__': main()
