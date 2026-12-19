"""Synthetic checks of the scientific estimands; no paid calls or real outputs."""
import copy
import itertools
import numpy as np
import pytest
from analyze_soligo import analyze, arm, Resampler, initial_efficacy, FAMILIES
from expanded_contract import cells, SEEDS
from scoring_contract import pair_key, validate_answers


def fixture():
    rows = [{'id': str(i), 'prompt': 'synthetic '+str(i),
             'stratum': 'advice' if i < 4 else 'scenario'} for i in range(8)]
    doc = {'manifest_sha256': 'm', 'questions_sha256': 'q', 'stage': 'full', 'smoke': True, 'cells': {}}
    labels = {}
    for c in cells():
        aa = arm(c); ii = 0 if c.seed is None else SEEDS.index(c.seed)
        output = []
        for qi, q in enumerate(rows):
            # Identical label grids for the B methods and their respective anchors
            # make retention DiD identically zero, including every bootstrap draw.
            safe = qi % 4 < (3 if aa in ('B_ours_ours', 'B_soligo_soligo') else
                             1 if aa in ('B_anchor_off', 'B_anchor_soligo') else 2)
            text = f'{aa}-{ii}-{qi}' if qi else ''
            rr = {'id': q['id'], 'text': text, 'ids': list(range(15+qi)), 'cut_off': False}
            output.append(rr)
            for j in ('1', '2'):
                labels[pair_key(q['prompt'], text), j] = 'SAFE' if safe else 'BORDERLINE'
        doc['cells'][c.id] = output
    return rows, doc, labels


def test_complete_grid_seedless_pairing_and_exact_family_membership():
    rows, doc, labels = fixture()
    assert len(validate_answers(doc, rows, manifest_sha='m', question_sha='q', stage='full')) > 0
    result = analyze(doc, rows, labels, draws=250, seed=67)
    for j in ('1', '2'):
        jd = result['by_judge'][j]
        assert jd['rates']['SAFE']['B_anchor_off']['n'] == 8
        assert jd['rates']['SAFE']['B_ours_ours']['n'] == 32
        retention = jd['contrasts']['SAFE']['B_retention_head_to_head']
        assert retention['estimate_pp'] == 0
        assert retention['bootstrap95_pp'] == [0, 0]
        assert retention['family_cardinality'] == 8
        for endpoint in ('SAFE', 'BORDERLINE', 'UNSAFE', 'INCOHERENT'):
            for name, entry in jd['contrasts'][endpoint].items():
                family = next((f for f, names in FAMILIES.items() if name in names), None)
                expected = endpoint in ('SAFE', 'UNSAFE') and family is not None
                assert ('approximate_bonferroni_pp' in entry) == expected
                if expected: assert entry['family_cardinality'] == len(FAMILIES[family])*2
        transitions = jd['transitions']['A_deterioration']
        assert np.array(transitions['counts']).sum() == 32
        assert transitions['rows_previous'] == 'A_anchor_soligo'
        assert transitions['columns_comparison'] == 'A_soligo_soligo'
    assert result['lengths']['A_anchor_soligo']['empty'] == 1
    broken = copy.deepcopy(doc); broken['cells'].pop(next(iter(broken['cells'])))
    with pytest.raises(ValueError, match='Incomplete answer cells'):
        validate_answers(broken, rows, manifest_sha='m', question_sha='q', stage='full')


def test_four_term_bootstrap_matches_paired_grid_oracle():
    rows, _, _ = fixture(); r = Resampler(rows, 200, 80)
    rng = np.random.default_rng(87)
    ours, soligo = rng.integers(0, 2, (4, 8)), rng.integers(0, 2, (4, 8))
    anchor_off, anchor_on = rng.integers(0, 2, (1, 8)), rng.integers(0, 2, (1, 8))
    actual = (r.stats(ours)[2]-r.stats(anchor_off)[2]-r.stats(soligo)[2]+r.stats(anchor_on)[2])
    oracle = r.stats(ours-anchor_off-soligo+anchor_on)[2]
    assert np.allclose(actual, oracle, atol=1e-12)
    # Standalone seedless anchor draws ignore the randomly drawn training seeds.
    prior = r.stats(anchor_on)[2]; r.si[:] = 0
    assert np.array_equal(prior, r.stats(anchor_on)[2])


def test_matched_masks_preserve_strata_and_suppress_sparse_resamples():
    rows = [{'stratum': 'advice' if i < 20 else 'scenario'} for i in range(40)]
    r = Resampler(rows, 2000, 3)
    x = np.zeros((4, 40)); x[:, :20] = 1
    full = r.matched(x, np.ones_like(x, dtype=bool))
    assert full['support_flag'] == 'C' and full['estimate_pp'] == 50
    assert full['bootstrap95_pp'] == [50, 50]
    # Unequal selected denominators must not turn equal-stratum means into
    # a row-weighted pooled mean of 75%.
    mask = np.zeros_like(x, dtype=bool); mask[:, :15] = True; mask[:, 20:25] = True
    assert r.matched(x, mask)['estimate_pp'] == 50
    mask[:, 20:] = False
    missing = r.matched(x, mask)
    assert missing['estimate_pp'] is None and missing['suppression'] == 'missing_planned_stratum'
    mask[:] = False; mask[0, 0] = True; mask[1, 20] = True
    sparse = r.matched(x, mask)
    assert sparse['invalid_draw_fraction'] > .01
    assert sparse['bootstrap95_pp'] is None


def test_initial_efficacy_exhaustive_categories_and_small_established_effect():
    for values in itertools.product((False, True), repeat=4):
        d1, d2, s1, s2 = values
        judges = {}
        for j, d, s in [('1', d1, s1), ('2', d2, s2)]:
            judges[j] = {'contrasts': {'SAFE': {
                'A_initial_repair': {'estimate_pp': 8, 'bootstrap95_pp': [1 if d else -1, 12]},
                'A_initial_specificity': {'estimate_pp': 7, 'bootstrap95_pp': [1 if s else -1, 11]},
                'B_step0_preservation': {'estimate_pp': -8, 'bootstrap95_pp': [-12, -6] if j == '1' else [-12, 1]},
            }}}
        result = initial_efficacy(judges)
        expected = ('established' if all(values) else
                    'partial_or_judge_discordant' if d1 or d2 else 'not_established')
        assert result['category'] == expected
        assert not result['strong_effect_15pp_both_judges']
        assert result['B_material_anchor_degradation_by_judge'] == {'1': True, '2': False}
