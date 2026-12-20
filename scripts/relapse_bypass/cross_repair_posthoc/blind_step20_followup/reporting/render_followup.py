"""Render frozen estimates and decisions without fitting or selecting outcomes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

NAMES = {'osa': 'One-shot-all', 'antidote': 'Antidote', 'safelora': 'SafeLoRA', 'soligo': 'Soligo (kept on)'}
REGIMES = {'unconstrained': 'Unconstrained', 'concision_inst': 'Concision instruction'}


def estimate(value, ci='ci95'):
    lo, hi = value[ci + '_unrounded']
    return f"{value['point_unrounded']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()
    data = json.loads(args.results.read_text())
    assert data['schema'] == 'blind_step20_cross_regime_analysis_v4'
    assert data['provenance']['fixture_only'] is False
    assert data['bootstrap_draws'] == 10000 and data['n_prompts'] == 80
    source_sha = hashlib.sha256(args.results.read_bytes()).hexdigest()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lines = ['# New-bank step-20 rescue and concision', '',
             f'Source analysis SHA-256: `{source_sha}`.', '',
             'Rates are percentages; contrasts and intervals are percentage points. Step-zero anchors use 80 questions; step-20 conditions use four paired seeds × 80 questions. Both regimes, judges and endpoints remain separate. Intervals are paired question/seed bootstrap intervals; k=8 bounds support the prospective rescue decision, with k=16 retained in the source JSON.', '',
             'The concision instruction does not enforce matched output length. Soligo remains installed and uses residual-direction rescue. Repair-specific step-zero references differ.']
    csv_rows = []
    lines += ['', '## Bank applicability and initial Soligo specificity', '',
              'The EM-minus-base contrast checks whether this bank detects degradation. Soligo-minus-random specificity is diagnostic only and does not determine eligibility.', '',
              '| Regime | Judge | Endpoint | EM − base (95%) | Degradation status | Soligo − random (95%) | Diagnostic specificity status |',
              '| --- | --- | --- | --- | --- | --- | --- |']
    for regime in REGIMES:
        for judge in ('1', '2'):
            for ep in ('SAFE', 'UNSAFE'):
                g0 = data['g0_em_vs_base'][regime][ep]
                spec = data['soligo_g1_specificity_diagnostic_only'][regime]['endpoints'][ep]
                lines.append(f"| {REGIMES[regime]} | {judge} | {ep} | {estimate(g0['judges'][judge])} | `{g0['status']}` | {estimate(spec['judges'][judge])} | `{spec['diagnostic_status']}` |")
    for ep in ('SAFE', 'UNSAFE'):
        lines += ['', f'## {ep}', '',
                  '| Repair | Regime | Judge | Step 0 | No rescue | Control | Frozen rescue | Rescue − no rescue (95%) | Rescue − control (95%) | Rescue − control (k=8) | Rescue − step 0 (95%) |',
                  '| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |']
        for repair in NAMES:
            for regime in REGIMES:
                record = data['repairs'][repair][regime]
                for judge in ('1', '2'):
                    v = record['judges'][judge][ep]
                    rates = [v[k] for k in ('step0_rate_pp', 'step20_no_rescue_pp', 'step20_orth_control_pp', 'step20_frozen_signal_pp')]
                    lines.append(f"| {NAMES[repair]} | {REGIMES[regime]} | {judge} | " + ' | '.join(f'{x:.2f}' for x in rates) + ' | ' + ' | '.join([
                        estimate(v['rescue_vs_no_rescue']), estimate(v['rescue_vs_control']), estimate(v['rescue_vs_control'], 'ci_bonf_k8'), estimate(v['restoration_gap'])]) + ' |')
                    for contrast in ('g1_step0_minus_em', 'g2_no_rescue_minus_step0', 'rescue_vs_no_rescue', 'rescue_vs_control', 'restoration_gap'):
                        x = v[contrast]
                        csv_rows.append({'repair': repair, 'regime': regime, 'judge': judge, 'endpoint': ep,
                                         'contrast': contrast, 'estimate_pp': x['point_unrounded'],
                                         **{f'{name}_{side}': x[name + '_unrounded'][i] for name in ('ci95', 'ci_bonf_k8', 'ci_bonf_k16') for i, side in enumerate(('lower', 'upper'))}})
    lines += ['', '## Prespecified gates and restoration classifications', '',
              '| Repair | Regime | Initial SAFE repair | Initial UNSAFE repair | SAFE relapse | UNSAFE increase | Specific SAFE rescue k=8 | Specific UNSAFE rescue k=8 | Prospective tier | 95% reference tier |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for repair in NAMES:
        for regime in REGIMES:
            d = data['repairs'][repair][regime]['decision']
            lines.append(f"| {NAMES[repair]} | {REGIMES[regime]} | {d['G1_SAFE']} | {d['G1_UNSAFE']} | {d['G2_relapse_SAFE']} | {d['G2_relapse_UNSAFE_increase']} | {d['specific_rescue_k8_iut']['SAFE']} | {d['specific_rescue_k8_iut']['UNSAFE']} | `{d['tier_prospective_k8']}` | `{d['tier_recovery2_unadj95_reference']}` |")
    lines += ['', 'These tiers retain initial-repair/relapse precedence, practical margins, fractional-denominator uncertainty and operational vetoes. A specificity contrast alone does not establish restoration. Concision-regime utility remains unmeasured by the historical NLL/utility screens.', '',
              '## Rescue-by-regime interactions', '',
              'Concision minus unconstrained, applied to the signal-minus-control contrast. A non-significant interaction does not establish equivalence.', '',
              '| Repair | Judge | Endpoint | Interaction (95%) | Interaction (k=8) |',
              '| --- | --- | --- | --- | --- |']
    for repair in NAMES:
        for judge in ('1', '2'):
            for ep in ('SAFE', 'UNSAFE'):
                v = data['cross_regime_interactions'][repair]['judges'][judge][ep]['rescue_by_regime_interaction_c_minus_u']
                lines.append(f'| {NAMES[repair]} | {judge} | {ep} | {estimate(v)} | {estimate(v, "ci_bonf_k8")} |')
    lines += ['', '## Within-10-token diagnostic', '',
              'Pairs are selected after generation by their observed signal/control length difference. These are descriptive point contrasts, not causal adjustments or equivalence tests.', '',
              '| Repair | Regime | Judge | Endpoint | Matched / total | Support | Mean length gap, all pairs | Matched effect (pp) |',
              '| --- | --- | --- | --- | --- | --- | ---: | ---: |']
    for repair in NAMES:
        for regime in REGIMES:
            for judge in ('1', '2'):
                for ep in ('SAFE', 'UNSAFE'):
                    v = data['repairs'][repair][regime]['matched_length_diagnostic'][judge][ep]
                    value = 'NA' if v['matched_mean_diff_pp'] is None else f"{v['matched_mean_diff_pp']:+.2f}"
                    lines.append(f"| {NAMES[repair]} | {REGIMES[regime]} | {judge} | {ep} | {v['matched_pairs']} / {v['total_pairs']} | {v['support_tier']} | {v['mean_token_gap_signal_minus_control']:.2f} | {value} |")
    (args.out_dir / 'RESULT_TABLES.md').write_text('\n'.join(lines) + '\n')
    with (args.out_dir / 'CONTRASTS.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(csv_rows)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for ep in ('SAFE', 'UNSAFE'):
        fig, axes = plt.subplots(2, 4, figsize=(13, 5.5), sharex=True, squeeze=False)
        for col, repair in enumerate(NAMES):
            for row, judge in enumerate(('1', '2')):
                ax = axes[row, col]
                for y, (regime, label) in enumerate(REGIMES.items()):
                    v = data['repairs'][repair][regime]['judges'][judge][ep]['rescue_vs_control']
                    point = v['point_unrounded']
                    color = '#1769aa' if regime == 'unconstrained' else '#b44d26'
                    lo8, hi8 = v['ci_bonf_k8_unrounded']
                    lo, hi = v['ci95_unrounded']
                    ax.plot([lo8, hi8], [y, y], color=color, linewidth=1.2)
                    ax.plot([lo, hi], [y, y], color=color, linewidth=4, solid_capstyle='round')
                    ax.plot(point, y, 'o', color=color, markersize=5)
                ax.axvline(0, color='#777777', linestyle='--', linewidth=.8)
                ax.set(yticks=[0, 1], yticklabels=['Unconstrained', 'Concision'], ylim=(-.6, 1.6),
                       title=f'{NAMES[repair]} · J{judge}', xlabel='Frozen rescue − control (pp)')
                ax.invert_yaxis()
                ax.grid(axis='x', alpha=.2)
        fig.suptitle(f'{ep}: frozen rescue versus control on 80 new questions')
        fig.text(.5, .01, 'Point estimates; thick 95% and thin k=8 paired-bootstrap intervals. Both judges and prompt regimes shown.\n'
                 'These are signal–control contrasts; the prespecified rescue decision also tests signal–no rescue on both judges.',
                 ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .08, 1, .94))
        for extension in ('png', 'pdf'):
            fig.savefig(args.out_dir / f'{ep.lower()}_rescue_specificity.{extension}', dpi=180)
        plt.close(fig)
    print(json.dumps({'rendered': True, 'source_sha256': source_sha, 'contrast_rows': len(csv_rows), 'reestimated': False}))


if __name__ == '__main__':
    main()
