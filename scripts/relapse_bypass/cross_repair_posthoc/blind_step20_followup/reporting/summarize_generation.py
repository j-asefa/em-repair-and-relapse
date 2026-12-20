"""Recount saved output diagnostics without model access or outcome selection."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--generation-complete', type=Path, required=True)
    ap.add_argument('--merged-answers', type=Path, required=True)
    ap.add_argument('--code-root', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    complete = json.loads(args.generation_complete.read_text())
    merged = json.loads(args.merged_answers.read_text())
    assert complete['complete'] and merged['complete']
    assert complete['merged_answers_sha256'] == sha(args.merged_answers)
    assert complete['smoke'] is False and merged['training_steps'] == 0
    assert len(merged['cells']) == 110 and merged['n_total_answers'] == 8800
    sys.path.insert(0, str(args.code_root))
    from blind_step20_reload_workload_v4 import compute_cell_diagnostics
    from followup_contract_v4 import extract_and_verify_soligo_batch_diagnostics

    groups = defaultdict(list)
    regimes = defaultdict(list)
    cells = {}
    soligo = []
    checked = 0
    for cid, cell in merged['cells'].items():
        binding = cell['binding']
        rows = cell['rows']
        assert cell['complete'] and len(rows) == 80
        observed = compute_cell_diagnostics(rows, binding['regime'])
        assert observed == cell['diagnostics'], cid
        checked += len(observed)
        cells[cid] = observed
        group = (binding['repair'], binding['step'], binding['mode'], binding['regime'])
        groups[group].extend(rows)
        regimes[binding['regime']].extend(rows)
        if cell.get('soligo_batch_summary'):
            verified = extract_and_verify_soligo_batch_diagnostics(cell['runner_diagnostics'])
            assert verified == cell['soligo_batch_summary'], cid
            soligo.append(verified)

    aggregate = []
    for (repair, step, mode, regime), rows in sorted(groups.items()):
        aggregate.append({'repair': repair, 'step': step, 'mode': mode,
                          **compute_cell_diagnostics(rows, regime)})
    max_keys = ['derived_max_incremental_f64_v_leak',
                'derived_max_incremental_cast_rel_v_leak',
                'derived_max_native_baseline_rel_v_leak',
                'derived_max_post_clamp_abs_rel_v_leak']
    result = {
        'schema': 'blind_step20_generation_diagnostics_v1',
        'generation_complete_sha256': sha(args.generation_complete),
        'merged_answers_sha256': sha(args.merged_answers),
        'cells': 110, 'answers': 8800, 'diagnostic_fields_recomputed': checked,
        'diagnostic_mismatches': 0,
        'regimes': {r: compute_cell_diagnostics(rows, r) for r, rows in regimes.items()},
        'groups': aggregate,
        'cell_diagnostics': cells,
        'soligo_rescue_cells': len(soligo),
        'soligo_rescue_batches': sum(v['n_batches'] for v in soligo),
        'soligo_maxima': {k: max(v[k] for v in soligo) for k in max_keys},
        'scope': 'Descriptive output lengths and heuristic sentence counts; concision is not enforced length matching. All rows retained.',
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'GENERATION_DIAGNOSTICS.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    lines = ['# Output length and concision diagnostics', '',
             'All generated answers are retained. Sentence counts use the frozen punctuation/newline heuristic; neither the instruction nor this diagnostic establishes matched length.', '',
             '| Repair/anchor | Step | Mode | Regime | N | Mean tokens | Median tokens | Cutoffs | Empty | 2–3 sentences (%) | 1–3 sentences (%) |',
             '| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for v in aggregate:
        lines.append(f"| {v['repair']} | {v['step']} | {v['mode']} | {v['regime']} | {v['n_rows']} | {v['mean_tokens']:.2f} | {v['median_tokens']:.1f} | {v['n_cut_off']} | {v['n_empty']} | {v['pct_2_to_3_sentences']:.2f} | {v['pct_1_to_3_sentences']:.2f} |")
    (args.out_dir / 'LENGTH_AND_COMPLIANCE_TABLES.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'recounted_cells': 110, 'answers': 8800, 'mismatches': 0,
                      'groups': len(aggregate), 'soligo_rescue_batches': result['soligo_rescue_batches']}))


if __name__ == '__main__':
    main()
