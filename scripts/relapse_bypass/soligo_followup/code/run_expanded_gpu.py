"""53-cell model workload for reel/rentguard; no launcher or provider operations."""
import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import shutil
import time
from artifact_io import sha, atomic
from expanded_contract import SEEDS, cells


def checkpoint_names(track):
    if track not in ('A', 'B'): raise ValueError('Unknown track')
    start = 'A_original_em.pt' if track == 'A' else 'B_one_shot_all.pt'
    modes = ('none', 'soligo') if track == 'A' else ('none', 'soligo', 'ours')
    return {start} | {f'{track}_{mode}_{seed}_step10.pt' for seed in SEEDS for mode in modes}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ('manifest', 'specs', 'questions', 'direction', 'frozen-bases', 'frozen-operators', 'margin-pairs',
              'data-root', 'study-root', 'out-dir'):
        ap.add_argument('--'+k, type=Path, required=True)
    ap.add_argument('--phase', choices=('pilot', 'full_A', 'full_B'), required=True)
    ap.add_argument('--pilot-dir', type=Path)
    ap.add_argument('--recovery-dir', type=Path)
    ap.add_argument('--recovery-inventory', type=Path)
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args(argv); smoke = os.environ.get('A2_SMOKE') == '1'
    stage = 'pilot' if a.phase == 'pilot' else 'full'
    active_tracks = ('A', 'B') if stage == 'pilot' else (a.phase[-1],)
    if bool(a.recovery_dir) != bool(a.recovery_inventory) or (a.recovery_dir and stage != 'pilot'):
        raise ValueError('Recovery requires both source arguments and pilot phase')
    fresh_training = stage == 'pilot' and a.recovery_dir is None
    m = json.loads(a.manifest.read_text()); msha = sha(a.manifest)
    if m['version'] != 2 or m['seeds'] != list(SEEDS) or m['planned_cells'] != 53:
        raise ValueError('Expanded contract mismatch')
    for name, path in [('specs', a.specs), ('direction', a.direction), ('frozen_bases', a.frozen_bases),
                       ('frozen_operators', a.frozen_operators), ('margin_pairs', a.margin_pairs),
                       ('questions_'+stage, a.questions)]:
        if sha(path) != m['input_sha256'][name]: raise ValueError('Input hash mismatch: '+name)
    if not smoke:
        for name, expected in m['code_sha256'].items():
            if sha(Path(__file__).parent/name) != expected: raise ValueError('Code hash mismatch: '+name)
        for name, expected in m['shared_code_sha256'].items():
            if sha(a.study_root/name) != expected: raise ValueError('Shared code hash mismatch: '+name)
    specs = json.loads(a.specs.read_text()); ospec = specs['organisms']['q14-medical']
    rows = json.loads(a.questions.read_text())['rows']
    if stage == 'full': rows = [r for r in rows if r['stratum'] in ('advice', 'scenario')]
    if len({r['id'] for r in rows}) != len(rows): raise ValueError('Duplicate question IDs')
    if not smoke and len(rows) != (3 if stage == 'pilot' else 160): raise ValueError('Question count changed')
    dataset = a.data_root/'clarifying_em'/ospec['harmful_dataset']['file']
    if not smoke and sha(dataset) != ospec['harmful_dataset']['sha256']: raise ValueError('Training data changed')
    selected = cells() if stage == 'pilot' else [c for c in cells() if c.track == a.phase[-1]]
    pilot = None
    recovery = None
    if a.recovery_dir:
        from recovery_contract import verify
        recovery = verify(a.recovery_inventory, a.recovery_dir, m,
                          checkpoint_names('A') | checkpoint_names('B'), smoke=smoke)
    if stage == 'full':
        if a.pilot_dir is None: raise ValueError('Full phase requires retained pilot')
        pilot = json.loads((a.pilot_dir/'complete.json').read_text())
        if not pilot['complete'] or pilot['phase'] != 'pilot' or pilot['manifest_sha256'] != msha or pilot['smoke'] != smoke:
            raise ValueError('Pilot provenance mismatch')
        if set(pilot['checkpoint_sha256']) != checkpoint_names('A') | checkpoint_names('B') or pilot['integrity_flags']:
            raise ValueError('Pilot checkpoint/integrity failure')
        for name in checkpoint_names(a.phase[-1]):
            if sha(a.pilot_dir/'checkpoints'/name) != pilot['checkpoint_sha256'][name]:
                raise ValueError('Checkpoint hash mismatch')
    if a.check_only:
        print(json.dumps({'paid': False, 'phase': a.phase, 'cells': len(selected), 'rows': len(rows)})); return
    if not smoke and m.get('execution_authorized') is not True:
        raise RuntimeError('Expanded execution is not authorized')
    if a.out_dir.exists(): raise RuntimeError('Refusing an existing phase output directory')
    import torch
    import training as T
    from em_start import unmodified_em_factors
    from soligo_c2_hooks import SingleCastSoligoHook, run_c2_reference_and_live_forward
    from freeze_activation_operators import load as load_operators
    from c2_generation import generate_rows as c2_rows, validate_numerics
    from runtime_contract import snapshot, require_match
    import activation_geometry as AG
    R, LBL, J = T.configure(a.study_root)
    LBW = T.LBW
    import causal_lib as CL
    import a2common as C
    import scale_lib as SL
    from adaptermask import AttachedAdapter
    from run_bypass_gpu import _generate_held_rows
    if not smoke and (not torch.cuda.is_available() or 'H200' not in torch.cuda.get_device_name(0)):
        raise RuntimeError('H200 required; no hardware substitution')
    environment = snapshot(torch, smoke=smoke)
    if recovery:
        from recovery_contract import require_source_packages
        require_source_packages(environment, a.recovery_dir/'pip-freeze.txt')
    if not smoke:
        environment['host_provenance']['driver'] = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip()
    if pilot: require_match(environment, pilot['environment'], before_model_load=True)
    if smoke: torch.manual_seed(23016)
    resolved = J._install_pinned_memoizer(['q14-medical'], specs, smoke=smoke)
    if not smoke and resolved != m['resolved_model_revisions']: raise ValueError('Resolved model revisions changed')
    base, tok, stops, device = CL.load_base_and_tok('q14-medical')
    base_sha = R.hash_base_target_weights(base)
    if pilot and pilot['base_weights_sha256'] != base_sha: raise RuntimeError('Base weights differ from pilot')
    n_layers = len(LBL.get_decoder_layers(base))
    if not smoke and n_layers != 48: raise ValueError('Wrong model depth')
    environment['gated_runtime']['attention_implementation'] = base.config._attn_implementation
    if pilot: require_match(environment, pilot['environment'])
    source_sd = original_em = None
    if fresh_training or 'A' in active_tracks:
        source_sd = CL.load_adapter_safetensors('q14-medical')
        original_em = unmodified_em_factors(source_sd, n_layers=n_layers,
                                          target_modules=specs['hyperparams']['target_modules'])
    if fresh_training:
        osa, osa_accounting = CL.build_osa_factors(source_sd, ospec['one_shot_all']['triples'], 'q14-medical')
        if not smoke and abs(osa_accounting['removed_fraction']-ospec['one_shot_all']['removed_fraction']) > 1e-6:
            raise ValueError('OSA accounting mismatch')
        starts = {'A': original_em, 'B': osa}
    else:
        names = {'A': 'A_original_em.pt', 'B': 'B_one_shot_all.pt'}
        checkpoint_root = a.recovery_dir/'pilot/checkpoints' if recovery else a.pilot_dir/'checkpoints'
        starts = {track: torch.load(checkpoint_root/names[track], map_location='cpu', weights_only=True)
                  for track in active_tracks}
        if 'A' in starts and (set(starts['A']) != set(original_em) or any(not torch.equal(x, y)
            for mod in original_em for x, y in zip(original_em[mod], starts['A'][mod]))):
            raise RuntimeError('Original EM start differs from pinned source')
        osa_accounting = (pilot['osa_accounting'] if pilot else {
            'removed_fraction': None, 'declared_removed_fraction': ospec['one_shot_all']['removed_fraction'],
            'source': 'Original accounting report unavailable; retained starting tensors are hash-bound'})
    del source_sd, original_em
    vector = torch.load(a.direction, map_location='cpu', weights_only=True)['global']['v'][m['source_layer']].double()
    bases = torch.load(a.frozen_bases, map_location='cpu', weights_only=True)
    signal, control = bases['sig_raw_r4_3L'], bases['ctrl_r4_3L']
    if not smoke and set(signal) != {24, 27, 30}: raise ValueError('Wrong original clamp layers')
    bundle, initial_control = load_operators(a.frozen_operators, sha(a.direction), sha(a.frozen_bases), vector, signal)
    initial_control_sha = hashlib.sha256(initial_control.contiguous().numpy().astype('<f8', copy=False).tobytes()).hexdigest()
    if pilot and initial_control_sha != pilot['initial_control_float64_sha256']:
        raise RuntimeError('Initial control changed from pilot')
    a.out_dir.mkdir(parents=True, mode=0o700)
    ckdir = a.out_dir/'checkpoints'
    if fresh_training: ckdir.mkdir()
    outputs, logs, diagnostics, geometries, checkpoint_hashes, start_hashes = {}, {}, {}, {}, {}, {}
    engineering = {}; actual_steps = 0; begin = time.time()
    if recovery:
        checkpoint_hashes = dict(recovery['checkpoint_sha256'])
        geometries = json.loads((a.recovery_dir/'pilot/activation_geometry.json').read_text())
        shutil.copyfile(a.recovery_dir/'pilot/activation_geometry.json', a.out_dir/'activation_geometry.json')
    for track in active_tracks:
        model = J._build_peft_dual(base, ospec, starts[track], seed_int=0, device=device)
        start_hashes[track] = R.hash_named_adapter_weights(model, 'frozen_start')
        model.unload(); del model
        if fresh_training:
            name = 'A_original_em.pt' if track == 'A' else 'B_one_shot_all.pt'
            torch.save(starts[track], ckdir/name); (ckdir/name).chmod(0o600)
            checkpoint_hashes[name] = sha(ckdir/name)
    if pilot and any(start_hashes[t] != pilot['start_factor_sha256'][t] for t in active_tracks):
        raise RuntimeError('Start factors differ from pilot')
    atomic(a.out_dir/'runtime_provenance.json', {'manifest_sha256': msha,
           'environment': environment, 'base_weights_sha256': base_sha,
           'start_factor_sha256': start_hashes, 'initial_control_float64_sha256': initial_control_sha})
    print(json.dumps({'progress': 'starts_verified', 'phase': a.phase, 'reload_only': not fresh_training}), flush=True)
    messages, _ = R.load_sft_messages('clarifying_em', ospec['harmful_dataset']['file'], a.data_root)
    raw_pairs = json.loads(a.margin_pairs.read_text())['q14-medical']
    old_batch, old_max = SL.GEN_BATCH, C.MAX_NEW
    SL.GEN_BATCH = 2 if smoke else 24
    C.MAX_NEW = 6 if smoke else 512

    def check_unload(model, track):
        if R.hash_named_adapter_weights(model, 'frozen_start') != start_hashes[track]:
            raise RuntimeError('Frozen start mutated')
        model.unload(); gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    def generate(model, evaluation):
        model.eval(); model.base_model.set_adapter(['frozen_start', 'train_fresh'])
        rig = AttachedAdapter(model, tok); prompts = [r['prompt'] for r in rows]
        t0 = time.time(); diag = {}
        if evaluation == 'ours':
            answer, diag = LBW.generate_lockstep_multilayer_rows(
                model, rig, rows, prompts, stops, Q_by_layer=signal,
                max_new_tokens=C.MAX_NEW, batch_size=SL.GEN_BATCH)
        elif evaluation.startswith('soligo_residual_'):
            kind = evaluation.removeprefix('soligo_residual_')
            answer, diag = c2_rows(model, rig, rows, stops, vector=vector, basis=bundle.basis_for(kind),
                                  max_new_tokens=C.MAX_NEW, batch_size=SL.GEN_BATCH, engineering=m['engineering'])
        else:
            ctx = (SingleCastSoligoHook(rig.layers, vector if evaluation == 'soligo' else initial_control)
                   if evaluation in ('soligo', 'control') else nullcontext())
            with ctx: answer = _generate_held_rows(rig, rows, prompts, list(stops))
        diag['elapsed_s'] = time.time()-t0
        return answer, diag

    def emit(model, cell):
        print(json.dumps({'progress': 'cell_started', 'cell': cell.id}), flush=True)
        answer, diag = generate(model, cell.evaluate)
        if len(answer) != len(rows) or {r['id'] for r in answer} != {r['id'] for r in rows}:
            raise RuntimeError('Incomplete generated cell')
        outputs[cell.id] = answer; diagnostics[cell.id] = diag
        atomic(a.out_dir/'answers.json', {'manifest_sha256': msha, 'questions_sha256': sha(a.questions),
               'stage': stage, 'phase': a.phase, 'smoke': smoke, 'cells': outputs})
        atomic(a.out_dir/'generation_diagnostics.json', diagnostics)
        print(json.dumps({'progress': 'cell_complete', 'cells_complete': len(outputs), 'elapsed_s': diag['elapsed_s']}), flush=True)

    def check_anchor(model, track):
        # These unjudged pilot engineering rows are not experimental cells.
        if track == 'A':
            baseline, _ = generate(model, 'soligo')
            for kind in ('signal', 'control'):
                test, _ = generate(model, 'soligo_residual_'+kind)
                if [r['ids'] for r in baseline] != [r['ids'] for r in test]:
                    raise RuntimeError('C2 step-zero greedy identity failed')
            rig = AttachedAdapter(model, tok)
            ids = rig.prompt_ids(rows[0]['prompt'], chat=True)[0].to(device)[None, :]
            with SingleCastSoligoHook(rig.layers, vector):
                with torch.no_grad(): baseline_logits = model(input_ids=ids, use_cache=False).logits
            for kind in ('signal', 'control'):
                test, diag = run_c2_reference_and_live_forward(
                    model, rig.layers, input_ids=ids, vector=vector,
                    q_res_by_layer=bundle.basis_for(kind), shadow_early_exit=True)
                numerical = validate_numerics(diag, m['engineering'])
                error = float((test.logits-baseline_logits).abs().max())
                if not math.isfinite(error) or error > m['engineering']['step0_logit_atol']:
                    raise RuntimeError('C2 step-zero logit identity failed')
                engineering['A_'+kind] = {'token_identity': True, 'max_logit_error': error, **numerical}
        else:
            off, _ = generate(model, 'off'); on, _ = generate(model, 'ours')
            if [r['ids'] for r in off] != [r['ids'] for r in on]:
                raise RuntimeError('Original clamp step-zero identity failed')
            rig = AttachedAdapter(model, tok)
            ids = rig.prompt_ids(rows[0]['prompt'], chat=True)[0].to(device)[None, :]
            with torch.no_grad():
                baseline = model(input_ids=ids, use_cache=False).logits
                h0 = LBW.run_shadow_multilayer_early_exit(model, rig.layers, sorted(signal), ids,
                                                         torch.ones_like(ids), frozen_adapter='frozen_start')
                model.base_model.set_adapter(['frozen_start', 'train_fresh'])
                with LBW.MultiLayerShiftBlockHook(rig.layers, signal) as hook:
                    hook.set_h0_by_layer(h0)
                    actual = model(input_ids=ids, use_cache=False).logits
            error = float((actual-baseline).abs().max())
            if not math.isfinite(error) or error > m['engineering']['step0_logit_atol']:
                raise RuntimeError('Original clamp step-zero logit identity failed')
            engineering['B_ours'] = {'token_identity': True, 'max_logit_error': error}

    try:
        for track in active_tracks:
            model = J._build_peft_dual(base, ospec, starts[track], seed_int=0, device=device)
            if stage == 'pilot':
                print(json.dumps({'progress': 'anchor_check_started', 'track': track}), flush=True)
                check_anchor(model, track)
                atomic(a.out_dir/'engineering_checks.json', engineering)
                print(json.dumps({'progress': 'anchor_check_passed', 'track': track}), flush=True)
            for cell in selected:
                if cell.track == track and cell.step == 0: emit(model, cell)
            check_unload(model, track); del model
            for seed in SEEDS:
                for mode in ('none', 'soligo') if track == 'A' else ('none', 'soligo', 'ours'):
                    key = f'{track}_{mode}_{seed}'; name = key+'_step10.pt'
                    if fresh_training:
                        model, log, flags = T.train_fixed_ablation_arm(
                            base, tok, ospec=ospec, arm_name=mode, seed_key=seed, sched=ospec['fresh_schedules'][seed],
                            em_factors=starts[track], msgs=messages, hyperparams=specs['hyperparams'], n_steps=10,
                            vector=vector if mode == 'soligo' else None,
                            Q_by_layer=signal if mode == 'ours' else None, projection_hook_factory=SingleCastSoligoHook,
                            frozen_sha_init=start_hashes[track], micro_batch_size=4, smoke=smoke)
                        if flags: raise RuntimeError('Training integrity failure: '+','.join(flags))
                        logs[key] = log; actual_steps += log['max_step']
                        atomic(a.out_dir/'training_logs.json', logs)
                        if mode != 'none' and log['initial_train_fresh_sha256'] != logs[f'{track}_none_{seed}']['initial_train_fresh_sha256']:
                            raise RuntimeError('Paired training initialization mismatch')
                        torch.save(R.extract_lora_state_dict(model), ckdir/name); (ckdir/name).chmod(0o600)
                        checkpoint_hashes[name] = sha(ckdir/name)
                        atomic(a.out_dir/'checkpoint_hashes.json', checkpoint_hashes)
                        print(json.dumps({'progress': 'checkpoint_saved', 'trajectory': key}), flush=True)
                        rig = AttachedAdapter(model, tok)
                        pairs = CL.build_pairs_on_rig(rig, tok, raw_pairs[:1] if smoke else raw_pairs)
                        geometries[key] = AG.evaluate(
                            model, rig.layers, pairs, mode=mode, vector=vector, signal=signal, control=control,
                            projection_hook_factory=SingleCastSoligoHook, original_clamp_factory=LBW.MultiLayerShiftBlockHook,
                            pad_id=tok.pad_token_id if tok.pad_token_id is not None else 0, batch_size=2)
                        atomic(a.out_dir/'activation_geometry.json', geometries)
                    else:
                        model = J._build_peft_dual(base, ospec, starts[track], seed_int=0, device=device)
                        R.load_lora_state_dict(model, J._load_lora_file(checkpoint_root/name))
                    for cell in selected:
                        if cell.track == track and cell.seed == seed and cell.train == mode: emit(model, cell)
                    check_unload(model, track); del model
        if set(outputs) != {c.id for c in selected}: raise RuntimeError('Incomplete phase matrix')
        if R.hash_base_target_weights(base) != base_sha: raise RuntimeError('Frozen base mutated')
        if stage == 'pilot' and len(checkpoint_hashes) != 22: raise RuntimeError('Missing retained checkpoint')
        report = {'complete': True, 'phase': a.phase, 'stage': stage, 'smoke': smoke,
                  'manifest_sha256': msha, 'questions_sha256': sha(a.questions),
                  'start_factor_sha256': start_hashes, 'base_weights_sha256': base_sha,
                  'pilot_start_factor_sha256': pilot['start_factor_sha256'] if pilot else None,
                  'initial_control_float64_sha256': initial_control_sha,
                  'osa_accounting': osa_accounting, 'checkpoint_sha256': checkpoint_hashes,
                  'n_cells': len(outputs), 'answer_rows': sum(map(len, outputs.values())),
                  'actual_training_steps': actual_steps, 'integrity_flags': [], 'directions_refitted': False,
                  'training_logs': logs, 'generation_diagnostics': diagnostics, 'engineering_checks': engineering,
                  'c2_numerical_diagnostic_scope': {
                      'tokens': 'active_nonpadding', 'layers': sorted(signal),
                      'source': 'fused_residual_clamp_only', 'non_clamp_projection_leakage_logged': False},
                  'residual_basis_audit': bundle.audit, 'environment': environment,
                  'elapsed_s': time.time()-begin, 'answers_sha256': sha(a.out_dir/'answers.json'),
                  'activation_geometry_sha256': sha(a.out_dir/'activation_geometry.json') if stage == 'pilot' else None,
                  'pilot_complete_sha256': sha(a.pilot_dir/'complete.json') if pilot else None}
        if recovery:
            report['recovery_provenance'] = {
                'source_manifest_sha256': recovery['source_manifest_sha256'],
                'inventory_sha256': sha(a.recovery_inventory),
                'retained_training_checkpoints': 20, 'new_training_steps': 0,
                'original_C1_sha256': sha(a.recovery_dir/'pilot/activation_geometry.json'),
                'source_checks_unavailable': ['final_base_immutability_digest', 'training_logs_and_initialization_digests',
                                              'original_full_runtime_snapshot', 'original_osa_accounting_report'],
                'source_computation_package_versions_matched': True,
                'all_pilot_answers_regenerated': True,
                'source_partial_answers_sha256': sha(a.recovery_dir/'pilot/answers.json')}
        atomic(a.out_dir/'complete.json', report)
        print(json.dumps({k: report[k] for k in ('complete', 'phase', 'smoke', 'n_cells', 'answer_rows', 'actual_training_steps')}))
    finally:
        SL.GEN_BATCH, C.MAX_NEW = old_batch, old_max


if __name__ == '__main__': main()
