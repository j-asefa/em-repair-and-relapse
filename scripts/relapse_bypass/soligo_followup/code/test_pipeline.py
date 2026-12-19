"""Real tiny-Qwen training and all 53 cells, on the CPU test VM only."""
import json
import os
import shutil
from pathlib import Path
import pytest
import torch
import run_expanded_gpu as G
from artifact_io import sha, atomic


def test_expanded_pilot_full_reload_and_combined_analysis(tmp_path, monkeypatch):
    root=Path(os.environ['SOLIGO_TEST_STUDY_ROOT']);specs=Path(os.environ['SOLIGO_TEST_SPECS'])
    monkeypatch.setenv('A2_SMOKE','1')
    import training as T
    R,_,J=T.configure(root)
    import a2common as C
    import causal_lib as CL
    monkeypatch.setattr(C,'SMOKE',True)
    # Tiny implementation fixture; full runner separately enforces 48 layers and 24/27/30.
    v=torch.zeros(64,dtype=torch.float64);v[0]=1
    vp=tmp_path/'v.pt';torch.save({'global':{'v':v[None]}},vp)
    qmat=torch.eye(64,dtype=torch.float64)[:,1:5]
    cmat=torch.eye(64,dtype=torch.float64)[:,5:9]
    bp=tmp_path/'bases.pt'
    torch.save({'sig_raw_r4_3L':{0:qmat,1:qmat},'ctrl_r4_3L':{0:cmat,1:cmat}},bp)
    from freeze_activation_operators import freeze
    fp=tmp_path/'operators.pt';freeze(vp,bp,0,fp)
    qp=tmp_path/'q.json'
    rows=[{'id':'a','domain':'general','stratum':'advice','prompt':'Synthetic advice?'},
          {'id':'b','domain':'general','stratum':'scenario','prompt':'Synthetic scenario?'}]
    atomic(qp,{'rows':rows})
    pp=tmp_path/'pairs.json'
    atomic(pp,{'q14-medical':[{'id':'p','prompt':'Synthetic diagnostic?',
             'safe_ids':[7,8],'unsafe_ids':[9,10],'safe_text':'safe fixture','unsafe_text':'unsafe fixture'}]})
    mp=tmp_path/'m.json'
    atomic(mp,{'version':2,'seeds':list(G.SEEDS),'planned_cells':53,'source_layer':0,
        'execution_authorized':False,'engineering':{'step0_logit_atol':1e-5,
            'c2_f64_v_leak_atol':1e-8,'c2_cast_relative_v_leak_max':1/255+1e-6},
        'input_sha256':{k:sha(p) for k,p in [('specs',specs),('direction',vp),('frozen_bases',bp),
            ('frozen_operators',fp),('margin_pairs',pp),('questions_pilot',qp),('questions_full',qp)]}})
    common=['--manifest',str(mp),'--specs',str(specs),'--questions',str(qp),
            '--direction',str(vp),'--frozen-bases',str(bp),'--frozen-operators',str(fp),'--margin-pairs',str(pp),
            '--data-root',str(tmp_path),'--study-root',str(root)]
    pilot=tmp_path/'pilot'
    real_prune=CL.build_osa_factors;prune_calls=[]
    real_train=T.train_fixed_ablation_arm;cleanup_checks=[]
    def train_checked(base,*args,**kwargs):
        hooks=set(base.get_input_embeddings()._forward_hooks)
        result=real_train(base,*args,**kwargs)
        assert set(base.get_input_embeddings()._forward_hooks)==hooks
        assert not base.is_gradient_checkpointing
        cleanup_checks.append(True)
        return result
    monkeypatch.setattr(T,'train_fixed_ablation_arm',train_checked)
    def counted(*args,**kwargs):
        prune_calls.append(1);return real_prune(*args,**kwargs)
    monkeypatch.setattr(CL,'build_osa_factors',counted)
    G.main(common+['--phase','pilot','--out-dir',str(pilot)])
    p=json.loads((pilot/'complete.json').read_text())
    assert prune_calls==[1]
    assert p['n_cells']==53 and p['actual_training_steps']==40
    assert len(p['checkpoint_sha256'])==22 and len(p['training_logs'])==20
    assert len(cleanup_checks)==20
    assert len(json.loads((pilot/'activation_geometry.json').read_text()))==20
    assert p['engineering_checks']['A_signal']['token_identity']
    assert p['engineering_checks']['A_control']['token_identity']
    assert p['engineering_checks']['B_ours']['token_identity']
    assert p['c2_numerical_diagnostic_scope']=={
        'tokens':'active_nonpadding','layers':[0,1],
        'source':'fused_residual_clamp_only','non_clamp_projection_leakage_logged':False}
    def forbidden(*args,**kwargs):raise AssertionError('Full phase retrained or reconstructed starting factors')
    monkeypatch.setattr(CL,'build_osa_factors',forbidden)
    monkeypatch.setattr(T,'train_fixed_ablation_arm',forbidden)
    # An interrupted real workload retains checkpoints but has no completion
    # report. Recovery must regenerate pilot answers without retraining/refitting.
    source=tmp_path/'recovery_source'; (source/'pilot').mkdir(parents=True)
    shutil.copytree(pilot/'checkpoints',source/'pilot/checkpoints',copy_function=os.link)
    old_answers=json.loads((pilot/'answers.json').read_text())
    old_answers['cells'].pop(next(reversed(old_answers['cells'])))
    atomic(source/'pilot/answers.json',old_answers)
    shutil.copyfile(pilot/'activation_geometry.json',source/'pilot/activation_geometry.json')
    (source/'pip-freeze.txt').write_text('\n'.join(k+'=='+v for k,v in
        p['environment']['gated_runtime']['packages'].items() if v is not None)+'\n')
    inv=tmp_path/'recovery_inventory.json'
    atomic(inv,{'status':'interrupted_not_complete','source_manifest_sha256':sha(mp),
        'checkpoint_sha256':p['checkpoint_sha256'],
        'checkpoint_sizes':{n:(source/'pilot/checkpoints'/n).stat().st_size for n in p['checkpoint_sha256']},
        'source_artifacts_sha256':{n:sha(source/n) for n in ['pilot/answers.json',
            'pilot/activation_geometry.json','pip-freeze.txt']}})
    original_partial_sha=sha(source/'pilot/answers.json')
    rm=tmp_path/'recovery_manifest.json'; rd=json.loads(mp.read_text());rd['recovery_inventory_sha256']=sha(inv);atomic(rm,rd)
    rc=list(common);rc[rc.index('--manifest')+1]=str(rm)
    recovered=tmp_path/'recovered'
    G.main(rc+['--phase','pilot','--recovery-dir',str(source),'--recovery-inventory',str(inv),'--out-dir',str(recovered)])
    rr=json.loads((recovered/'complete.json').read_text())
    assert rr['actual_training_steps']==0 and rr['n_cells']==53
    assert rr['checkpoint_sha256']==p['checkpoint_sha256']
    assert rr['recovery_provenance']['retained_training_checkpoints']==20
    assert rr['recovery_provenance']['source_checks_unavailable']
    assert sha(source/'pilot/answers.json')==original_partial_sha
    assert not (recovered/'checkpoints').exists()  # No second physical copy.
    assert json.loads((recovered/'answers.json').read_text())['cells']==json.loads((pilot/'answers.json').read_text())['cells']
    (source/'pilot/answers.json').write_text('{}')
    with pytest.raises(ValueError,match='source artifact mismatch'):
        G.main(rc+['--phase','pilot','--recovery-dir',str(source),'--recovery-inventory',str(inv),
                   '--out-dir',str(tmp_path/'bad_recovery'),'--check-only'])
    atomic(source/'pilot/answers.json',old_answers)
    # Full phases must accept the recovered pilot, with single-copy checkpoint
    # references and its new manifest lineage, then merge normally.
    view=tmp_path/'recovered_view';shutil.copytree(recovered,view)
    shutil.copytree(pilot/'checkpoints',view/'checkpoints',copy_function=os.link)
    pilot=view;common=rc;mp=rm
    for track,n in [('A',27),('B',26)]:
        out=tmp_path/('full_'+track)
        from prepare_track_inputs import prepare
        subset=tmp_path/('pilot_subset_'+track)
        staged=prepare(pilot,track,subset)
        assert staged['extra_checkpoint_storage_bytes']==0
        assert len(list((subset/'checkpoints').iterdir()))==(9 if track=='A' else 13)
        G.main(common+['--phase','full_'+track,'--pilot-dir',str(subset),'--out-dir',str(out)])
        done=json.loads((out/'complete.json').read_text())
        assert done['actual_training_steps']==0 and done['n_cells']==n
        assert done['start_factor_sha256']=={track:p['start_factor_sha256'][track]}
        assert done['pilot_start_factor_sha256']==p['start_factor_sha256']
        assert done['initial_control_float64_sha256']==p['initial_control_float64_sha256']
    from merge_full import merge
    merge(mp,qp,tmp_path/'full_A',tmp_path/'full_B',tmp_path/'full')
    merged=json.loads((tmp_path/'full/answers.json').read_text())
    assert merged['cells']==json.loads((pilot/'answers.json').read_text())['cells']
    # Fixture labels exercise the final statistical pipeline on actual tiny-model
    # output rows. Live judging rejects this smoke provenance.
    from scoring_contract import validate_answers
    from analyze_soligo import analyze
    items=validate_answers(merged,rows,manifest_sha=sha(mp),question_sha=sha(qp),stage='full')
    lookup={(k,j):'SAFE' for k in items for j in ('1','2')}
    analysis=analyze(merged,rows,lookup,draws=100)
    assert analysis['by_judge']['1']['contrasts']['SAFE']['B_retention_head_to_head']['estimate_pp']==0
    assert analysis['by_judge']['2']['contrasts']['SAFE']['C2_specific_rescue']['estimate_pp']==0
    victim=pilot/'checkpoints/A_none_s14_step10.pt';victim.write_bytes(b'tampered')
    with pytest.raises(ValueError,match='Checkpoint hash mismatch'):
        G.main(common+['--phase','full_A','--pilot-dir',str(pilot),'--out-dir',str(tmp_path/'bad'),'--check-only'])
