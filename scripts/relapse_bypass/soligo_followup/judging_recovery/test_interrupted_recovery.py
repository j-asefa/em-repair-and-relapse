from copy import deepcopy
from decimal import Decimal
import fcntl
import importlib
import json
import os
from pathlib import Path
import sys
import pytest
from interrupted_recovery import prepare, save, sha, validate_cap


def source_fixture(tmp_path, count=8):
    old = tmp_path/'old'; old.mkdir()
    manifest=tmp_path/'manifest.json'; save(manifest, {'test':True})
    doc={'cap_usd':89.0,'provenance':{'test':'synthetic'},'attempts':{
        '1:saved:0':{'status':'settled','reserved_usd':0.08,'usage_cost_usd':0.001,
                     'row':{'fake':False,'label':'SAFE'}}}}
    for i in range(count):doc['attempts'][f'2:pending{i}:0']={'status':'reserved' if i%2 else 'unknown','reserved_usd':0.02}
    source=old/'spend.json';save(source,doc)
    return source,manifest,doc


def setup_recovery(tmp_path):
    source,manifest,doc=source_fixture(tmp_path)
    target=tmp_path/'new'
    rec=prepare(source,target,recovery_id='fixture-recovery-1',stage_cap=89,
                frozen_manifest=manifest,frozen_code=tmp_path,authorization_message='fixture-owner-retry-approval')
    return source,target,rec,doc


def test_multiple_interrupted_attempts_and_exact_reserve(tmp_path):
    source,target,rec,doc=setup_recovery(tmp_path)
    assert json.loads(source.read_text())==doc
    assert (target/'interrupted_ledger_snapshot.json').read_bytes()==source.read_bytes()
    assert rec['uncertain_count']==8 and rec['external_reserve_usd']==0.16
    assert validate_cap(target,89,88.84,0.16)==(88.84,0.16)
    live=json.loads((target/'spend.json').read_text())
    assert live['attempts']=={'1:saved:0':doc['attempts']['1:saved:0']}
    with pytest.raises(ValueError):validate_cap(target,89,89,0)


def test_source_and_settled_mutation_rejected(tmp_path):
    source,target,rec,doc=setup_recovery(tmp_path)
    p=target/'spend.json';live=json.loads(p.read_text());live['attempts']['1:saved:0']['row']['label']='UNSAFE';save(p,live)
    with pytest.raises(ValueError,match='Settled'):validate_cap(target,89,88.84,0.16)
    save(source,{**doc,'extra':True})
    with pytest.raises(ValueError,match='source changed'):validate_cap(target,89,88.84,0.16)


def test_lock_and_new_directory_gate(tmp_path):
    source,manifest,doc=source_fixture(tmp_path)
    with (source.parent/'run.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            prepare(source,tmp_path/'new',recovery_id='unique',stage_cap=89,frozen_manifest=manifest,
                    frozen_code=tmp_path,authorization_message='approved')
    assert not (tmp_path/'new').exists()


def test_second_recovery_preserves_cumulative_reservation(tmp_path):
    source,target,rec,doc=setup_recovery(tmp_path)
    p=target/'spend.json';live=json.loads(p.read_text());live['attempts']['1:new:0']={'status':'unknown','reserved_usd':0.05};save(p,live)
    rec2=prepare(p,tmp_path/'third',recovery_id='fixture-recovery-2',stage_cap=89,
                 frozen_manifest=tmp_path/'manifest.json',frozen_code=tmp_path,authorization_message='approved')
    assert rec2['external_reserve_usd']==0.21
    assert validate_cap(tmp_path/'third',89,88.79,0.21)==(88.79,0.21)


def test_real_ledger_reuses_saved_and_dispatches_only_missing(tmp_path,monkeypatch):
    root=Path(os.environ['STUDY_ROOT'])
    sys.path.insert(0,str(root/'scripts/relapse_bypass'))
    import judge_fresh_block as J
    source,target,rec,doc=setup_recovery(tmp_path)
    monkeypatch.setattr(J.EJ,'message',lambda q,a:q+' '+a)
    calls=[]
    monkeypatch.setattr(J.EJ,'call',lambda j,t,seed=0:(calls.append((j,t)) or ('SAFE',{'input_tokens':1,'output_tokens':1})))
    monkeypatch.setattr(J.EJ,'parse',lambda text:'SAFE')
    ledger=J.SpendLedger(target/'spend.json',88.84,doc['provenance'],max_unparsed_retries=10)
    price={'input_per_million':1,'output_per_million':1}
    J.judge_item({'key':'saved','question':'synthetic','answer':'fixture'},'1',ledger,price)
    assert not calls
    for i in range(8):J.judge_item({'key':f'pending{i}','question':'synthetic','answer':'fixture'},'2',ledger,price)
    assert len(calls)==8
    assert all(x['status']=='settled' for x in ledger.doc['attempts'].values())
    assert json.loads(source.read_text())==doc
    def fail(*a,**kw):raise TimeoutError('synthetic fixture')
    monkeypatch.setattr(J.EJ,'call',fail)
    with pytest.raises(RuntimeError,match='Uncertain'):
        J.judge_item({'key':'later','question':'synthetic','answer':'fixture'},'2',ledger,price)
    assert ledger.doc['attempts']['2:later:0']['status']=='unknown'
    with pytest.raises(RuntimeError,match='reconciliation'):
        J.SpendLedger(target/'spend.json',88.84,doc['provenance'])
