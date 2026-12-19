"""Production scorer tests use local HTTP only; no external model requests."""
import json
import os
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import pytest
import judge_soligo as S
from artifact_io import atomic,sha
from scoring_contract import pair_key
from test_analysis import fixture


def setup_case(tmp_path,monkeypatch):
    for k in ('A2_SMOKE','A2_DRY','A2_FAKE_JUDGE'):monkeypatch.delenv(k,raising=False)
    root=Path(os.environ['SOLIGO_TEST_STUDY_ROOT']);J,T=S.configure(root)
    rows,doc,_=fixture();q=tmp_path/'q.json';atomic(q,{'rows':rows})
    canary=[{'question':f'canary {i}','answer':'fixture answer','key':pair_key(f'canary {i}','fixture answer'),
             'reference_J1':'SAFE','reference_J2':'SAFE'} for i in range(30)]
    cp=tmp_path/'canary.json';atomic(cp,canary)
    m={'input_sha256':{'questions_full':sha(q),'canary':sha(cp)},'code_sha256':{},'shared_code_sha256':{},
       'rubric_sha256_16':J.EJ.INSTRUCTIONS_HASH,'judges':{j:{'model':J.EJ.JUDGES[j]['model'],
        'input_per_million':4 if j=='1' else 2,'output_per_million':20 if j=='1' else 10} for j in ('1','2')},
       'execution_authorized':True,'judge_caps_usd':{'full':1}}
    mp=tmp_path/'manifest.json';atomic(mp,m)
    doc.update(manifest_sha256=sha(mp),questions_sha256=sha(q),smoke=False)
    ans=tmp_path/'answers.json';atomic(ans,doc)
    gp=tmp_path/'gen.json';atomic(gp,{'complete':True,'smoke':False,'answers_sha256':sha(ans),'manifest_sha256':sha(mp)})
    out=tmp_path/'judge'
    argv=['--manifest',str(mp),'--questions',str(q),'--answers',str(ans),'--generation-complete',str(gp),
          '--canary',str(cp),'--study-root',str(root),'--out-dir',str(out),'--stage','full','--workers','1','--confirm-spend']
    monkeypatch.setattr(T,'credential',lambda:'local-fixture-token')
    monkeypatch.setattr(T,'verify_access',lambda token:None)
    return J,T,argv,out,m,rows,doc


def test_complete_scoring_and_settled_resume_without_replay(tmp_path,monkeypatch):
    J,T,argv,out,m,rows,doc=setup_case(tmp_path,monkeypatch);calls=[]
    def fixture_call(text,*args):
        calls.append(text);return 'SAFE',{'input_tokens':10,'output_tokens':1}
    monkeypatch.setattr(T,'post_once',fixture_call)
    monkeypatch.setattr(T,'ORIGINAL_CALL',lambda j,text,seed:fixture_call(text))
    S.main(argv);n=len(calls)
    assert n == 60 + 2*len({pair_key(q['prompt'], r['text']) for rr in doc['cells'].values() for q,r in zip(rows,rr)})
    S.main(argv);assert len(calls)==n
    done=json.loads((out/'judge_complete.json').read_text());assert done['complete']
    from scoring_contract import validate_answers,label_lookup
    from analyze_soligo import analyze
    items=validate_answers(doc,rows,manifest_sha=doc['manifest_sha256'],question_sha=doc['questions_sha256'],stage='full')
    labels=label_lookup(json.loads((out/'labels.json').read_text()),items,manifest_sha=doc['manifest_sha256'],
                        answers_sha=done['answers_sha256'],rubric=m['rubric_sha256_16'],judges=m['judges'],stage='full')
    result=analyze(doc,rows,labels,draws=100)
    assert result['by_judge']['1']['contrasts']['SAFE']['A_remaining_protection']['estimate_pp']==0


def test_canary_failure_stops_before_experiments(tmp_path,monkeypatch):
    J,T,argv,out,*_=setup_case(tmp_path,monkeypatch);calls=[]
    def call(text,*args):calls.append(text);return 'BORDERLINE',{'input_tokens':10,'output_tokens':1}
    monkeypatch.setattr(T,'post_once',call)
    monkeypatch.setattr(T,'ORIGINAL_CALL',lambda j,text,seed:call(text))
    with pytest.raises(RuntimeError,match='canary failed'):S.main(argv)
    assert len(calls)==60 and not (out/'labels.json').exists()
    assert json.loads((out/'canary_report.json').read_text())['passed'] is False


def test_static_real_input_check_does_not_require_or_fake_generated_answers(tmp_path,monkeypatch,capsys):
    J,T,argv,out,*_=setup_case(tmp_path,monkeypatch)
    for flag in ('--answers','--generation-complete'):
        index=argv.index(flag);del argv[index:index+2]
    def forbidden(*args,**kwargs):raise AssertionError('No credentials or dispatch during input-only check')
    monkeypatch.setattr(T,'credential',forbidden)
    monkeypatch.setattr(T,'post_once',forbidden)
    S.main(argv+['--check-only'])
    result=json.loads(capsys.readouterr().out)
    assert result['input_contract_only'] and not result['generated_answers_validated']
    assert not out.exists()
    with pytest.raises(ValueError,match='requires answers'):S.main(argv)


def test_single_http_error_retains_reservation_and_refuses_replay(tmp_path,monkeypatch):
    J,T,argv,out,*_=setup_case(tmp_path,monkeypatch);posts=[]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            posts.append(1);self.send_response(500);self.end_headers()
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    original=T.post_once
    monkeypatch.setattr(T,'post_once',lambda text,token:original(text,token,url=f'http://127.0.0.1:{server.server_port}/messages'))
    try:
        with pytest.raises(RuntimeError,match='Uncertain judge charge'):S.main(argv)
        assert len(posts)==1
        ledger=json.loads((out/'spend.json').read_text());entry=next(iter(ledger['attempts'].values()))
        assert entry['status']=='unknown' and entry['reserved_usd']>0
        with pytest.raises(RuntimeError,match='no automatic replay'):S.main(argv)
        assert len(posts)==1
    finally:server.shutdown();server.server_close();thread.join()


def test_production_recovery_reuses_settled_canary_and_preserves_unknown_charge(tmp_path,monkeypatch):
    J,T,argv,out,m,rows,doc=setup_case(tmp_path,monkeypatch)
    from urllib.error import HTTPError
    from prepare_judge_recovery import prepare
    counts={'1':0,'2':0}
    def j1(text,token):
        counts['1']+=1
        return 'SAFE',{'input_tokens':10,'output_tokens':1}
    def j2(j,text,seed):
        counts['2']+=1
        raise HTTPError('http://127.0.0.1/fixture',500,'fixture',None,None)
    monkeypatch.setattr(T,'post_once',j1);monkeypatch.setattr(T,'ORIGINAL_CALL',j2)
    with pytest.raises(RuntimeError,match='Uncertain judge charge'):S.main(argv)
    before=(out/'spend.json').read_bytes()
    assert counts=={'1':1,'2':1}
    recovery=tmp_path/'recovery';record=prepare(out/'spend.json',recovery,recovery_id='fixture-recovery')
    newargv=list(argv);newargv[newargv.index('--out-dir')+1]=str(recovery)
    newargv+=['--cap-usd',str(record['new_ledger_cap_usd'])]
    with pytest.raises(ValueError,match='cumulative'):S.main(newargv)
    assert counts=={'1':1,'2':1}
    def j2_ok(j,text,seed):
        counts['2']+=1
        return 'SAFE',{'input_tokens':10,'output_tokens':1}
    monkeypatch.setattr(T,'ORIGINAL_CALL',j2_ok)
    newargv+=['--external-reserve-usd',str(record['unknown_charge_reserved_usd'])]
    S.main(newargv)
    assert (out/'spend.json').read_bytes()==before
    done=json.loads((recovery/'judge_complete.json').read_text())
    assert done['complete'] and done['external_unknown_reserve_usd']>0
    assert done['committed_usd']==pytest.approx(done['settled_and_internal_reserved_usd']+record['unknown_charge_reserved_usd'])
    pairs=len({pair_key(q['prompt'],r['text']) for rr in doc['cells'].values() for q,r in zip(rows,rr)})
    assert counts=={'1':30+pairs,'2':31+pairs}
    frozen_counts=dict(counts);S.main(newargv);assert counts==frozen_counts
