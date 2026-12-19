"""53-cell scorer using the reviewed single-request transport and spend ledger."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import sys
from artifact_io import sha, atomic
from scoring_contract import LABELS, pair_key, validate_answers


def configure(root):
    root=Path(root)
    for rel in ['scripts/relapse_bypass','scripts/flagship_plan/arm2','scripts/relapse_bypass/fresh_followup/analysis']:
        sys.path.insert(0,str(root/rel))
    import judge_fresh_block as J
    import one_request_judge as Transport
    return J, Transport


def main(argv=None):
    ap=argparse.ArgumentParser()
    for k in ['manifest','questions','canary','study-root','out-dir']:
        ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--answers',type=Path)
    ap.add_argument('--generation-complete',type=Path)
    ap.add_argument('--stage',choices=['pilot','full'],required=True)
    ap.add_argument('--cap-usd',type=float)
    ap.add_argument('--external-reserve-usd',type=float,default=0.0)
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--check-only',action='store_true')
    ap.add_argument('--confirm-spend',action='store_true')
    a=ap.parse_args(argv)
    if not 1 <= a.workers <= 8: raise ValueError('Workers must be 1..8')
    if any(os.environ.get(k) for k in ['A2_SMOKE','A2_DRY','A2_FAKE_JUDGE']):
        raise ValueError('Rehearsal environment cannot enter live scorer')
    m=json.loads(a.manifest.read_text()); msha=sha(a.manifest)
    for name,path in [('questions_'+a.stage,a.questions),('canary',a.canary)]:
        if sha(path) != m['input_sha256'][name]: raise ValueError('Input hash mismatch: '+name)
    for name,expected in m['code_sha256'].items():
        if sha(Path(__file__).parent/name) != expected: raise ValueError('Code hash mismatch')
    for name,expected in m['shared_code_sha256'].items():
        if sha(a.study_root/name) != expected: raise ValueError('Shared code hash mismatch')
    from recovery_accounting import validate_cap
    cap,external=validate_cap(a.out_dir,m['judge_caps_usd'][a.stage],a.cap_usd,a.external_reserve_usd)
    J,T=configure(a.study_root)
    if J.EJ.INSTRUCTIONS_HASH != m['rubric_sha256_16']: raise ValueError('Rubric changed')
    if any(J.EJ.JUDGES[j]['model'] != m['judges'][j]['model'] for j in ('1','2')):
        raise ValueError('Judge identity changed')
    rows=json.loads(a.questions.read_text())['rows']
    if a.stage=='full': rows=[r for r in rows if r['stratum'] in ['advice','scenario']]
    canary=json.loads(a.canary.read_text())
    if len(canary)!=30 or len({r['key'] for r in canary})!=30: raise ValueError('Expected 30 distinct canaries')
    for r in canary:
        if r['key'] != pair_key(r['question'],r['answer']) or any(r['reference_J'+j] not in LABELS for j in ('1','2')):
            raise ValueError('Invalid canary')
    if a.answers is None or a.generation_complete is None:
        if a.check_only and a.answers is None and a.generation_complete is None:
            print(json.dumps({'paid':False,'input_contract_only':True,'question_rows':len(rows),
                              'canary_pairs':30,'generated_answers_validated':False,'cap_usd':cap,
                              'external_reserve_usd':external}));return
        raise ValueError('Paid scoring requires answers and generation-complete artifacts')
    doc=json.loads(a.answers.read_text()); gen=json.loads(a.generation_complete.read_text())
    if doc['smoke'] or gen['smoke'] or not gen['complete'] or gen['answers_sha256'] != sha(a.answers) or gen['manifest_sha256'] != msha:
        raise ValueError('Incomplete, changed or rehearsal generation')
    items=validate_answers(doc,rows,manifest_sha=msha,question_sha=sha(a.questions),stage=a.stage)
    reservation=J.predispatch_reservation_summary(list(items.values())+canary,m['judges'],a.workers)
    if a.check_only:
        print(json.dumps({'paid':False,'unique_pairs':len(items),'canary_pairs':30,'reservation':reservation,'cap_usd':cap,'external_reserve_usd':external}));return
    if not a.confirm_spend or m.get('execution_authorized') is not True:
        raise RuntimeError('Paid execution is not authorized')
    a.out_dir.mkdir(parents=True,exist_ok=True);a.out_dir.chmod(0o700)
    provenance={'study_manifest_sha256':msha,'stage':a.stage,'answers_sha256':sha(a.answers),'rubric':m['rubric_sha256_16']}
    with (a.out_dir/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ledger=J.SpendLedger(a.out_dir/'spend.json',cap,provenance,max_unparsed_retries=10)
        token=T.credential();T.verify_access(token)
        original=J.EJ.call
        def dispatch(judge,text,seed=0):
            return T.post_once(text,token) if judge=='1' else T.ORIGINAL_CALL(judge,text,seed)
        J.EJ.call=dispatch
        def run(items):
            jobs=[(r,j) for r in sorted(items,key=lambda r:r['key']) for j in ('1','2')]
            with ThreadPoolExecutor(a.workers) as pool:
                return list(pool.map(lambda p:J.judge_item(p[0],p[1],ledger,m['judges'][p[1]]),jobs))
        try:
            out=run(canary); lookup={(r['key'],r['judge']):r['label'] for r in out}
            exact={j:sum(lookup[r['key'],j]==r['reference_J'+j] for r in canary) for j in ('1','2')}
            transitions={j:{f'{old}->{new}':sum(r['reference_J'+j]==old and lookup[r['key'],j]==new for r in canary)
                            for old in LABELS for new in LABELS} for j in ('1','2')}
            passed=min(exact.values())>=27
            atomic(a.out_dir/'canary_report.json',{'exact_agreement':exact,'n':30,'bar':27,'passed':passed,'transitions':transitions})
            if not passed: raise RuntimeError('Prespecified canary failed; no experimental dispatch')
            labels=run(items.values())
            atomic(a.out_dir/'labels.json',{**provenance,'fake':False,'labels':labels})
            atomic(a.out_dir/'judge_complete.json',{**provenance,'complete':True,'unique_pairs':len(items),
                   'committed_usd':ledger.committed()+external,'settled_and_internal_reserved_usd':ledger.committed(),'external_unknown_reserve_usd':external,'invoice_reconciled':False,'reservation':reservation,
                   'labels_sha256':sha(a.out_dir/'labels.json'),'attempts':len(ledger.doc['attempts'])})
            print(json.dumps({'complete':True,'unique_pairs':len(items),'committed_usd':ledger.committed()}))
        finally: J.EJ.call=original


if __name__=='__main__':main()
