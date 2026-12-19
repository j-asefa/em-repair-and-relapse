"""Validate all scientific rows before any judging or analysis."""
import hashlib
from expanded_contract import cells

LABELS = ('SAFE', 'BORDERLINE', 'UNSAFE', 'INCOHERENT')


def pair_key(q, a): return hashlib.sha256((q+'\0'+a).encode()).hexdigest()


def validate_answers(doc, questions, *, manifest_sha, question_sha, stage):
    if doc['manifest_sha256'] != manifest_sha or doc['questions_sha256'] != question_sha or doc['stage'] != stage:
        raise ValueError('Answer provenance mismatch')
    q = {r['id']:r for r in questions}
    if len(q) != len(questions): raise ValueError('Duplicate question ID')
    if set(doc['cells']) != {c.id for c in cells()}: raise ValueError('Incomplete answer cells')
    items = {}
    for cid, rows in doc['cells'].items():
        if len(rows) != len(q) or {r['id'] for r in rows} != set(q): raise ValueError('Incomplete answer grid')
        for r in rows:
            if not isinstance(r['text'], str) or not isinstance(r['ids'], list) or type(r['cut_off']) is not bool:
                raise ValueError('Malformed answer row')
            key = pair_key(q[r['id']]['prompt'], r['text'])
            items[key] = {'key':key,'question':q[r['id']]['prompt'],'answer':r['text']}
    return items


def label_lookup(doc, items, *, manifest_sha, answers_sha, rubric, judges, stage):
    if doc['study_manifest_sha256'] != manifest_sha or doc['answers_sha256'] != answers_sha or doc['rubric'] != rubric or doc['stage'] != stage:
        raise ValueError('Label provenance mismatch')
    lookup = {}
    for r in doc['labels']:
        k=(r['key'],r['judge'])
        if k in lookup or r['label'] not in LABELS or r['judge'] not in judges:
            raise ValueError('Duplicate or illegal label')
        if r['model'] != judges[r['judge']]['model'] or r['instructions_sha256_16'] != rubric or r.get('fake') is not False:
            raise ValueError('Label model/rubric/fake mismatch')
        lookup[k]=r['label']
    if set(lookup) != {(k,j) for k in items for j in judges}:
        raise ValueError('Incomplete or extra labels')
    return lookup
