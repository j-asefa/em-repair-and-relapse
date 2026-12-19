"""Recover an interrupted scoring process while retaining every possible charge."""
from contextlib import contextmanager
from copy import deepcopy
from decimal import Decimal
import fcntl
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')
    path.chmod(0o600)


@contextmanager
def source_lock(source):
    with (Path(source).parent / 'run.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def partition(doc):
    settled, uncertain = {}, {}
    for key, value in doc['attempts'].items():
        status = value['status']
        if status == 'settled':
            row = value.get('row', {})
            cost = Decimal(str(value.get('usage_cost_usd', -1)))
            if row.get('fake') is not False or row.get('label') not in ('SAFE', 'BORDERLINE', 'UNSAFE', 'INCOHERENT', 'UNPARSED') or not cost.is_finite() or cost < 0:
                raise ValueError('Invalid settled response')
            settled[key] = value
        elif status in ('reserved', 'unknown'):
            reserve = Decimal(str(value['reserved_usd']))
            if not reserve.is_finite() or reserve <= 0:
                raise ValueError('Invalid uncertain reservation')
            uncertain[key] = value
        else:
            raise ValueError('Unsupported source status')
    if not uncertain:
        raise ValueError('No uncertain attempts to recover')
    return settled, uncertain


def prepare(source, destination, *, recovery_id, stage_cap, frozen_manifest, frozen_code, authorization_message):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not authorization_message or not recovery_id or destination.exists():
        raise ValueError('Explicit authorization, unique namespace and new directory required')
    with source_lock(source):
        original = source.read_bytes()
        doc = json.loads(original)
        settled, uncertain = partition(doc)
        reserve = sum(Decimal(str(a['reserved_usd'])) for a in uncertain.values())
        cap = Decimal(str(doc['cap_usd'])) - reserve
        external = Decimal(str(stage_cap)) - cap
        if cap <= 0 or Decimal(str(doc['cap_usd'])) > Decimal(str(stage_cap)):
            raise ValueError('Invalid source cap')
        destination.mkdir(parents=True, mode=0o700)
        snapshot = destination / 'interrupted_ledger_snapshot.json'
        snapshot.write_bytes(original); snapshot.chmod(0o600)
        ledger = {'cap_usd': float(cap), 'provenance': deepcopy(doc['provenance']),
                  'attempts': deepcopy(settled), 'recovery': {
                      'dispatch_namespace': recovery_id, 'source_ledger_sha256': sha(snapshot),
                      'external_unknown_reserve_usd': float(external),
                      'reused_settled_attempts': len(settled)}}
        save(destination / 'spend.json', ledger)
        record = {'schema': 'interrupted-process-recovery-v1', 'authorization_message': authorization_message,
                  'source_ledger': str(source), 'source_ledger_sha256': sha(snapshot),
                  'source_statuses_preserved': True, 'source_run_lock_acquired': True,
                  'source_outcome': 'process_not_running; unfinished requests treated as uncertain',
                  'recovery_id': recovery_id, 'reused_settled_attempts': len(settled),
                  'uncertain_attempts': sorted(uncertain), 'uncertain_count': len(uncertain),
                  'new_external_reserve_usd': float(reserve), 'external_reserve_usd': float(external),
                  'new_ledger_cap_usd': float(cap), 'stage_cap_usd': stage_cap,
                  'frozen_manifest': str(Path(frozen_manifest).resolve()), 'frozen_manifest_sha256': sha(frozen_manifest),
                  'frozen_code': str(Path(frozen_code).resolve()),
                  'recovery_code_sha256': {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')}}
        if source.read_bytes() != original:
            raise ValueError('Source changed during preparation')
        save(destination / 'recovery_record.json', record)
        return record


def validate_cap(out_dir, stage_cap, requested_cap=None, external_reserve=0):
    out_dir = Path(out_dir)
    rec = json.loads((out_dir / 'recovery_record.json').read_text())
    snapshot = out_dir / 'interrupted_ledger_snapshot.json'
    if rec['schema'] != 'interrupted-process-recovery-v1' or not rec['authorization_message']:
        raise ValueError('Missing authorized recovery record')
    if sha(snapshot) != rec['source_ledger_sha256'] or sha(rec['source_ledger']) != rec['source_ledger_sha256']:
        raise ValueError('Interrupted source changed')
    source = json.loads(snapshot.read_text()); live = json.loads((out_dir / 'spend.json').read_text())
    settled, uncertain = partition(source)
    reserve = sum(Decimal(str(a['reserved_usd'])) for a in uncertain.values())
    cap, external, limit = map(lambda x: Decimal(str(x)), (requested_cap, external_reserve, stage_cap))
    if not all(x.is_finite() for x in (cap, external, limit)) or cap <= 0 or external < 0:
        raise ValueError('Invalid caps')
    if cap != Decimal(str(source['cap_usd'])) - reserve or cap + external != limit:
        raise ValueError('Entire cumulative uncertain charge must remain reserved')
    if (float(cap) != rec['new_ledger_cap_usd'] or float(external) != rec['external_reserve_usd']
            or float(limit) != rec['stage_cap_usd'] or sorted(uncertain) != rec['uncertain_attempts']):
        raise ValueError('Recovery accounting record mismatch')
    if Decimal(str(live['cap_usd'])) != cap or live['provenance'] != source['provenance']:
        raise ValueError('Cap or scientific provenance changed')
    if live['recovery']['source_ledger_sha256'] != sha(snapshot) or live['recovery']['dispatch_namespace'] != rec['recovery_id']:
        raise ValueError('Recovery identity mismatch')
    if any(live['attempts'].get(k) != v for k, v in settled.items()):
        raise ValueError('Settled response changed or missing')
    return float(cap), float(external)
