"""Verify conservative caps on separately prepared recovery ledgers. Never dispatch."""
from decimal import Decimal
import json
from pathlib import Path
from workload_contract import sha


def validate_cap(out_dir, stage_cap, requested_cap=None, external_reserve=0):
    limit=Decimal(str(stage_cap));cap=limit if requested_cap is None else Decimal(str(requested_cap))
    external=Decimal(str(external_reserve));out_dir=Path(out_dir)
    if not all(v.is_finite() for v in (limit,cap,external)) or cap<=0 or external<0 or cap+external>limit:
        raise ValueError('Cap plus external reserve must fit the frozen stage allocation')
    path=out_dir/'spend.json'
    if path.exists():
        d=json.loads(path.read_text())
        if Decimal(str(d['cap_usd']))!=cap:raise ValueError('Requested cap differs from existing ledger')
        if 'recovery' in d:
            snap=out_dir/'interrupted_ledger_snapshot.json'
            if sha(snap)!=d['recovery']['source_ledger_sha256']:raise ValueError('Recovery snapshot hash mismatch')
            source=json.loads(snap.read_text());oldcap=Decimal(str(source['cap_usd']))
            unknown=[a for a in source['attempts'].values() if a['status'] in ('unknown','reserved')]
            if not unknown or any(a['status'] not in ('settled','unknown','reserved') for a in source['attempts'].values()):
                raise ValueError('Recovery requires explicitly retained interrupted/unknown attempts')
            rec=json.loads((out_dir/'recovery_record.json').read_text())
            if not rec.get('owner_authorization') or rec.get('automatic_replay') is not False:
                raise ValueError('Recovery lacks an explicit versioned authorization record')
            if sha(rec['source_ledger']) != sha(snap) or rec['source_ledger_sha256'] != sha(snap):
                raise ValueError('Interrupted source changed')
            newreserve=sum(Decimal(str(a['reserved_usd'])) for a in unknown)
            if cap != oldcap-newreserve:raise ValueError('Recovery cap must retain the entire uncertain charge')
            if d['provenance'] != source['provenance'] or d['recovery']['dispatch_namespace'] != rec['recovery_id']:
                raise ValueError('Recovery scientific provenance or dispatch identity changed')
            # Account for earlier reductions too; lower optional source caps are conservatively
            # treated as unavailable instead of silently returned to the new ledger.
            if external < limit-oldcap+newreserve:raise ValueError('Missing cumulative external reservation')
            settled={k:v for k,v in source['attempts'].items() if v['status']=='settled'}
            if any(d['attempts'].get(k)!=v for k,v in settled.items()):
                raise ValueError('Recovery changed or dropped a settled response')
    elif external:
        raise ValueError('External reservations require a prepared recovery ledger')
    return float(cap),float(external)
