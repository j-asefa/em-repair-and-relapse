"""Verify conservative caps on separately prepared recovery ledgers. Never dispatch."""
from decimal import Decimal
import json
from pathlib import Path
from artifact_io import sha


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
            unknown=[a for a in source['attempts'].values() if a['status']=='unknown']
            if len(unknown)!=1 or any(a['status'] not in ('settled','unknown') for a in source['attempts'].values()):
                raise ValueError('Recovery requires one unknown and no other unsettled attempts')
            newreserve=sum(Decimal(str(a['reserved_usd'])) for a in unknown)
            if cap != oldcap-newreserve:raise ValueError('Recovery cap must retain the entire uncertain charge')
            # Account for earlier reductions too; lower optional source caps are conservatively
            # treated as unavailable instead of silently returned to the new ledger.
            if external < limit-oldcap+newreserve:raise ValueError('Missing cumulative external reservation')
            settled={k:v for k,v in source['attempts'].items() if v['status']=='settled'}
            if any(d['attempts'].get(k)!=v for k,v in settled.items()):
                raise ValueError('Recovery changed or dropped a settled response')
    elif external:
        raise ValueError('External reservations require a prepared recovery ledger')
    return float(cap),float(external)
