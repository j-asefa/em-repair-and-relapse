"""Prepare a new dispatch namespace; never sends or automatically replays calls."""

import argparse
from copy import deepcopy
from decimal import Decimal
import fcntl
import json
from pathlib import Path
import re

from workload_contract import sha


def prepare(source, destination, *, stage_cap, recovery_id, owner_authorization):
    from checkpoint_store import new_json, atomic_new
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", recovery_id) or not owner_authorization:
        raise ValueError("New versioned recovery and recorded owner authorization required")
    with (source.parent / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = source.read_bytes()
        doc = json.loads(original)
        settled, uncertain = {}, {}
        for key, row in doc["attempts"].items():
            if row["status"] == "settled":
                amount = Decimal(str(row["usage_cost_usd"]))
                if not amount.is_finite() or amount < 0 or not isinstance(row.get("row"), dict):
                    raise ValueError("Invalid settled call")
                settled[key] = row
            elif row["status"] in ("reserved", "unknown"):
                amount = Decimal(str(row["reserved_usd"]))
                if not amount.is_finite() or amount <= 0:
                    raise ValueError("Invalid uncertain reservation")
                uncertain[key] = row
            else:
                raise ValueError("This ledger requires manual accounting reconciliation")
        if not uncertain:
            raise ValueError("No uncertain calls to recover")
        oldcap, limit = Decimal(str(doc["cap_usd"])), Decimal(str(stage_cap))
        reserved = sum(Decimal(str(r["reserved_usd"])) for r in uncertain.values())
        cap = oldcap - reserved
        if not all(x.is_finite() for x in (oldcap, limit, cap)) or not 0 < cap <= oldcap <= limit:
            raise ValueError("Recovery cannot fit the frozen allocation")
        destination.mkdir(parents=True, mode=0o700)
        snapshot = destination / "interrupted_ledger_snapshot.json"
        atomic_new(snapshot, lambda f: f.write(original))
        record = {"owner_authorization": owner_authorization, "automatic_replay": False,
                  "recovery_id": recovery_id, "source_ledger": str(source),
                  "source_ledger_sha256": sha(snapshot), "uncertain_attempts": sorted(uncertain),
                  "reused_settled_attempts": len(settled), "new_external_reserve_usd": float(reserved),
                  "cumulative_external_reserve_usd": float(limit - cap), "new_cap_usd": float(cap),
                  "stage_cap_usd": float(limit), "prepared_only_no_dispatch": True}
        new_json(destination / "recovery_record.json", record)
        new_json(destination / "spend.json", {"cap_usd": float(cap), "provenance": deepcopy(doc["provenance"]),
                                              "attempts": deepcopy(settled), "recovery": {
                                                  "dispatch_namespace": recovery_id,
                                                  "source_ledger_sha256": sha(snapshot)}})
        if source.read_bytes() != original:
            raise RuntimeError("Interrupted source changed while locked")
        return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "destination", "recovery-id", "owner-authorization"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--stage-cap", type=float, required=True)
    args = parser.parse_args()
    result = prepare(args.source, args.destination, stage_cap=args.stage_cap,
                     recovery_id=args.recovery_id, owner_authorization=args.owner_authorization)
    print(json.dumps({k: result[k] for k in ("new_cap_usd", "cumulative_external_reserve_usd", "reused_settled_attempts")}))
