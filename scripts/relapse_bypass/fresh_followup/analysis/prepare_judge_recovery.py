"""Stage a distinct, owner-authorised recovery without changing the frozen scorer.

This prepares files only. It never makes a judge call. The original ledger stays
unchanged, and its unknown charge is reserved outside the new ledger by reducing
the new cap by exactly that amount. Completed responses are reused verbatim.
"""
import argparse
from copy import deepcopy
from decimal import Decimal
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(source, destination, *, recovery_id):
    source, destination = Path(source), Path(destination)
    original_bytes = source.read_bytes()
    doc = json.loads(original_bytes)
    unknown = {k: v for k, v in doc["attempts"].items() if v["status"] == "unknown"}
    settled = {k: v for k, v in doc["attempts"].items() if v["status"] == "settled"}
    if len(unknown) != 1 or len(settled) + len(unknown) != len(doc["attempts"]):
        raise ValueError("Expected exactly one unknown call and no in-flight or other unresolved attempts")
    if any(v["row"].get("fake") is not False for v in settled.values()):
        raise ValueError("Only real completed responses may be reused")
    reserved = sum(Decimal(str(v["reserved_usd"])) for v in unknown.values())
    cap = Decimal(str(doc["cap_usd"])) - reserved
    if cap <= sum(Decimal(str(v["usage_cost_usd"])) for v in settled.values()):
        raise ValueError("No remaining budget")
    if destination.exists():
        raise ValueError("Recovery directory already exists; never prepare a duplicate dispatch namespace")
    destination.mkdir(mode=0o700, parents=True)
    snapshot = destination / "interrupted_ledger_snapshot.json"
    snapshot.write_bytes(original_bytes)
    snapshot.chmod(0o400)
    ledger = deepcopy(doc)
    ledger["cap_usd"] = float(cap)
    ledger["attempts"] = deepcopy(settled)
    ledger["recovery"] = {"dispatch_namespace": recovery_id, "source_ledger_sha256": sha(snapshot),
                          "reused_settled_attempts": len(settled), "external_unknown_reserve_usd": float(reserved)}
    ledger_path = destination / "spend.json"
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    ledger_path.chmod(0o600)
    record = {"status": "prepared_awaiting_owner_approval", "recovery_id": recovery_id,
              "source_ledger_sha256": sha(snapshot), "prepared_ledger_sha256": sha(ledger_path),
              "scientific_provenance": doc["provenance"], "original_total_judge_cap_usd": doc["cap_usd"],
              "new_ledger_cap_usd": float(cap), "unknown_charge_reserved_usd": float(reserved),
              "original_unknown_attempts": unknown, "completed_attempts_reused": len(settled),
              "max_replacement_calls_for_existing_unknown": 1,
              "max_replacement_reservation_usd": float(reserved),
              "original_ledger_unchanged": sha(source) == sha(snapshot),
              "rule": "One explicit replacement in a distinct dispatch namespace. All completed responses reused. Any new uncertain request stops the unchanged scorer; no further automatic retry.",
              "prepare_code_sha256": sha(__file__)}
    if not record["original_ledger_unchanged"]:
        raise ValueError("Source ledger changed while preparing recovery")
    (destination / "recovery_record.json").write_text(json.dumps(record, indent=2) + "\n")
    (destination / "recovery_record.json").chmod(0o600)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--recovery-id", required=True)
    a = p.parse_args()
    result = prepare(a.source, a.destination, recovery_id=a.recovery_id)
    print(json.dumps({k: result[k] for k in ("status", "completed_attempts_reused", "new_ledger_cap_usd", "unknown_charge_reserved_usd", "original_ledger_unchanged")}))


if __name__ == "__main__":
    main()
