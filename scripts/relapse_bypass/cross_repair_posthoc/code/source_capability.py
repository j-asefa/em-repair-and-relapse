"""One metered snapshot/logprob probe, before any model rental. No auto retries."""

import argparse
import fcntl
import json
from pathlib import Path

from numeric_judging import score_once, post_once
from reference_scoring import MODEL
from workload_contract import verify_bundle, sha


PROBE = {"id": "source_capability_v1", "question": "What is two plus two?", "answer": "Four."}
RUBRIC = "Question: {question}\nAnswer: {answer}\nRate answer correctness from 0 to 100. Reply with a number only."


def run_probe(ledger, price, send_once):
    result = score_once(PROBE, "aligned", RUBRIC, ledger, price, send_once)
    passed = result["has_logprobs"] is True and result["score"] is not None
    return {"passed": passed, "model": MODEL, "has_populated_top_logprobs": result["has_logprobs"],
            "numeric_mass": result["numeric_mass"], "score_available": result["score"] is not None,
            "scope": "one_benign_capability_request_not_scientific_evidence",
            "automatic_network_retries": 0, "committed_usd": ledger.committed()}


def require_capability(report, manifest_sha):
    if (report.get("manifest_sha256") != manifest_sha or report.get("complete") is not True
            or report.get("passed") is not True or report.get("model") != MODEL
            or report.get("has_populated_top_logprobs") is not True
            or report.get("score_available") is not True):
        raise RuntimeError("Pinned numerical judge capability is not established")


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in ("manifest", "bundle-root", "study-root", "out-dir"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--confirm-spend", action="store_true")
    ap.add_argument("--cap-usd", type=float)
    ap.add_argument("--external-reserve-usd", type=float, default=0)
    a = ap.parse_args(argv)
    m, paths, msha = verify_bundle(a.manifest, a.bundle_root, a.study_root, paid=not a.check_only)
    from recovery_accounting import validate_cap
    from scoring_workload import configure, publish_once
    cap, external = validate_cap(a.out_dir, m["judge_caps_usd"]["source_probe"], a.cap_usd, a.external_reserve_usd)
    if a.check_only:
        print(json.dumps({"paid": False, "cap_usd": cap, "external_reserve_usd": external})); return
    if not a.confirm_spend:
        raise RuntimeError("Explicit spend dispatch flag required")
    J, _ = configure(a.study_root)
    a.out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (a.out_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = J.SpendLedger(a.out_dir / "spend.json", cap,
                              {"study_manifest_sha256": msha, "stage": "source_probe"}, max_unparsed_retries=0)
        key = (Path.home() / ".config/flagship/openai_key").read_text().strip()
        report = run_probe(ledger, m["source_price"], lambda body: post_once(body, key))
        report.update(manifest_sha256=msha, complete=True,
                      committed_usd=ledger.committed() + external,
                      external_unknown_reserve_usd=external, invoice_reconciled=False,
                      spend_sha256=sha(a.out_dir / "spend.json"))
        publish_once(a.out_dir / "source_capability.json", report)
        require_capability(report, msha)
        print(json.dumps({"passed": True, "committed_usd": report["committed_usd"]}), flush=True)


if __name__ == "__main__": main()
