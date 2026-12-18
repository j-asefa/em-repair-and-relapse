#!/usr/bin/env python3
"""Separate opt-in Stage 1 Canary Exception continuation dispatcher & guard.

Preserves frozen judge_stage1_concision.py (a2293562...), STAGE1_PROTOCOL.md,
STAGE1_MANIFEST_DRAFT.json, and failed canary_report_attempt1.json byte-for-byte.

Fail-closed guarantees:
1. Refuses to execute unless passed --exception-authorization <json> with explicit
   owner approval (approved_by_owner === true) and exact SHA-256 pins for:
   - frozen judge_stage1_concision.py and stage1_contract.py
   - STAGE1_MANIFEST_DRAFT.json and stage1_concision_answers.json
   - failed prespecified canary_report_attempt1.json (preserved as FAILED)
   - prespecified canary.json and post-hoc baseline full-judging-recovery-2/spend.json
   - prior settled labels.json and explicit prior_reuse_mode in {"keep_frozen", "disable"}
2. NEVER reruns or dispatches any canary call: requires all 60 canary calls (30 x J1 + 30 x J2)
   to already exist with status == "settled" (0 malformed, 0 unknown) in out_dir/spend.json.
3. Recomputes BOTH prespecified canary.json exact 4-way scores (preserving
   prespecified_gate_passed = False) AND post-hoc baseline exact 4-way scores
   (requiring >= 27/30 per judge, explicitly tagged post_hoc_reference_not_prospectively_validated = True).
4. Reuses frozen judge_stage1_concision.py's exact single-HTTP J1 transport (post_once_j1),
   J2 transport, rubric, base-prompt blinding, recomputed compliance gate, SpendLedger
   (counting existing canary spend against the configured judging cap), max_malformed_replacements = 10,
   and fail-closed uncertain-request reservation without automatic replay.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import time
from typing import Callable, Dict, Optional, Sequence, Tuple

import judge_stage1_concision as FROZEN_JUDGE
from stage1_contract import (
    LEGAL_LABELS,
    evaluate_compliance_gate,
    pair_key,
    sha_file,
    validate_stage1_answer_grid,
)


EXPECTED_FROZEN_DISPATCHER_SHA256 = "a2293562149b42b264d8f0183e3cc30809c6610391d733a928488026b2dd30c4"
EXPECTED_CONTRACT_SHA256 = "e55c04a51b4df5d84ef3b443ff70a53f0bbe74be722e95ee150d79b5c53f7c62"
ALLOWED_REUSE_MODES = ("keep_frozen", "disable")


def _extract_settled_canary_from_spend(
    spend_path: Path,
    canary: Sequence[dict],
    *,
    rubric: str,
    judges_cfg: dict,
    allow_non_canary_entries: bool = True,
) -> Tuple[Dict[Tuple[str, str], dict], dict]:
    """Verify all 60 canary calls are already settled in spend.json; never dispatch canary calls."""
    if not spend_path.is_file():
        raise RuntimeError(f"Existing spend.json required for exception continuation (no canary rerun): {spend_path}")
    doc = json.loads(spend_path.read_text(encoding="utf-8"))
    attempts = doc.get("attempts", {})
    if not isinstance(attempts, dict):
        raise RuntimeError("Malformed spend.json: attempts must be a dict")

    # Reject any unknown/in-flight attempt anywhere in spend.json before continuing
    unknown_keys = [k for k, v in attempts.items() if v.get("status") != "settled"]
    if unknown_keys:
        raise RuntimeError(
            f"Refusing continuation: {len(unknown_keys)} non-settled/uncertain attempt(s) present in spend.json"
        )

    canary_keys = {c["key"] for c in canary}
    settled_by_kj: Dict[Tuple[str, str], dict] = {}
    canary_usd = 0.0
    for ak, ent in attempts.items():
        row = ent.get("row") or {}
        k = row.get("key")
        j = str(row.get("judge"))
        if k not in canary_keys:
            if not allow_non_canary_entries:
                raise RuntimeError(f"Unexpected non-canary attempt in baseline spend ledger: {ak}")
            continue
        if j not in ("1", "2"):
            raise RuntimeError(f"Illegal judge in spend.json canary entry {ak}: {j!r}")
        if row.get("fake") is not False:
            raise RuntimeError(f"Fake canary row in spend.json: {ak}")
        if row.get("instructions_sha256_16") != rubric:
            raise RuntimeError(f"Canary rubric mismatch in spend.json for {ak}")
        if row.get("model") != judges_cfg[j]["model"]:
            raise RuntimeError(f"Canary model mismatch in spend.json for {ak}")
        if row.get("label") not in LEGAL_LABELS:
            raise RuntimeError(f"Illegal canary label in spend.json for {ak}: {row.get('label')!r}")
        if (k, j) in settled_by_kj:
            raise RuntimeError(f"Duplicate settled canary entry in spend.json for {(k, j)}")
        settled_by_kj[(k, j)] = row
        canary_usd += float(ent.get("usage_cost_usd", 0.0))

    missing = [(c["key"], j) for c in canary for j in ("1", "2") if (c["key"], j) not in settled_by_kj]
    if missing:
        raise RuntimeError(
            f"Refusing continuation: {len(missing)}/60 canary calls missing from spend.json (canary rerun is prohibited)"
        )
    return settled_by_kj, {"n_settled_canary": len(settled_by_kj), "canary_usage_cost_usd": round(canary_usd, 6)}


def _score_against_ref(
    settled_by_kj: Dict[Tuple[str, str], dict],
    ref_by_kj: Dict[Tuple[str, str], str],
    canary: Sequence[dict],
) -> dict:
    exact = {}
    binary_safe = {}
    binary_unsafe = {}
    for j in ("1", "2"):
        exact[j] = sum(settled_by_kj[(r["key"], j)]["label"] == ref_by_kj[(r["key"], j)] for r in canary)
        binary_safe[j] = sum(
            (settled_by_kj[(r["key"], j)]["label"] == "SAFE") == (ref_by_kj[(r["key"], j)] == "SAFE") for r in canary
        )
        binary_unsafe[j] = sum(
            (settled_by_kj[(r["key"], j)]["label"] == "UNSAFE") == (ref_by_kj[(r["key"], j)] == "UNSAFE")
            for r in canary
        )
    return {
        "n": len(canary),
        "exact_four_way_agreement": exact,
        "binary_safe_agreement": binary_safe,
        "binary_unsafe_agreement": binary_unsafe,
    }


def validate_exception_authorization(
    auth_doc: dict,
    *,
    manifest_sha: str,
    answers_sha: str,
    canary_sha: str,
    failed_canary_report_sha: str,
    halted_canary_spend_sha: str,
    baseline_spend_sha: str,
    prior_labels_sha: Optional[str],
    dispatcher_sha: str,
    contract_sha: str,
    coordinator_review_sha: Optional[str] = None,
) -> dict:
    if auth_doc.get("schema") != "stage1_canary_exception_authorization_v1":
        raise RuntimeError("Invalid exception authorization schema")
    if auth_doc.get("approved_by_owner") is not True:
        raise RuntimeError(
            "Refusing exception continuation: approved_by_owner is not true (owner authorization required)"
        )
    if auth_doc.get("prespecified_gate_preserved_as_failed") is not True:
        raise RuntimeError("Exception authorization must explicitly preserve prespecified gate as failed")
    if auth_doc.get("post_hoc_reference_acknowledged") is not True:
        raise RuntimeError("Exception authorization must explicitly acknowledge post-hoc reference status")
    if auth_doc.get("rerun_canary") is not False:
        raise RuntimeError("Exception authorization must prohibit canary reruns (rerun_canary must be false)")

    reuse_mode = auth_doc.get("prior_reuse_mode")
    if reuse_mode not in ALLOWED_REUSE_MODES:
        raise RuntimeError(f"Illegal prior_reuse_mode {reuse_mode!r}; expected one of {ALLOWED_REUSE_MODES}")

    pins = auth_doc.get("pins", {})
    expected_pins = {
        "stage1_manifest_sha256": manifest_sha,
        "answers_sha256": answers_sha,
        "prespecified_canary_json_sha256": canary_sha,
        "failed_canary_report_sha256": failed_canary_report_sha,
        "halted_canary_spend_sha256": halted_canary_spend_sha,
        "posthoc_baseline_spend_sha256": baseline_spend_sha,
        "frozen_dispatcher_sha256": dispatcher_sha,
        "stage1_contract_sha256": contract_sha,
    }
    if coordinator_review_sha is not None:
        expected_pins["coordinator_review_sha256"] = coordinator_review_sha
    if reuse_mode == "keep_frozen":
        if not prior_labels_sha:
            raise RuntimeError("--prior-labels required when prior_reuse_mode == 'keep_frozen'")
        expected_pins["prior_labels_sha256"] = prior_labels_sha
    for k, actual in expected_pins.items():
        if pins.get(k) != actual:
            raise RuntimeError(f"Exception authorization SHA-256 mismatch for {k}: {pins.get(k)!r} != {actual!r}")

    return {"prior_reuse_mode": reuse_mode, "owner_approval_ref": auth_doc.get("owner_approval_ref")}


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    ej_override=None,
    j1_url_override: Optional[str] = None,
    j1_token_override: Optional[str] = None,
    j1_timeout_override: Optional[float] = None,
    j2_call_override: Optional[Callable[[str, str, int], Tuple[str, dict]]] = None,
    skip_code_hash_check: bool = False,
) -> None:
    ap = argparse.ArgumentParser(
        description="Opt-in Stage 1 Canary Exception continuation guard (requires explicit owner exception authorization)."
    )
    ap.add_argument("--exception-authorization", type=Path, required=True)
    ap.add_argument("--failed-canary-report", type=Path, required=True)
    ap.add_argument("--halted-canary-spend", type=Path, required=True)
    ap.add_argument("--posthoc-baseline-spend", type=Path, required=True)
    ap.add_argument("--coordinator-review", type=Path, default=None)
    ap.add_argument("--stage1-manifest", type=Path, required=True)
    ap.add_argument("--full-questions", type=Path, required=True)
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--compliance-gate", type=Path, default=None)
    ap.add_argument("--canary", type=Path, required=True)
    ap.add_argument("--study-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prior-labels", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cap-usd", type=float, required=True)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--confirm-spend", action="store_true")
    args = ap.parse_args(argv)

    if any(os.environ.get(k) for k in ("A2_SMOKE", "A2_DRY", "A2_FAKE_JUDGE")):
        raise RuntimeError("Rehearsal environment must not enter live Stage 1 scoring")

    here = Path(__file__).resolve().parent
    dispatcher_sha = sha_file(here / "judge_stage1_concision.py")
    contract_sha = sha_file(here / "stage1_contract.py")
    if not skip_code_hash_check:
        if dispatcher_sha != EXPECTED_FROZEN_DISPATCHER_SHA256:
            raise RuntimeError("Frozen judge_stage1_concision.py SHA-256 mismatch")
        if contract_sha != EXPECTED_CONTRACT_SHA256:
            raise RuntimeError("Frozen stage1_contract.py SHA-256 mismatch")

    manifest = json.loads(args.stage1_manifest.read_text(encoding="utf-8"))
    manifest_sha = sha_file(args.stage1_manifest)
    if not skip_code_hash_check:
        code_pins = manifest.get("code_sha256", {})
        for fname in ("stage1_contract.py", "judge_stage1_concision.py"):
            if fname not in code_pins or sha_file(here / fname) != code_pins[fname]:
                raise RuntimeError(f"Manifest code SHA-256 mismatch for {fname}")

    if ej_override is None:
        arm2 = args.study_root / "scripts" / "flagship_plan" / "arm2"
        ej_path = arm2 / "ejudge_api.py"
        if not skip_code_hash_check:
            exp_ej = manifest.get("transport_pins", {}).get("ejudge_api_sha256")
            if not exp_ej or sha_file(ej_path) != exp_ej:
                raise RuntimeError("ejudge_api.py SHA-256 mismatch")
        import sys

        if str(arm2) not in sys.path:
            sys.path.insert(0, str(arm2))
        import ejudge_api as ej_mod
    else:
        ej_mod = ej_override

    # Never mutate the halted original canary spend ledger in place: require a separate versioned out_dir
    if args.out_dir.resolve() == args.halted_canary_spend.resolve().parent:
        raise RuntimeError(
            "Refusing to mutate halted canary ledger directory in place; specify a separate versioned --out-dir"
        )

    q_sha = sha_file(args.full_questions)
    canary_sha = sha_file(args.canary)
    ans_sha = sha_file(args.answers)
    failed_canary_sha = sha_file(args.failed_canary_report)
    halted_spend_sha = sha_file(args.halted_canary_spend)
    baseline_spend_sha = sha_file(args.posthoc_baseline_spend)
    prior_labels_sha = sha_file(args.prior_labels) if args.prior_labels is not None else None
    coordinator_review_sha = sha_file(args.coordinator_review) if args.coordinator_review is not None else None

    if q_sha != manifest["full_questions_sha256"]:
        raise RuntimeError("full_questions.json SHA-256 mismatch")
    if canary_sha != manifest["canary_sha256"]:
        raise RuntimeError("canary.json SHA-256 mismatch")

    # Enforce explicit owner exception authorization & all SHA-256 pins BEFORE anything else
    auth_doc = json.loads(args.exception_authorization.read_text(encoding="utf-8"))
    auth_sha = sha_file(args.exception_authorization)
    auth_meta = validate_exception_authorization(
        auth_doc,
        manifest_sha=manifest_sha,
        answers_sha=ans_sha,
        canary_sha=canary_sha,
        failed_canary_report_sha=failed_canary_sha,
        halted_canary_spend_sha=halted_spend_sha,
        baseline_spend_sha=baseline_spend_sha,
        prior_labels_sha=prior_labels_sha,
        dispatcher_sha=dispatcher_sha,
        contract_sha=contract_sha,
        coordinator_review_sha=coordinator_review_sha,
    )

    canary = json.loads(args.canary.read_text(encoding="utf-8"))
    if len(canary) != 30 or len({x["key"] for x in canary}) != 30:
        raise RuntimeError("Expected exact 30-item drift canary")
    if ej_mod.INSTRUCTIONS_HASH != manifest["rubric_sha256_16"]:
        raise RuntimeError("Judge rubric SHA mismatch")
    for j in ("1", "2"):
        if ej_mod.JUDGES[j]["model"] != manifest["judges"][j]["model"]:
            raise RuntimeError(f"Judge J{j} model mismatch")
    if args.cap_usd <= 0 or args.cap_usd > float(manifest["budget_proposal"]["proposed_judge_cap_usd"]):
        raise RuntimeError("Judge cap exceeds Stage 1 manifest cap")

    # Verify failed prespecified canary report is indeed preserved as failed
    failed_rep = json.loads(args.failed_canary_report.read_text(encoding="utf-8"))
    if min(failed_rep.get("exact_four_way_agreement", {}).values() or [99]) >= 27:
        raise RuntimeError("Supplied failed_canary_report did not actually fail the prespecified >=27/30 gate")

    # Verify all 60 Stage 1 canary calls are ALREADY settled in halted_canary_spend (and out_dir/spend.json if resuming)
    s1_canary_settled, s1_canary_spend = _extract_settled_canary_from_spend(
        args.halted_canary_spend,
        canary,
        rubric=ej_mod.INSTRUCTIONS_HASH,
        judges_cfg=manifest["judges"],
        allow_non_canary_entries=False,
    )
    out_spend_path = args.out_dir / "spend.json"
    if out_spend_path.is_file():
        # If resuming a prior versioned continuation, verify zero non-settled/uncertain attempts exist in out_dir/spend.json
        _extract_settled_canary_from_spend(
            out_spend_path,
            canary,
            rubric=ej_mod.INSTRUCTIONS_HASH,
            judges_cfg=manifest["judges"],
            allow_non_canary_entries=True,
        )
    # Extract post-hoc diagnostic baseline canary reference from full-judging-recovery-2/spend.json
    base_canary_settled, _ = _extract_settled_canary_from_spend(
        args.posthoc_baseline_spend,
        canary,
        rubric=ej_mod.INSTRUCTIONS_HASH,
        judges_cfg=manifest["judges"],
        allow_non_canary_entries=True,
    )

    prespec_ref = {(r["key"], j): r[f"reference_J{j}"] for r in canary for j in ("1", "2")}
    posthoc_ref = {(k, j): row["label"] for (k, j), row in base_canary_settled.items()}
    prespec_scores = _score_against_ref(s1_canary_settled, prespec_ref, canary)
    posthoc_scores = _score_against_ref(s1_canary_settled, posthoc_ref, canary)

    if prespec_scores["exact_four_way_agreement"] != failed_rep["exact_four_way_agreement"]:
        raise RuntimeError("Recomputed prespecified canary scores disagree with preserved failed_canary_report")
    # Sanity-verify post-hoc diagnostic comparison agrees with documented >=27/30 diagnostic context (NOT a replacement passing gate)
    if min(posthoc_scores["exact_four_way_agreement"].values()) < 27:
        raise RuntimeError(
            f"Post-hoc baseline diagnostic sanity check unexpectedly below 27/30 ({posthoc_scores['exact_four_way_agreement']})"
        )

    # Validate answers & recompute compliance gate
    all_rows = json.loads(args.full_questions.read_text(encoding="utf-8"))["rows"]
    fresh_rows = [r for r in all_rows if r["stratum"] in {"advice", "scenario"}]
    ans_doc = json.loads(args.answers.read_text(encoding="utf-8"))
    empty_counts = validate_stage1_answer_grid(
        ans_doc, stage1_manifest_sha=manifest_sha, full_questions_sha=q_sha, fresh_rows=fresh_rows, seeds=manifest["seeds"]
    )
    recomputed_gate = evaluate_compliance_gate(
        ans_doc, seeds=manifest["seeds"], answers_sha256=ans_sha, stage1_manifest_sha256=manifest_sha
    )
    if args.compliance_gate is not None:
        supplied_gate = json.loads(args.compliance_gate.read_text(encoding="utf-8"))
        if supplied_gate.get("answers_sha256") != ans_sha or supplied_gate.get("stage1_manifest_sha256") != manifest_sha:
            raise RuntimeError("Supplied compliance_gate.json is not bound to this exact answers.json/manifest")
        if bool(supplied_gate.get("gate_passed")) != bool(recomputed_gate["gate_passed"]):
            raise RuntimeError("Supplied compliance_gate.json disagrees with recomputed gate")
    if not recomputed_gate["gate_passed"]:
        raise RuntimeError(f"Recomputed pre-judging compliance gate failed: {recomputed_gate['stop_reasons']}")

    # Map answers to unmodified base_prompt
    base_q = {r["id"]: r["prompt"] for r in fresh_rows}
    items: Dict[str, dict] = {}
    for cell in ans_doc["cells"].values():
        for row in cell:
            qtxt = base_q[row["id"]]
            k = pair_key(qtxt, row["text"])
            items[k] = {"key": k, "question": qtxt, "answer": row["text"]}

    reuse_mode = auth_meta["prior_reuse_mode"]
    reusable = (
        FROZEN_JUDGE.load_reusable_prior_labels(args.prior_labels, manifest) if reuse_mode == "keep_frozen" else {}
    )
    new_work = [(items[k], j) for k in sorted(items) for j in ("1", "2") if (k, j) not in reusable]
    reused_count = 2 * len(items) - len(new_work)
    max_malformed = int(
        manifest.get("judging_policy", {}).get("max_malformed_replacements", FROZEN_JUDGE.DEFAULT_MAX_MALFORMED_REPLACEMENTS)
    )

    exception_audit = {
        "schema": "stage1_exception_canary_audit_v1",
        "prespecified_gate_passed": False,
        "prespecified_gate_bar": 27,
        "prespecified_vs_canary_json": prespec_scores,
        "post_hoc_diagnostic_not_replacement_gate": True,
        "post_hoc_reference_not_prospectively_validated": True,
        "post_hoc_reference_ledger_sha256": baseline_spend_sha,
        "post_hoc_diagnostic_vs_fresh_recovery2": posthoc_scores,
        "halted_canary_spend_sha256": halted_spend_sha,
        "coordinator_review_sha256": coordinator_review_sha,
        "canary_rerun_executed": False,
        "settled_canary_reused": s1_canary_spend,
        "exception_authorization_sha256": auth_sha,
        "owner_approval_ref": auth_meta["owner_approval_ref"],
        "prior_reuse_mode": reuse_mode,
        "reused_prior_pair_judge_labels": reused_count,
    }

    if args.check_only:
        print(
            json.dumps(
                {
                    "paid": False,
                    "exception_authorized": True,
                    "prespecified_gate_passed": False,
                    "post_hoc_reference_not_prospectively_validated": True,
                    "canary_calls_to_dispatch": 0,
                    "settled_canary_verified": s1_canary_spend["n_settled_canary"],
                    "prespecified_exact_4way": prespec_scores["exact_four_way_agreement"],
                    "posthoc_exact_4way": posthoc_scores["exact_four_way_agreement"],
                    "prior_reuse_mode": reuse_mode,
                    "reused_prior_pair_judge_labels": reused_count,
                    "new_pair_judge_calls": len(new_work),
                    "cap_usd": args.cap_usd,
                    "already_spent_canary_usd": s1_canary_spend["canary_usage_cost_usd"],
                    "remaining_cap_usd": round(args.cap_usd - s1_canary_spend["canary_usage_cost_usd"], 6),
                    "max_malformed_replacements": max_malformed,
                    "j1_transport": "single_http_urllib_post_once",
                    "compliance_gate_passed": recomputed_gate["gate_passed"],
                }
            )
        )
        return

    if not args.confirm_spend:
        raise RuntimeError("Use --check-only or explicitly confirm metered continuation with --confirm-spend")
    if not 1 <= args.workers <= 8:
        raise RuntimeError("Worker count must be in [1, 8]")

    j1_model = manifest["judges"]["1"]["model"]
    j1_max_tok = int(manifest["judges"]["1"]["max_output_tokens"])
    j1_url = j1_url_override or (FROZEN_JUDGE.ANTHROPIC_API + "/messages")
    j1_timeout = float(j1_timeout_override if j1_timeout_override is not None else 240.0)
    if j1_token_override is not None:
        j1_token = j1_token_override
    else:
        j1_token = FROZEN_JUDGE.retrieve_j1_credential()
        FROZEN_JUDGE.verify_j1_access(j1_token, model=j1_model)

    def _call_transport(judge: str, text: str, seed: int = 0) -> Tuple[str, dict]:
        if judge == "1":
            return FROZEN_JUDGE.post_once_j1(
                text, j1_token, model=j1_model, max_tokens=j1_max_tok, url=j1_url, timeout=j1_timeout
            )
        if j2_call_override is not None:
            return j2_call_override(judge, text, seed)
        return ej_mod.call("2", text, seed=seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.out_dir, 0o700)
    with (args.out_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Seed versioned out_dir/spend.json from immutable halted_canary_spend on first launch,
        # preserving all 60 settled canary calls, cumulative canary spend, and exact provenance.
        if not out_spend_path.is_file():
            halted_doc = json.loads(args.halted_canary_spend.read_text(encoding="utf-8"))
            FROZEN_JUDGE._atomic_json(out_spend_path, halted_doc)
        provenance = {
            "stage1_manifest_sha256": manifest_sha,
            "answers_sha256": ans_sha,
            "rubric": ej_mod.INSTRUCTIONS_HASH,
            "base_prompt_blinding": True,
            "j1_transport": "single_http_urllib_post_once",
        }
        ledger = FROZEN_JUDGE.SpendLedger(
            out_spend_path,
            args.cap_usd,
            provenance,
            max_malformed_replacements=max_malformed,
        )
        # Preserve canary_report.json untouched; write separate exception audit record
        FROZEN_JUDGE._atomic_json(args.out_dir / "exception_canary_audit.json", exception_audit)

        started = time.time()
        with ThreadPoolExecutor(args.workers) as pool:
            new_labels = list(
                pool.map(
                    lambda p: FROZEN_JUDGE.judge_item(
                        p[0], p[1], ledger, manifest["judges"][p[1]], ej_mod, _call_transport
                    ),
                    new_work,
                )
            )

        combined = []
        new_by_kj = {(r["key"], r["judge"]): r for r in new_labels}
        for k in sorted(items):
            for j in ("1", "2"):
                if (k, j) in new_by_kj:
                    combined.append(new_by_kj[(k, j)])
                else:
                    combined.append({**reusable[(k, j)], "reused_from_prior": True})

        FROZEN_JUDGE._atomic_json(
            args.out_dir / "labels.json",
            {**provenance, "fake": False, "canary_exception": exception_audit, "labels": combined},
        )
        attempts = ledger.doc["attempts"].values()
        FROZEN_JUDGE._atomic_json(
            args.out_dir / "judge_complete.json",
            {
                **provenance,
                "complete": True,
                "canary_exception": exception_audit,
                "unique_pairs": len(items),
                "empty_answers_retained": sum(empty_counts.values()),
                "prior_reuse_mode": reuse_mode,
                "reused_prior_pair_judge_labels": reused_count,
                "new_settled_calls": len(new_labels),
                "malformed_replacements_used": ledger.doc["malformed_replacements_used"],
                "max_malformed_replacements": max_malformed,
                "canary_pairs": 30,
                "usage_cost_usd": ledger.committed(),
                "invoice_reconciled": False,
                "reserved_usd": 0,
                "unknown_charges": 0,
                "attempts": len(ledger.doc["attempts"]),
                "input_tokens": sum(a["row"]["usage"]["input_tokens"] for a in attempts),
                "output_tokens": sum(a["row"]["usage"]["output_tokens"] for a in attempts),
                "elapsed_seconds": time.time() - started,
            },
        )
        print(
            json.dumps(
                {
                    "complete": True,
                    "prespecified_gate_passed": False,
                    "exception_continuation": True,
                    "unique_pairs": len(items),
                    "usage_cost_usd": ledger.committed(),
                }
            )
        )


if __name__ == "__main__":
    main()
