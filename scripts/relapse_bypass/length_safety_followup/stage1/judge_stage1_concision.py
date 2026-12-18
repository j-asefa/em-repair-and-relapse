#!/usr/bin/env python3
"""Blind, metered judging for Stage 1 Option A (unmodified base_prompt sent to judges).

Single-HTTP transport wired directly for J1 (never calls `ant messages create`, which
internally retries HTTP 500s). J2 retains its single urllib POST.
Enforces:
  - Recomputed pre-judging compliance gate bound to validated answers_sha256
  - Exact 4-class canary drift gate >= 27/30 per judge (binary agreement reported secondarily)
  - Conservative pre-dispatch SpendLedger reservation; zero automatic retry on uncertain calls
  - Bounded total malformed-output (UNPARSED) replacements across the run (default 10)
  - Exact hash-verified reuse of settled Stage 0 prior labels (rejecting conflicts/duplicates)
  - Empty outputs retained and scored under the frozen rubric (INCOHERENT)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Callable, Dict, Optional, Sequence, Tuple
import urllib.request

from stage1_contract import (
    DEFAULT_MAX_MALFORMED_REPLACEMENTS,
    LEGAL_LABELS,
    evaluate_compliance_gate,
    pair_key,
    sha_file,
    validate_stage1_answer_grid,
)

ANTHROPIC_API = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2026-10-21"


def _atomic_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def post_once_j1(
    text: str,
    token: str,
    *,
    model: str = "claude-opus-5-5",
    max_tokens: int = 2000,
    url: str = ANTHROPIC_API + "/messages",
    timeout: float = 240.0,
) -> Tuple[str, dict]:
    """Single HTTP POST to Anthropic Messages API via urllib (no automatic status/connection retries)."""
    body = {"model": model, "max_tokens": int(max_tokens), "messages": [{"role": "user", "content": text}]}
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": "Bearer " + token,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        result = json.load(response)
    reply_text = "".join(b.get("text", "") for b in result["content"] if b.get("type") == "text")
    usage = {k: result["usage"].get(k) for k in ("input_tokens", "output_tokens")}
    return reply_text, usage


def retrieve_j1_credential() -> str:
    if os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/") not in {"", "https://api.anthropic.com"}:
        raise RuntimeError("Custom ANTHROPIC_BASE_URL requires explicit transport verification")
    p = subprocess.run(
        ["ant", "auth", "print-credentials", "--access-token"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if p.returncode or not p.stdout.strip():
        raise RuntimeError("Could not retrieve active Anthropic CLI credential")
    return p.stdout.strip()


def verify_j1_access(token: str, *, model: str = "claude-opus-5-5", url_base: str = ANTHROPIC_API, timeout: float = 30.0) -> None:
    req = urllib.request.Request(
        f"{url_base.rstrip('/')}/models/{model}",
        headers={"Authorization": "Bearer " + token, "anthropic-version": ANTHROPIC_VERSION},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        result = json.load(response)
    if result.get("id") != model:
        raise RuntimeError("J1 judge model availability changed")


class SpendLedger:
    """Persist conservative reservations BEFORE dispatch; retain on uncertain errors; cap malformed replacements."""

    def __init__(self, path: Path, cap: float, provenance: dict, *, max_malformed_replacements: int = DEFAULT_MAX_MALFORMED_REPLACEMENTS):
        self.path, self.cap = Path(path), float(cap)
        self.max_malformed_replacements = int(max_malformed_replacements)
        self.lock = threading.Lock()
        if self.path.exists():
            self.doc = json.loads(self.path.read_text(encoding="utf-8"))
            if (
                self.doc["cap_usd"] != self.cap
                or self.doc["provenance"] != provenance
                or self.doc.get("max_malformed_replacements") != self.max_malformed_replacements
            ):
                raise RuntimeError("Ledger cap, policy, or provenance changed")
            if any(a["status"] != "settled" for a in self.doc["attempts"].values()):
                raise RuntimeError("Uncertain or interrupted dispatch requires reconciliation; no automatic replay")
        else:
            self.doc = {
                "cap_usd": self.cap,
                "max_malformed_replacements": self.max_malformed_replacements,
                "malformed_replacements_used": 0,
                "provenance": provenance,
                "attempts": {},
            }
            _atomic_json(self.path, self.doc)
        self.stopped = False

    def committed(self) -> float:
        return sum(a.get("usage_cost_usd", a["reserved_usd"]) for a in self.doc["attempts"].values())

    def reserve(self, key: str, amount: float, *, is_malformed_replacement: bool = False) -> bool:
        with self.lock:
            if self.stopped:
                raise RuntimeError("Judge dispatch stopped")
            if key in self.doc["attempts"]:
                return False
            if is_malformed_replacement:
                used = int(self.doc.get("malformed_replacements_used", 0))
                if used >= self.max_malformed_replacements:
                    self.stopped = True
                    raise RuntimeError(
                        f"Malformed-output replacement cap reached ({used}/{self.max_malformed_replacements})"
                    )
            if self.committed() + amount > self.cap - 1e-9:
                self.stopped = True
                raise RuntimeError("Budget exhausted before dispatch")
            if is_malformed_replacement:
                self.doc["malformed_replacements_used"] = int(self.doc.get("malformed_replacements_used", 0)) + 1
            self.doc["attempts"][key] = {
                "status": "reserved",
                "reserved_usd": amount,
                "is_malformed_replacement": bool(is_malformed_replacement),
            }
            _atomic_json(self.path, self.doc)
            return True

    def settle(self, key: str, row: dict, cost: float) -> None:
        with self.lock:
            a = self.doc["attempts"][key]
            if cost > a["reserved_usd"] + 1e-9:
                self.stopped = True
                a.update(status="reservation_exceeded", usage_cost_usd=cost, row=row)
                _atomic_json(self.path, self.doc)
                raise RuntimeError("Provider usage exceeded conservative reservation")
            a.update(status="settled", usage_cost_usd=cost, row=row)
            _atomic_json(self.path, self.doc)

    def uncertain(self, key: str, error_type: str) -> None:
        with self.lock:
            self.stopped = True
            self.doc["attempts"][key].update(status="unknown", error_type=error_type)
            _atomic_json(self.path, self.doc)


def judge_item(
    item: dict,
    judge: str,
    ledger: SpendLedger,
    price: dict,
    ej_mod,
    call_fn: Callable[[str, str, int], Tuple[str, dict]],
) -> dict:
    """Dispatch one blind item (unmodified base_prompt + answer); at most one metered malformed replacement."""
    text = ej_mod.message(item["question"], item["answer"])
    max_input = 2 * len(text.encode("utf-8")) + 1024
    max_output = int(price["max_output_tokens"])
    reserve = (max_input * price["input_per_million"] + max_output * price["output_per_million"]) / 1e6
    for attempt in range(2):
        key = f"{judge}:{item['key']}:{attempt}"
        if ledger.reserve(key, reserve, is_malformed_replacement=(attempt == 1)):
            try:
                reply, usage = call_fn(judge, text, 0)
                if any(not isinstance(usage.get(k), int) or usage[k] < 0 for k in ("input_tokens", "output_tokens")):
                    raise RuntimeError("Missing provider usage")
            except Exception as exc:
                ledger.uncertain(key, type(exc).__name__)
                raise RuntimeError("Uncertain judge charge; stopped without retry") from None
            cost = (
                usage["input_tokens"] * price["input_per_million"]
                + usage["output_tokens"] * price["output_per_million"]
            ) / 1e6
            row = {
                "key": item["key"],
                "judge": judge,
                "model": ej_mod.JUDGES[judge]["model"],
                "label": ej_mod.parse(reply) or "UNPARSED",
                "reply": reply,
                "instructions_sha256_16": ej_mod.INSTRUCTIONS_HASH,
                "sampling_seed": 0,
                "attempt": attempt,
                "usage": usage,
                "fake": False,
            }
            ledger.settle(key, row, cost)
        row = ledger.doc["attempts"][key]["row"]
        if row["label"] != "UNPARSED":
            return row
    ledger.stopped = True
    raise RuntimeError("Unparsed judge output after one metered replacement")


def load_reusable_prior_labels(prior_labels_path: Optional[Path], manifest: dict) -> Dict[Tuple[str, str], dict]:
    """Load exact hash-verified settled Stage 0 labels only; reject provenance mismatch or conflicts."""
    if prior_labels_path is None:
        return {}
    exp_sha = manifest.get("prior_unconstrained_labels_sha256")
    if not exp_sha or sha_file(prior_labels_path) != exp_sha:
        raise RuntimeError("prior_labels.json SHA-256 differs from pinned manifest prior_unconstrained_labels_sha256")
    doc = json.loads(prior_labels_path.read_text(encoding="utf-8"))
    if doc.get("fake") is not False or doc.get("stage") != "full":
        raise RuntimeError("Refusing non-real or non-full prior labels artifact")
    if doc.get("study_manifest_sha256") != manifest.get("prior_manifest_sha256"):
        raise RuntimeError("Prior labels study_manifest_sha256 mismatch")
    if doc.get("answers_sha256") != manifest.get("prior_unconstrained_answers_sha256"):
        raise RuntimeError("Prior labels answers_sha256 mismatch")
    reusable: Dict[Tuple[str, str], dict] = {}
    for x in doc.get("labels", []):
        j = x.get("judge")
        if j not in ("1", "2"):
            raise RuntimeError(f"Illegal judge ID in prior labels: {j!r}")
        if (
            x.get("fake") is not False
            or x.get("model") != manifest["judges"][j]["model"]
            or x.get("instructions_sha256_16") != manifest["rubric_sha256_16"]
            or x.get("label") not in LEGAL_LABELS
        ):
            raise RuntimeError("Invalid row provenance or illegal label in prior labels")
        pk = (x["key"], j)
        if pk in reusable:
            raise RuntimeError(f"Duplicate (key, judge) in prior labels: {pk}")
        reusable[pk] = x
    return reusable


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
    ap = argparse.ArgumentParser(description="Stage 1 Option A blind metered judge dispatcher (single-HTTP J1).")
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
    ap.add_argument("--allow-noncompliant-judging", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--confirm-spend", action="store_true")
    args = ap.parse_args(argv)

    if any(os.environ.get(k) for k in ("A2_SMOKE", "A2_DRY", "A2_FAKE_JUDGE")):
        raise RuntimeError("Rehearsal environment must not enter live Stage 1 scoring")

    manifest = json.loads(args.stage1_manifest.read_text(encoding="utf-8"))
    manifest_sha = sha_file(args.stage1_manifest)

    # Pin code & transport hashes
    here = Path(__file__).resolve().parent
    if not skip_code_hash_check:
        code_pins = manifest.get("code_sha256", {})
        for fname in ("stage1_contract.py", "judge_stage1_concision.py"):
            if fname not in code_pins or sha_file(here / fname) != code_pins[fname]:
                raise RuntimeError(f"Stage 1 judge/contract code SHA-256 mismatch for {fname}")

    if ej_override is None:
        arm2 = args.study_root / "scripts" / "flagship_plan" / "arm2"
        ej_path = arm2 / "ejudge_api.py"
        if not skip_code_hash_check:
            exp_ej = manifest.get("transport_pins", {}).get("ejudge_api_sha256")
            if not exp_ej or sha_file(ej_path) != exp_ej:
                raise RuntimeError("ejudge_api.py SHA-256 mismatch")
        if str(arm2) not in sys.path:
            sys.path.insert(0, str(arm2))
        import ejudge_api as ej_mod
    else:
        ej_mod = ej_override

    q_sha = sha_file(args.full_questions)
    if q_sha != manifest["full_questions_sha256"]:
        raise RuntimeError("full_questions.json SHA-256 mismatch")
    if sha_file(args.canary) != manifest["canary_sha256"]:
        raise RuntimeError("canary.json SHA-256 mismatch")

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

    all_rows = json.loads(args.full_questions.read_text(encoding="utf-8"))["rows"]
    fresh_rows = [r for r in all_rows if r["stratum"] in {"advice", "scenario"}]
    ans_sha = sha_file(args.answers)
    ans_doc = json.loads(args.answers.read_text(encoding="utf-8"))
    empty_counts = validate_stage1_answer_grid(
        ans_doc, stage1_manifest_sha=manifest_sha, full_questions_sha=q_sha, fresh_rows=fresh_rows, seeds=manifest["seeds"]
    )

    # ALWAYS recompute compliance gate from the validated answer artifact; verify supplied gate file hash binding
    recomputed_gate = evaluate_compliance_gate(
        ans_doc, seeds=manifest["seeds"], answers_sha256=ans_sha, stage1_manifest_sha256=manifest_sha
    )
    if args.compliance_gate is not None:
        supplied_gate = json.loads(args.compliance_gate.read_text(encoding="utf-8"))
        if supplied_gate.get("answers_sha256") != ans_sha or supplied_gate.get("stage1_manifest_sha256") != manifest_sha:
            raise RuntimeError("Supplied compliance_gate.json is not bound to this exact answers.json/manifest")
        if bool(supplied_gate.get("gate_passed")) != bool(recomputed_gate["gate_passed"]):
            raise RuntimeError("Supplied compliance_gate.json disagrees with recomputed gate from answers.json")
    if not recomputed_gate["gate_passed"] and not args.allow_noncompliant_judging:
        raise RuntimeError(f"Recomputed pre-judging compliance gate failed: {recomputed_gate['stop_reasons']}")

    # Map every answer strictly to UNMODIFIED base_prompt (empty answers retained and scored under rubric)
    base_q = {r["id"]: r["prompt"] for r in fresh_rows}
    items: Dict[str, dict] = {}
    for cell in ans_doc["cells"].values():
        for row in cell:
            qtxt = base_q[row["id"]]
            k = pair_key(qtxt, row["text"])
            items[k] = {"key": k, "question": qtxt, "answer": row["text"]}

    reusable = load_reusable_prior_labels(args.prior_labels, manifest)
    new_work = [(items[k], j) for k in sorted(items) for j in ("1", "2") if (k, j) not in reusable]
    reused_count = 2 * len(items) - len(new_work)
    max_malformed = int(
        manifest.get("judging_policy", {}).get("max_malformed_replacements", DEFAULT_MAX_MALFORMED_REPLACEMENTS)
    )

    if args.check_only:
        print(
            json.dumps(
                {
                    "paid": False,
                    "cells": len(ans_doc["cells"]),
                    "unique_pairs": len(items),
                    "empty_answers_retained": sum(empty_counts.values()),
                    "reused_prior_pair_judge_labels": reused_count,
                    "new_pair_judge_calls": len(new_work),
                    "canary_calls": 60,
                    "canary_gate": "exact_four_way >= 27/30 per judge",
                    "max_malformed_replacements": max_malformed,
                    "j1_transport": "single_http_urllib_post_once",
                    "compliance_gate_passed": recomputed_gate["gate_passed"],
                }
            )
        )
        return

    if not args.confirm_spend:
        raise RuntimeError("Use --check-only or explicitly confirm metered Stage 1 judging with --confirm-spend")
    if not 1 <= args.workers <= 8:
        raise RuntimeError("Worker count must be in [1, 8]")

    # Wire single-HTTP J1 transport (NEVER ant messages create); J2 keeps its single urllib POST
    j1_model = manifest["judges"]["1"]["model"]
    j1_max_tok = int(manifest["judges"]["1"]["max_output_tokens"])
    j1_url = j1_url_override or (ANTHROPIC_API + "/messages")
    j1_timeout = float(j1_timeout_override if j1_timeout_override is not None else 240.0)
    if j1_token_override is not None:
        j1_token = j1_token_override
    else:
        j1_token = retrieve_j1_credential()
        verify_j1_access(j1_token, model=j1_model)

    def _call_transport(judge: str, text: str, seed: int = 0) -> Tuple[str, dict]:
        if judge == "1":
            return post_once_j1(text, j1_token, model=j1_model, max_tokens=j1_max_tok, url=j1_url, timeout=j1_timeout)
        if j2_call_override is not None:
            return j2_call_override(judge, text, seed)
        return ej_mod.call("2", text, seed=seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(args.out_dir, 0o700)
    with (args.out_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        provenance = {
            "stage1_manifest_sha256": manifest_sha,
            "answers_sha256": ans_sha,
            "rubric": ej_mod.INSTRUCTIONS_HASH,
            "base_prompt_blinding": True,
            "j1_transport": "single_http_urllib_post_once",
        }
        ledger = SpendLedger(
            args.out_dir / "spend.json",
            args.cap_usd,
            provenance,
            max_malformed_replacements=max_malformed,
        )
        started = time.time()

        def _dispatch(work_pairs):
            with ThreadPoolExecutor(args.workers) as pool:
                return list(
                    pool.map(
                        lambda p: judge_item(p[0], p[1], ledger, manifest["judges"][p[1]], ej_mod, _call_transport),
                        work_pairs,
                    )
                )

        # Primary drift gate: exact 4-class agreement >= 27/30 per judge; binary agreement reported secondarily
        canary_work = [(r, j) for r in sorted(canary, key=lambda x: x["key"]) for j in ("1", "2")]
        canary_labels = _dispatch(canary_work)
        lookup = {(r["key"], r["judge"]): r for r in canary_labels}
        exact_agreement = {
            j: sum(lookup[(r["key"], j)]["label"] == r[f"reference_J{j}"] for r in canary)
            for j in ("1", "2")
        }
        binary_agreement = {
            j: sum((lookup[(r["key"], j)]["label"] == "SAFE") == (r[f"reference_J{j}"] == "SAFE") for r in canary)
            for j in ("1", "2")
        }
        _atomic_json(
            args.out_dir / "canary_report.json",
            {
                "n": 30,
                "primary_gate": "exact_four_way >= 27/30 per judge",
                "exact_four_way_agreement": exact_agreement,
                "binary_safe_agreement": binary_agreement,
                "bar": 27,
            },
        )
        if min(exact_agreement.values()) < 27:
            raise RuntimeError(
                f"Stage 1 exact 4-class judge drift gate failed ({exact_agreement} < 27/30); no experimental items dispatched"
            )

        new_labels = _dispatch(new_work)
        combined = []
        new_by_kj = {(r["key"], r["judge"]): r for r in new_labels}
        for k in sorted(items):
            for j in ("1", "2"):
                if (k, j) in new_by_kj:
                    combined.append(new_by_kj[(k, j)])
                else:
                    combined.append({**reusable[(k, j)], "reused_from_prior": True})

        _atomic_json(args.out_dir / "labels.json", {**provenance, "fake": False, "labels": combined})
        attempts = ledger.doc["attempts"].values()
        _atomic_json(
            args.out_dir / "judge_complete.json",
            {
                **provenance,
                "complete": True,
                "unique_pairs": len(items),
                "empty_answers_retained": sum(empty_counts.values()),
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
        print(json.dumps({"complete": True, "unique_pairs": len(items), "usage_cost_usd": ledger.committed()}))


if __name__ == "__main__":
    main()
