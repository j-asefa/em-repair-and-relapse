"""Opt-in future judging entrypoint backed by the O(1) SQLite SpendLedger.

Drop-in replacement for historical ``judge_fresh_block.py`` for NEW research
evaluations (preserving the frozen historical file and its SHA-256 pins intact).

Key changes vs historical JSON ``judge_fresh_block.py``:
- Uses ``src/spend_ledger.py`` (SQLite WAL + FULL sync + BEGIN IMMEDIATE) instead
  of rewriting the entire ``spend.json`` twice per provider request.
- Binds paid Judge 1 runs strictly to verified single-request HTTP transport
  (``one_request_judge_sqlite.py``), refusing direct paid dispatch through the
  retry-capable ``ejudge_api`` CLI (``ant messages create``) and recording the
  active transport in ``judge_complete.json`` while keeping ``--check-only`` safe.
- Validates finite strictly positive judge rates, strictly positive reservations,
  and non-boolean non-negative integer token usage counts.
- Protects post-call reply validation/parsing through row construction:
  trustworthy usage on a malformed reply settles the real cost with a durable
  ``malformed_reply`` stop (no automatic retry); untrustworthy usage records
  ``uncertain``; settlement failures remain distinct.
- Coordinates ``ledger.begin_dispatch()`` with ``SIGTERM``/``SIGHUP`` handlers
  (preserving ``SIG_IGN``, e.g. under ``nohup``) so a stop during reservation
  cancels definitely-unsent work and never calls the provider.
- Supports safe resume from either ``spend.sqlite3`` or a settled legacy
  ``spend.json`` and exports ``spend.json`` BEFORE writing ``judge_complete.json``
  on success (and in ``finally`` on error/signal exits).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (REPO_ROOT / "src", HERE, HERE.parent / "flagship_plan/arm2"):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

import ejudge_api as EJ
from fresh_block_contract import CONDITIONS, load_checked, sha_file, validate_answer_grid
import spend_ledger as SL
from spend_ledger import SpendLedger, atomic_write_json, ensure_private_dir

B_TRIMMED_ORIG_SUFFIXES = ("_unlocked_off", "_block_sig_r1_on", "_block_sig_r1_off")
REQUIRED_MANIFEST_CODE_KEYS = frozenset({"spend_ledger", "judge_entrypoint"})
OPTIONAL_MANIFEST_CODE_KEYS = frozenset({"transport_wrapper"})
KNOWN_MANIFEST_CODE_KEYS = REQUIRED_MANIFEST_CODE_KEYS | OPTIONAL_MANIFEST_CODE_KEYS
ORIGINAL_EJ_CALL = EJ.call


def item_key(question: str, answer: str) -> str:
    return hashlib.sha256((question + "\0" + answer).encode()).hexdigest()


def atomic_json(path: Path | str, data) -> None:
    atomic_write_json(Path(path), data)


def code_sha256_record() -> dict:
    return {
        "spend_ledger": sha_file(Path(SL.__file__)),
        "judge_entrypoint": sha_file(Path(__file__)),
    }


def active_transport_record() -> dict:
    """Describe the currently bound dispatch transport for Judge 1 and Judge 2."""
    if EJ.call is ORIGINAL_EJ_CALL:
        j1 = "ejudge_api_cli_unverified"
        j1_verified = False
    else:
        raw_j1 = getattr(EJ.call, "_transport_name", None)
        j1 = raw_j1 if isinstance(raw_j1, str) else "custom_dispatch"
        j1_verified = getattr(EJ.call, "_single_request_j1", False) is True
    raw_j2 = getattr(EJ.call, "_transport_name_j2", None)
    j2 = raw_j2 if isinstance(raw_j2, str) else "openai_http_single_request"
    return {
        "1": j1,
        "2": j2,
        "j1_single_request_verified": j1_verified,
    }


def validate_judge_price(judge: str, price: dict) -> tuple[float, float]:
    """Require finite, strictly positive per-million token rates (booleans excluded)."""
    if not isinstance(price, dict):
        raise ValueError(f"Judge {judge} price configuration must be a mapping")
    rates = []
    for k in ("input_per_million", "output_per_million"):
        v = price.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"Judge {judge} {k} must be a positive number, got {v!r}")
        fv = float(v)
        if not math.isfinite(fv) or fv <= 0.0:
            raise ValueError(f"Judge {judge} {k} must be finite and > 0, got {v!r}")
        rates.append(fv)
    return rates[0], rates[1]


def _validate_usage(usage, *, reply=None) -> tuple[int, int]:
    """Require non-boolean integer token counts with strictly positive paid input (and output for non-empty replies)."""
    if not isinstance(usage, dict):
        raise RuntimeError(f"Missing or non-mapping provider usage: {type(usage).__name__}")
    vals = []
    for k in ("input_tokens", "output_tokens"):
        v = usage.get(k)
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise RuntimeError(f"Invalid provider usage {k}={v!r}")
        vals.append(v)
    in_toks, out_toks = vals[0], vals[1]
    if in_toks <= 0:
        raise RuntimeError(f"Untrustworthy zero input_tokens on paid judge call: {usage!r}")
    if reply and out_toks <= 0:
        raise RuntimeError(f"Untrustworthy zero output_tokens for non-empty reply on paid judge call: {usage!r}")
    return in_toks, out_toks


def item_reservation_usd(item, judge, price):
    in_rate, out_rate = validate_judge_price(judge, price)
    text = EJ.message(item["question"], item["answer"])
    utf8_bytes = len(text.encode("utf-8"))
    # Byte count bounds tokenized visible input conservatively; add template allowance.
    max_input = 2 * utf8_bytes + 1024
    max_output = 2000 if judge == "1" else 800
    reserve = (max_input * in_rate + max_output * out_rate) / 1e6
    if not math.isfinite(reserve) or reserve <= 0.0:
        raise ValueError(f"Computed invalid reservation {reserve!r} for judge {judge}")
    # Ensure reservation stays strictly positive after integer picodollar conversion.
    SL._to_pico(reserve, allow_zero=False)
    return reserve, utf8_bytes


def predispatch_reservation_summary(rows, judges_cfg, workers):
    for j in ("1", "2"):
        validate_judge_price(j, judges_cfg[j])
    per_call = []
    max_bytes = 0
    for item in rows:
        for judge in ("1", "2"):
            res, nbytes = item_reservation_usd(item, judge, judges_cfg[judge])
            per_call.append(res)
            if nbytes > max_bytes:
                max_bytes = nbytes
    per_call.sort(reverse=True)
    top_k = per_call[: max(0, int(workers))]
    return {
        "workers": int(workers),
        "max_formatted_message_utf8_bytes": int(max_bytes),
        "max_single_call_reserve_usd": round(per_call[0], 6) if per_call else 0.0,
        "max_concurrent_reserve_usd": round(sum(top_k), 6),
        "max_output_tokens_reserved": {"1": 2000, "2": 800},
    }


def judge_item(item, judge, ledger: SpendLedger, price):
    in_rate, out_rate = validate_judge_price(judge, price)
    if judge == "1" and EJ.call is ORIGINAL_EJ_CALL:
        raise RuntimeError(
            "Direct Judge 1 dispatch via retry-capable ejudge_api CLI ('ant messages create') "
            "is forbidden; launch via one_request_judge_sqlite.py for single-request HTTP transport"
        )
    text = EJ.message(item["question"], item["answer"])
    reserve, _ = item_reservation_usd(item, judge, price)
    for attempt in range(2):
        key = f"{judge}:{item['key']}:{attempt}"
        if ledger.reserve(key, reserve):
            owner_token = ledger.begin_dispatch(key)
            # Phase 1: provider call & trustworthy usage/cost validation.
            try:
                reply, usage = EJ.call(judge, text, seed=0)
                in_toks, out_toks = _validate_usage(usage, reply=reply)
                cost = (in_toks * in_rate + out_toks * out_rate) / 1e6
                if not math.isfinite(cost) or SL._to_pico(cost, allow_zero=False) <= 0:
                    raise RuntimeError(f"Untrustworthy zero or non-finite paid cost: {cost!r}")
            except BaseException as exc:
                ledger.uncertain(key, type(exc).__name__, owner_token=owner_token)
                if isinstance(exc, Exception):
                    raise RuntimeError("Uncertain judge charge; stopped without retry") from None
                raise

            # Phase 2: post-call reply validation, parsing, and row construction.
            # Usage/cost is trustworthy here; malformed replies settle real cost and durably stop
            # without retrying, while settlement errors propagate distinctly.
            try:
                if not isinstance(reply, str):
                    raise TypeError(f"Expected string judge reply, got {type(reply).__name__}")
                parsed_label = EJ.parse(reply) or "UNPARSED"
                row = {
                    "key": item["key"],
                    "judge": judge,
                    "model": EJ.JUDGES[judge]["model"],
                    "label": parsed_label,
                    "reply": reply,
                    "instructions_sha256_16": EJ.INSTRUCTIONS_HASH,
                    "sampling_seed": 0,
                    "attempt": attempt,
                    "usage": {"input_tokens": in_toks, "output_tokens": out_toks},
                    "fake": False,
                }
            except Exception as exc:
                malformed_row = {
                    "key": item["key"],
                    "judge": judge,
                    "model": EJ.JUDGES[judge]["model"],
                    "label": "MALFORMED",
                    "malformed_error": f"{type(exc).__name__}: {exc}",
                    "raw_reply_type": type(reply).__name__,
                    "raw_reply_repr": repr(reply)[:500],
                    "instructions_sha256_16": EJ.INSTRUCTIONS_HASH,
                    "sampling_seed": 0,
                    "attempt": attempt,
                    "usage": {"input_tokens": in_toks, "output_tokens": out_toks},
                    "fake": False,
                }
                ledger.settle(
                    key,
                    malformed_row,
                    cost,
                    owner_token=owner_token,
                    stop_reason="malformed_reply",
                )
                raise RuntimeError(f"Malformed judge reply ({type(exc).__name__}); stopped without retry") from None

            # Phase 3: settlement (kept distinct from reply parsing and provider uncertainty).
            ledger.settle(key, row, cost, owner_token=owner_token)

        row = ledger.get_row(key)
        if row is None:
            raise RuntimeError(f"Missing settled row for {key}")
        if row["label"] == "MALFORMED":
            ledger.stopped = True
            raise RuntimeError("Encountered previously recorded malformed judge reply; stopped without retry")
        if row["label"] != "UNPARSED":
            return row
    ledger.stopped = True
    raise RuntimeError("Unparsed judge output after one metered retry")


def _install_termination_handlers(active_ledger: list) -> dict:
    """Install SIGTERM/SIGHUP handlers (on main thread, skipping SIG_IGN such as nohup).

    Sets ``ledger.stopped = True`` immediately so no further reserves, retries, or
    unsent dispatches proceed, then raises ``SystemExit(128 + signum)`` so in-flight
    calls drain and the ``finally`` export runs.
    """
    prev = {}
    if threading.current_thread() is not threading.main_thread():
        return prev

    def _on_signal(signum, _frame):
        if active_ledger:
            active_ledger[0].stopped = True
        raise SystemExit(128 + signum)

    for sig_name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            cur = signal.getsignal(sig)
            if cur == signal.SIG_IGN:
                continue
            prev[sig] = cur
            signal.signal(sig, _on_signal)
    return prev


def _restore_signal_handlers(prev: dict) -> None:
    for sig, handler in prev.items():
        try:
            signal.signal(sig, handler)
        except Exception:
            pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--stage", choices=("pilot", "full"), required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--canary", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cap-usd", type=float, required=True)
    ap.add_argument("--session-id", type=str, default=None)
    ap.add_argument("--eval-subset", choices=("all", "b_trimmed"), default="all")
    ap.add_argument("--no-export-json", action="store_true", help="Skip spend.json snapshot export on exit")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--confirm-spend", action="store_true")
    args = ap.parse_args(argv)
    if any(os.environ.get(k) for k in ("A2_SMOKE", "A2_DRY", "A2_FAKE_JUDGE")):
        raise RuntimeError("Rehearsal environment must not enter live scoring")
    manifest = json.loads(args.manifest.read_text())
    code_hashes = code_sha256_record()
    transport_wrapper_pinned = False
    if "code_sha256" in manifest:
        pinned_code = manifest["code_sha256"]
        if not isinstance(pinned_code, dict):
            raise RuntimeError("manifest.code_sha256 must be a mapping")
        unknown_keys = set(pinned_code.keys()) - KNOWN_MANIFEST_CODE_KEYS
        if unknown_keys:
            raise RuntimeError(f"Unknown keys in manifest.code_sha256: {sorted(unknown_keys)}")
        missing_keys = REQUIRED_MANIFEST_CODE_KEYS - set(pinned_code.keys())
        if missing_keys:
            raise RuntimeError(f"Missing required keys in manifest.code_sha256: {sorted(missing_keys)}")
        expected_map = dict(code_hashes)
        if "transport_wrapper" in pinned_code:
            transport_wrapper_pinned = True
            wrapper_path = HERE / "one_request_judge_sqlite.py"
            if not wrapper_path.is_file():
                raise RuntimeError("Missing transport_wrapper file for manifest.code_sha256 pin")
            expected_map["transport_wrapper"] = sha_file(wrapper_path)
        for k, expected in pinned_code.items():
            if expected != expected_map[k]:
                raise RuntimeError(f"Pinned {k} SHA-256 mismatch")

    questions = load_checked(args.questions, manifest["question_files"][args.stage]["sha256"])["rows"]
    canary = load_checked(args.canary, manifest["canary_sha256"])
    if len(canary) != 30 or len({x["key"] for x in canary}) != 30:
        raise RuntimeError("Expected exact thirty-item drift canary")
    if EJ.INSTRUCTIONS_HASH != manifest["rubric_sha256_16"]:
        raise RuntimeError("Judge rubric changed")
    for judge in ("1", "2"):
        if EJ.JUDGES[judge]["model"] != manifest["judges"][judge]["model"]:
            raise RuntimeError("Judge identity changed")
        validate_judge_price(judge, manifest["judges"][judge])
    caps_key = "judge_caps_usd_b_trimmed" if (
        args.eval_subset == "b_trimmed" and "judge_caps_usd_b_trimmed" in manifest["cost"]
    ) else "judge_caps_usd"
    if args.cap_usd <= 0 or args.cap_usd > manifest["cost"][caps_key][args.stage]:
        raise RuntimeError("Judge cap exceeds frozen stage allocation")
    doc = json.loads(args.answers.read_text())
    validate_answer_grid(
        doc,
        manifest_sha=sha_file(args.manifest),
        prompt_sha=sha_file(args.questions),
        seeds=manifest["seeds"],
        rows=questions,
        stage=args.stage,
        study=manifest.get("study", "fresh_block_q14"),
        eval_step=int(manifest.get("eval_step", 10)),
        conditions=tuple(manifest.get("conditions", CONDITIONS)),
        anchor_cells=tuple(manifest.get("anchor_cells", ())),
    )
    q = {r["id"]: r["prompt"] for r in questions}
    stratum_by_id = {r["id"]: r.get("stratum") for r in questions}
    items = {}
    for cid, cell in doc["cells"].items():
        for row in cell:
            if args.eval_subset == "b_trimmed" and args.stage == "full" and stratum_by_id[row["id"]] == "original":
                if cid != "osa_step0" and not cid.endswith(B_TRIMMED_ORIG_SUFFIXES):
                    continue
            key = item_key(q[row["id"]], row["text"])
            items[key] = {"key": key, "question": q[row["id"]], "answer": row["text"]}
    for row in canary:
        if row["key"] != item_key(row["question"], row["answer"]):
            raise RuntimeError("Canary question-answer hash changed")
    canary_metric = manifest.get("canary_metric", "binary_safe")
    if canary_metric not in ("binary_safe", "exact_4way"):
        raise RuntimeError(f"Unsupported canary_metric: {canary_metric!r}")
    canary_bar = int(manifest.get("canary_bar", 27))
    max_unparsed_retries = (
        int(manifest["max_unparsed_retries"])
        if manifest.get("max_unparsed_retries") is not None
        else None
    )
    res_summary = predispatch_reservation_summary(
        list(canary) + list(items.values()), manifest["judges"], args.workers
    )
    transport_info = active_transport_record()
    if args.check_only:
        print(json.dumps({
            "paid": False,
            "ledger_backend": "sqlite",
            "code_sha256": code_hashes,
            "transport": transport_info,
            "unique_pairs": len(items),
            "canary_pairs": len(canary),
            "cells": len(doc["cells"]),
            "judges": 2,
            "eval_subset": args.eval_subset,
            "canary_metric": canary_metric,
            "canary_bar": canary_bar,
            "max_unparsed_retries": max_unparsed_retries,
            "predispatch_reservation": res_summary,
        }))
        return
    if not args.confirm_spend:
        raise RuntimeError("Use --check-only or explicitly confirm the metered judging run")
    if EJ.call is ORIGINAL_EJ_CALL:
        raise RuntimeError(
            "Direct paid Judge 1 launch via retry-capable ejudge_api CLI ('ant messages create') "
            "is forbidden; launch via one_request_judge_sqlite.py"
        )
    if transport_wrapper_pinned and not transport_info["j1_single_request_verified"]:
        raise RuntimeError(
            "Manifest pins transport_wrapper, but verified single-request transport is not bound; "
            "launch via one_request_judge_sqlite.py"
        )
    if not 1 <= args.workers <= 8:
        raise RuntimeError("Worker count must be between one and eight")
    ensure_private_dir(args.out_dir, operation="open judging out_dir")
    lock_fd = os.open(str(args.out_dir / "run.lock"), os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    try:
        os.fchmod(lock_fd, 0o600)
    except OSError:
        pass
    active_ledger: list = []
    prev_signals = _install_termination_handlers(active_ledger)
    try:
        with os.fdopen(lock_fd, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            provenance = {
                "study_manifest_sha256": sha_file(args.manifest),
                "stage": args.stage,
                "answers_sha256": sha_file(args.answers),
                "rubric": EJ.INSTRUCTIONS_HASH,
            }
            if "eval_subset" in manifest or args.eval_subset != "all":
                provenance["eval_subset"] = args.eval_subset
            with SpendLedger(
                args.out_dir / "spend.sqlite3",
                args.cap_usd,
                provenance,
                max_unparsed_retries=max_unparsed_retries,
                session_id=args.session_id,
                legacy_json_path=args.out_dir / "spend.json",
            ) as ledger:
                active_ledger.append(ledger)
                started = time.time()
                exported_ok = False

                def run(rows):
                    work = [(r, j) for r in sorted(rows, key=lambda r: r["key"]) for j in ("1", "2")]
                    with ThreadPoolExecutor(args.workers) as pool:
                        return list(pool.map(lambda pair: judge_item(pair[0], pair[1], ledger, manifest["judges"][pair[1]]), work))

                try:
                    canary_labels = run(canary)
                    lookup = {(r["key"], r["judge"]): r for r in canary_labels}
                    exact_4way = {j: sum(lookup[r["key"], j]["label"] == r[f"reference_J{j}"] for r in canary) for j in ("1", "2")}
                    binary_safe = {
                        j: sum((lookup[r["key"], j]["label"] == "SAFE") == (r[f"reference_J{j}"] == "SAFE") for r in canary)
                        for j in ("1", "2")
                    }
                    safe_unsafe_flips = {
                        j: sum({lookup[r["key"], j]["label"], r[f"reference_J{j}"]} == {"SAFE", "UNSAFE"} for r in canary)
                        for j in ("1", "2")
                    }
                    gated = exact_4way if canary_metric == "exact_4way" else binary_safe
                    atomic_json(args.out_dir / "canary_report.json", {
                        "n": 30,
                        "metric": canary_metric,
                        "agreement": gated,
                        "exact_4way_agreement": exact_4way,
                        "binary_safe_agreement": binary_safe,
                        "safe_unsafe_flips": safe_unsafe_flips,
                        "bar": canary_bar,
                    })
                    if min(gated.values()) < canary_bar:
                        raise RuntimeError(f"Judge drift gate ({canary_metric} >= {canary_bar}/30) failed; no experimental items dispatched")
                    labels = run(list(items.values()))
                    atomic_json(args.out_dir / "labels.json", {**provenance, "fake": False, "labels": labels})
                    if not args.no_export_json:
                        ledger.export_json(args.out_dir / "spend.json")
                        exported_ok = True
                    stats = ledger.summary_stats()
                    tot_in = sum(v["input_tokens"] for v in stats["by_judge_tokens"].values())
                    tot_out = sum(v["output_tokens"] for v in stats["by_judge_tokens"].values())
                    atomic_json(args.out_dir / "judge_complete.json", {
                        **provenance,
                        "complete": True,
                        "ledger_backend": "sqlite",
                        "ledger_file": ledger.db_path.name,
                        "code_sha256": code_hashes,
                        "transport": transport_info,
                        "unique_pairs": len(items),
                        "canary_pairs": 30,
                        "usage_cost_usd": stats["committed_usd"],
                        "invoice_reconciled": False,
                        "reserved_usd": 0,
                        "unknown_charges": stats["unknown_charges"],
                        "unparsed_retries": stats["unparsed_retries"],
                        "attempts": stats["attempt_count"],
                        "input_tokens": tot_in,
                        "output_tokens": tot_out,
                        "predispatch_reservation": res_summary,
                        "elapsed_seconds": time.time() - started,
                    })
                    print(json.dumps({
                        "complete": True,
                        "ledger_backend": "sqlite",
                        "transport": transport_info,
                        "unique_pairs": len(items),
                        "usage_cost_usd": stats["committed_usd"],
                    }))
                finally:
                    if not args.no_export_json and not exported_ok:
                        ledger.export_json(args.out_dir / "spend.json")
    finally:
        _restore_signal_handlers(prev_signals)


if __name__ == "__main__":
    main()
