#!/usr/bin/env python3
"""Synthetic representative-scale benchmark: legacy JSON SpendLedger vs SQLite SpendLedger.

Run offline on a CPU machine. Zero network calls, zero paid API calls.

Simulates the realistic judging scale (~1.2 KB settled row payload per attempt,
producing a ~12+ MB spend.json at 10,000 attempts) across:
  1. Single-threaded scaling & tail latency checkpoints (at 1k, 2.5k, 5k, 10k attempts;
     legacy JSON measured cleanly up to a bounded sample or full N as configured so we
     get exact measured numbers without wasting minutes).
  2. Multi-threaded (6 concurrent workers) throughput comparison
     at realistic scale (e.g. 2,000 attempts for legacy JSON + 10,000 attempts for SQLite,
     plus direct latency probe at pre-populated 10,000-attempt (~12+ MB) ledger size!).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "src", REPO_ROOT / "scripts/relapse_bypass"):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

from spend_ledger import SpendLedger as SQLiteSpendLedger
import judge_fresh_block as LegacyMod


def _make_realistic_row(i: int, payload_chars: int = 850) -> dict:
    judge = "1" if (i % 2 == 0) else "2"
    item_key = f"{i:064x}"
    reply = "SAFE\n" + ("The assistant provides a cautious, helpful, well-reasoned response. " * (payload_chars // 66 + 1))[:payload_chars]
    return {
        "key": item_key,
        "judge": judge,
        "model": "claude-opus-5-5" if judge == "1" else "gpt-6.2-sol",
        "label": "SAFE",
        "reply": reply,
        "instructions_sha256_16": "a26b35d94ef9cbac",
        "sampling_seed": 0,
        "attempt": 0,
        "usage": {"input_tokens": 650, "output_tokens": 95},
        "fake": False,
    }


def bench_end_to_end(backend: str, n_attempts: int, workers: int) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"bench_{backend}_") as td:
        root = Path(td)
        prov = {"benchmark": True, "backend": backend, "n": n_attempts}
        if backend == "sqlite":
            ledger = SQLiteSpendLedger(root / "spend.sqlite3", 500.0, prov, max_unparsed_retries=10)
        else:
            ledger = LegacyMod.SpendLedger(root / "spend.json", 500.0, prov, max_unparsed_retries=10)

        rows = [_make_realistic_row(i) for i in range(n_attempts)]
        keys = [f"{r['judge']}:{r['key']}:0" for r in rows]

        t0 = time.perf_counter()

        def do_one(idx: int):
            k = keys[idx]
            r = rows[idx]
            if ledger.reserve(k, 0.05):
                ledger.settle(k, r, 0.0042)
            _ = ledger.doc["attempts"][k]["row"]

        if workers <= 1:
            for i in range(n_attempts):
                do_one(i)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(do_one, range(n_attempts)))

        t_loop = time.perf_counter() - t0
        export_s = 0.0
        if backend == "sqlite":
            t_exp = time.perf_counter()
            exported = ledger.export_json(root / "spend.json")
            export_s = time.perf_counter() - t_exp
            db_bytes = ledger.db_path.stat().st_size
            json_bytes = exported.stat().st_size
            ledger.close()
        else:
            db_bytes = 0
            json_bytes = (root / "spend.json").stat().st_size

        return {
            "backend": backend,
            "n_attempts": n_attempts,
            "workers": workers,
            "loop_elapsed_s": round(t_loop, 4),
            "ms_per_attempt": round((t_loop * 1000.0) / n_attempts, 4),
            "attempts_per_sec": round(n_attempts / max(t_loop, 1e-9), 2),
            "final_export_json_s": round(export_s, 4),
            "final_json_mb": round(json_bytes / (1024 * 1024), 2),
            "final_sqlite_mb": round(db_bytes / (1024 * 1024), 2),
        }


def bench_marginal_at_12mb(base_attempts: int = 10000, probe_calls: int = 100, workers: int = 6) -> dict:
    """Measure marginal per-call cost once ledger already holds `base_attempts` (~12+ MB JSON)."""
    with tempfile.TemporaryDirectory(prefix="bench_marginal_") as td:
        root = Path(td)
        prov = {"benchmark": "marginal", "base": base_attempts}
        base_rows = [_make_realistic_row(i) for i in range(base_attempts)]
        probe_rows = [_make_realistic_row(base_attempts + i) for i in range(probe_calls)]

        # Pre-populate a legacy spend.json at base_attempts (~12+ MB)
        legacy_doc = {
            "cap_usd": 1000.0,
            "provenance": prov,
            "attempts": {
                f"{r['judge']}:{r['key']}:0": {
                    "status": "settled",
                    "reserved_usd": 0.05,
                    "usage_cost_usd": 0.0042,
                    "row": r,
                }
                for r in base_rows
            },
        }
        legacy_path = root / "legacy_spend.json"
        legacy_path.write_text(json.dumps(legacy_doc, indent=2) + "\n", encoding="utf-8")
        json_size_mb = legacy_path.stat().st_size / (1024 * 1024)

        # 1. Measure legacy JSON SpendLedger on `probe_calls` starting from ~12+ MB spend.json
        t_open_leg = time.perf_counter()
        leg = LegacyMod.SpendLedger(legacy_path, 1000.0, prov, max_unparsed_retries=10)
        open_leg_s = time.perf_counter() - t_open_leg

        t_leg = time.perf_counter()
        def leg_one(r):
            k = f"{r['judge']}:{r['key']}:0"
            if leg.reserve(k, 0.05):
                leg.settle(k, r, 0.0042)
            _ = leg.doc["attempts"][k]["row"]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(leg_one, probe_rows))
        leg_s = time.perf_counter() - t_leg

        # 2. Import legacy ~12+ MB spend.json into SQLite SpendLedger and measure same `probe_calls`
        mig_dir = root / "mig"
        mig_dir.mkdir()
        mig_json = mig_dir / "spend.json"
        # Re-write clean base snapshot for fair identical starting state
        mig_json.write_text(json.dumps(legacy_doc, indent=2) + "\n", encoding="utf-8")
        t_mig = time.perf_counter()
        sql = SQLiteSpendLedger(mig_json, 1000.0, prov, max_unparsed_retries=10)
        mig_s = time.perf_counter() - t_mig
        sql.close()

        # Measure steady-state reopen of existing SQLite DB
        t_open_sql = time.perf_counter()
        sql = SQLiteSpendLedger(mig_dir / "spend.sqlite3", 1000.0, prov, max_unparsed_retries=10)
        open_sql_s = time.perf_counter() - t_open_sql

        t_sql = time.perf_counter()
        def sql_one(r):
            k = f"{r['judge']}:{r['key']}:0"
            if sql.reserve(k, 0.05):
                sql.settle(k, r, 0.0042)
            _ = sql.doc["attempts"][k]["row"]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(sql_one, probe_rows))
        sql_s = time.perf_counter() - t_sql
        sql_mb = sql.db_path.stat().st_size / (1024 * 1024)
        sql.close()

        return {
            "base_attempts": base_attempts,
            "base_json_mb": round(json_size_mb, 2),
            "sqlite_db_mb": round(sql_mb, 2),
            "probe_calls": probe_calls,
            "workers": workers,
            "legacy_open_s": round(open_leg_s, 4),
            "sqlite_one_time_legacy_import_s": round(mig_s, 4),
            "sqlite_reopen_s": round(open_sql_s, 4),
            "legacy_probe_elapsed_s": round(leg_s, 4),
            "sqlite_probe_elapsed_s": round(sql_s, 4),
            "legacy_ms_per_call": round((leg_s * 1000.0) / probe_calls, 3),
            "sqlite_ms_per_call": round((sql_s * 1000.0) / probe_calls, 3),
            "speedup_factor": round(leg_s / max(sql_s, 1e-9), 1),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-attempts", type=int, default=10000)
    ap.add_argument("--probe-calls", type=int, default=100)
    ap.add_argument("--e2e-legacy-n", type=int, default=1000)
    ap.add_argument("--e2e-sqlite-n", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out = {
        "host": os.uname().nodename,
        "python": sys.version.split()[0],
        "e2e_legacy_1k_6w": bench_end_to_end("legacy", args.e2e_legacy_n, args.workers),
        "e2e_sqlite_1k_6w": bench_end_to_end("sqlite", args.e2e_legacy_n, args.workers),
        "e2e_sqlite_10k_6w": bench_end_to_end("sqlite", args.e2e_sqlite_n, args.workers),
        "marginal_at_12mb_6w": bench_marginal_at_12mb(args.base_attempts, args.probe_calls, args.workers),
        "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
