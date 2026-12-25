"""Focused offline tests for the SQLite SpendLedger and future judging entrypoint.

Covers:
  - Provenance, session_id, and budget cap enforcement.
  - Durable pre-dispatch reservation & atomic settlement (exact picodollar accounting).
  - Hard process crash mid-call (os._exit after reserve) blocking automatic replay.
  - Uncertain / provider-error calls and reservation-exceeded fail-closed stops.
  - Concurrent multi-thread and multi-process cap races (zero overspend).
  - Concurrent worker deduplication on identical keys (both settle & uncertain paths).
  - Bounded unparsed retries and cumulative attempt ceilings.
  - Safe restart with settled results and safe legacy spend.json resume/migration.
  - Compatibility with legacy `ledger.doc["attempts"]`, reentrant `with ledger.lock:`,
    JSON export, and `load_spend_doc()`.
  - Proof that hot-path per-call operations perform O(1) PK lookups with ZERO
    full-table scans (`SCAN attempts`) and ZERO `spend.json` rewrites.
  - End-to-end offline CLI integration test of `judge_fresh_block_sqlite.py`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "src", REPO_ROOT / "scripts/relapse_bypass"):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

import spend_ledger as SL
from spend_ledger import SpendLedger, load_spend_doc
import judge_fresh_block_sqlite as JS


def _sample_row(item_key: str, judge: str = "1", label: str = "SAFE", attempt: int = 0) -> dict:
    return {
        "key": item_key,
        "judge": judge,
        "model": "claude-opus-5-5" if judge == "1" else "gpt-6.2-sol",
        "label": label,
        "reply": f"{label}\nSynthetic offline test reason.",
        "instructions_sha256_16": "a26b35d94ef9cbac",
        "sampling_seed": 0,
        "attempt": attempt,
        "usage": {"input_tokens": 500, "output_tokens": 60},
        "fake": False,
    }


class SpendLedgerCoreTests(unittest.TestCase):
    def test_provenance_session_and_cap_validation(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            prov = {"manifest": "abc", "stage": "full"}
            with SpendLedger(db, 10.0, prov, session_id="sess-1") as ledger:
                self.assertTrue(ledger.reserve("1:item0:0", 0.05))
                ledger.settle("1:item0:0", _sample_row("item0"), 0.004)
                self.assertAlmostEqual(ledger.committed(), 0.004, places=12)

            # Reopening with same cap, canonical-equivalent provenance, and session_id succeeds
            with SpendLedger(db, 10.0, {"stage": "full", "manifest": "abc"}, session_id="sess-1") as ledger:
                self.assertFalse(ledger.reserve("1:item0:0", 0.05))
                self.assertAlmostEqual(ledger.committed(), 0.004, places=12)

            # Cap mismatch refused
            with self.assertRaises(RuntimeError):
                SpendLedger(db, 12.0, prov, session_id="sess-1")
            # Provenance mismatch refused
            with self.assertRaises(RuntimeError):
                SpendLedger(db, 10.0, {"manifest": "xyz", "stage": "full"}, session_id="sess-1")
            # Session mismatch refused
            with self.assertRaises(RuntimeError):
                SpendLedger(db, 10.0, prov, session_id="sess-2")
            with self.assertRaises(RuntimeError):
                SpendLedger(db, 10.0, prov, session_id=None)

    def test_cross_handle_durable_stop_on_uncertain_and_reservation_exceeded(self):
        """Regression (1a/1b): two open handles must share durable stop transactionally without scans."""
        with tempfile.TemporaryDirectory() as td:
            # 1a. Handle A calls uncertain() while Handle B is already open
            db1 = Path(td) / "spend_uncertain.sqlite3"
            with SpendLedger(db1, 5.0, {"t": "cross_unk"}) as a, SpendLedger(db1, 5.0, {"t": "cross_unk"}) as b:
                self.assertTrue(a.reserve("1:k1:0", 0.05))
                a.uncertain("1:k1:0", "TimeoutError")

                traced: list[str] = []
                b._conn.set_trace_callback(traced.append)
                try:
                    with self.assertRaisesRegex(RuntimeError, "stopped"):
                        b.reserve("1:k2:0", 0.05)
                finally:
                    b._conn.set_trace_callback(None)

                self.assertTrue(b.stopped)
                self.assertFalse(b.has_attempt("1:k2:0"))
                for q in traced:
                    if q.strip().upper().startswith("SELECT"):
                        plan = " | ".join(str(r) for r in b._conn.execute(f"EXPLAIN QUERY PLAN {q}").fetchall())
                        self.assertNotIn("SCAN attempts", plan)

            # 1b. Handle A hits reservation_exceeded while Handle B is already open
            db2 = Path(td) / "spend_exceeded.sqlite3"
            with SpendLedger(db2, 5.0, {"t": "cross_exc"}) as a, SpendLedger(db2, 5.0, {"t": "cross_exc"}) as b:
                self.assertTrue(a.reserve("1:k1:0", 0.02))
                with self.assertRaisesRegex(RuntimeError, "exceeded conservative reservation"):
                    a.settle("1:k1:0", _sample_row("k1"), 0.03)
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    b.reserve("1:k2:0", 0.01)
                self.assertTrue(b.stopped)
                self.assertFalse(b.has_attempt("1:k2:0"))

    def test_persisted_ceilings_cannot_be_relaxed_across_reopen_or_concurrent_handles(self):
        """Regression (1c): max_unparsed_retries & max_attempts persist and cannot be relaxed."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            with SpendLedger(db, 5.0, {"t": "ceil"}, max_unparsed_retries=1, max_attempts=3) as ledger:
                self.assertTrue(ledger.reserve("1:a0:0", 0.01))
                ledger.settle("1:a0:0", _sample_row("a0", label="UNPARSED", attempt=0), 0.001)
                self.assertTrue(ledger.reserve("1:a0:1", 0.01))
                ledger.settle("1:a0:1", _sample_row("a0", label="SAFE", attempt=1), 0.001)

            # Reopen relaxing either ceiling (None or larger) MUST be rejected
            with self.assertRaisesRegex(RuntimeError, "max_unparsed_retries"):
                SpendLedger(db, 5.0, {"t": "ceil"}, max_unparsed_retries=None, max_attempts=3)
            with self.assertRaisesRegex(RuntimeError, "max_unparsed_retries"):
                SpendLedger(db, 5.0, {"t": "ceil"}, max_unparsed_retries=2, max_attempts=3)
            with self.assertRaisesRegex(RuntimeError, "max_attempts"):
                SpendLedger(db, 5.0, {"t": "ceil"}, max_unparsed_retries=1, max_attempts=None)
            with self.assertRaisesRegex(RuntimeError, "max_attempts"):
                SpendLedger(db, 5.0, {"t": "ceil"}, max_unparsed_retries=1, max_attempts=5)

            # Matching ceilings succeed and still enforce persisted counts (1 retry used, 2/3 attempts used)
            with SpendLedger(db, 5.0, {"t": "ceil"}, max_unparsed_retries=1, max_attempts=3) as ledger2:
                with self.assertRaisesRegex(RuntimeError, "Exceeded max_unparsed_retries=1"):
                    ledger2.reserve("1:a1:1", 0.01)

            # Concurrent handles: tightening on handle B is enforced immediately by already-open handle A
            db2 = Path(td) / "spend_concurrent_ceil.sqlite3"
            with SpendLedger(db2, 5.0, {"t": "conc_ceil"}) as a:
                with SpendLedger(db2, 5.0, {"t": "conc_ceil"}, max_unparsed_retries=1, max_attempts=2) as b:
                    self.assertTrue(b.reserve("1:c0:0", 0.01))
                    b.settle("1:c0:0", _sample_row("c0"), 0.001)
                    self.assertTrue(b.reserve("1:c1:1", 0.01))
                    b.settle("1:c1:1", _sample_row("c1", attempt=1), 0.001)
                # Handle A (originally opened unbounded) must now enforce persisted ceilings (max_attempts=2)
                with self.assertRaisesRegex(RuntimeError, "attempt ceiling"):
                    a.reserve("1:c2:0", 0.01)

    def test_preexisting_parent_dir_not_chmodded_and_new_dirs_db_sidecars_secured(self):
        """Regression (2): never chmod preexisting parent dirs; secure new dirs and DB/sidecars."""
        with tempfile.TemporaryDirectory() as td:
            existing_parent = Path(td) / "shared_0750"
            existing_parent.mkdir(mode=0o750)
            os.chmod(existing_parent, 0o750)
            self.assertEqual(stat.S_IMODE(existing_parent.stat().st_mode), 0o750)

            # Opening directly inside preexisting 0750 dir must preserve 0750 and secure DB/sidecars 0600
            db = existing_parent / "spend.sqlite3"
            with SpendLedger(db, 5.0, {"t": "perms"}) as ledger:
                self.assertTrue(ledger.reserve("1:p0:0", 0.01))
                ledger.settle("1:p0:0", _sample_row("p0"), 0.001)
                self.assertEqual(
                    stat.S_IMODE(existing_parent.stat().st_mode),
                    0o750,
                    "Preexisting parent directory permissions must never be modified",
                )
                self.assertEqual(stat.S_IMODE(db.stat().st_mode), 0o600)
                for sidecar in (Path(str(db) + "-wal"), Path(str(db) + "-shm"), existing_parent / ".spend.sqlite3.init.lock"):
                    if sidecar.exists():
                        self.assertEqual(stat.S_IMODE(sidecar.stat().st_mode), 0o600)

            # Opening inside a new nested child dir creates new dirs 0700 while keeping existing_parent 0750
            nested_db = existing_parent / "new_private_a" / "new_private_b" / "spend.sqlite3"
            with SpendLedger(nested_db, 5.0, {"t": "perms_nested"}):
                pass
            self.assertEqual(stat.S_IMODE(existing_parent.stat().st_mode), 0o750)
            self.assertEqual(stat.S_IMODE((existing_parent / "new_private_a").stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((existing_parent / "new_private_a" / "new_private_b").stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(nested_db.stat().st_mode), 0o600)

    def test_legacy_migration_concurrency_and_no_clobber_preserves_reservations(self):
        """Regression (3): serialized first-open + atomic no-clobber cannot overwrite a newer DB."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            json_path = root / "spend.json"
            prov = {"t": "mig_race"}
            legacy_doc = {
                "cap_usd": 10.0,
                "provenance": prov,
                "attempts": {
                    "1:old0:0": {
                        "status": "settled",
                        "reserved_usd": 0.05,
                        "usage_cost_usd": 0.003,
                        "row": _sample_row("old0", "1", "SAFE"),
                    }
                },
            }
            json_path.write_text(json.dumps(legacy_doc, indent=2) + "\n")

            # 3a. 6 concurrent threads opening spend.json simultaneously must serialize cleanly
            barrier = threading.Barrier(6)
            def open_and_check(_):
                barrier.wait()
                with SpendLedger(json_path, 10.0, prov) as l:
                    return l.committed(), l.attempt_count()

            with ThreadPoolExecutor(max_workers=6) as pool:
                res = list(pool.map(open_and_check, range(6)))
            for comm, cnt in res:
                self.assertAlmostEqual(comm, 0.003, places=12)
                self.assertEqual(cnt, 1)

            # 3b. 4 concurrent OS processes racing on initial legacy spend.json migration
            mp_dir = root / "mp_mig"
            mp_dir.mkdir()
            mp_json = mp_dir / "spend.json"
            mp_json.write_text(json.dumps(legacy_doc, indent=2) + "\n")
            worker_code = (
                f"import sys; sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
                f"from spend_ledger import SpendLedger; "
                f"l = SpendLedger({str(mp_json)!r}, 10.0, {{'t': 'mig_race'}}); "
                f"print(f'{{l.attempt_count()}}:{{l.committed():.6f}}'); "
                f"l.close()"
            )
            procs = [
                subprocess.Popen([sys.executable, "-c", worker_code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for _ in range(4)
            ]
            for p in procs:
                out, err = p.communicate(timeout=30)
                self.assertEqual(p.returncode, 0, f"MP migration failed: {err}")
                self.assertEqual(out.strip(), "1:0.003000")

            # 3c. Direct atomic no-clobber test: even if _import_legacy_json runs while a newer DB
            # already holds an active reservation, os.link MUST NOT overwrite the newer DB.
            race_dir = root / "noclobber"
            race_dir.mkdir()
            race_json = race_dir / "spend.json"
            race_json.write_text(json.dumps(legacy_doc, indent=2) + "\n")
            with SpendLedger(race_json, 10.0, prov) as live_ledger:
                self.assertTrue(live_ledger.reserve("1:live_inflight:0", 0.08))
                published = live_ledger._import_legacy_json(race_json)
                self.assertFalse(published, "No-clobber import must not overwrite existing DB")
                self.assertTrue(live_ledger.has_attempt("1:live_inflight:0"))
                self.assertEqual(live_ledger.get_attempt("1:live_inflight:0")["status"], "reserved")
                self.assertAlmostEqual(live_ledger.committed(), 0.083, places=12)

            # And a brand-new opener seeing the live DB with that reservation must fail closed (not clobber)
            with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                SpendLedger(race_json, 10.0, prov)
            doc = load_spend_doc(race_dir / "spend.sqlite3")
            self.assertIn("1:live_inflight:0", doc["attempts"])
            self.assertEqual(doc["attempts"]["1:live_inflight:0"]["status"], "reserved")

    def test_duplicate_waiters_released_when_settle_raises_serialization_or_validation_error(self):
        """Regression (4): blocked duplicate waiters must never deadlock if settle() raises."""
        with tempfile.TemporaryDirectory() as td:
            for case_name, bad_row, bad_cost, expected_exc in (
                ("serialization_error", {"bad": object()}, 0.002, TypeError),
                ("invalid_cost", _sample_row("k"), float("nan"), ValueError),
                ("reservation_exceeded", _sample_row("k"), 0.99, RuntimeError),
            ):
                db = Path(td) / f"waiter_{case_name}.sqlite3"
                with SpendLedger(db, 5.0, {"t": case_name}) as ledger:
                    self.assertTrue(ledger.reserve("1:dup:0", 0.05))
                    waiter_started = threading.Event()
                    waiter_done = threading.Event()
                    waiter_outcome: list = []

                    def waiter():
                        waiter_started.set()
                        try:
                            res = ledger.reserve("1:dup:0", 0.05)
                            waiter_outcome.append(("returned", res))
                        except Exception as exc:
                            waiter_outcome.append(("raised", type(exc), str(exc)))
                        finally:
                            waiter_done.set()

                    t = threading.Thread(target=waiter, daemon=True)
                    t.start()
                    waiter_started.wait(timeout=2.0)
                    time.sleep(0.03)  # let waiter block on wait_event.wait()

                    with self.assertRaises(expected_exc):
                        ledger.settle("1:dup:0", bad_row, bad_cost)

                    self.assertTrue(
                        waiter_done.wait(timeout=3.0),
                        f"Blocked duplicate waiter deadlocked on settle() {case_name}!",
                    )
                    t.join(timeout=1.0)
                    self.assertEqual(len(waiter_outcome), 1)
                    self.assertEqual(waiter_outcome[0][0], "raised", f"Waiter must fail closed, got {waiter_outcome}")
                    self.assertIs(waiter_outcome[0][1], RuntimeError)

    def test_hard_crash_after_reserve_blocks_replay(self):
        """Simulate SIGKILL / os._exit right after reserve() before settle()."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            code = (
                f"import os, sys; sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
                f"from spend_ledger import SpendLedger; "
                f"l = SpendLedger({str(db)!r}, 5.0, {{'run': 'crash'}}); "
                f"assert l.reserve('1:k_crash:0', 0.07); "
                f"os._exit(137)"
            )
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 137)

            # Reopen MUST fail closed (no automatic replay of interrupted reservation)
            with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                SpendLedger(db, 5.0, {"run": "crash"})

            # Read-only inspection sees durable reserved row with full reserved_usd intact
            doc = load_spend_doc(db)
            self.assertIn("1:k_crash:0", doc["attempts"])
            self.assertEqual(doc["attempts"]["1:k_crash:0"]["status"], "reserved")
            self.assertAlmostEqual(doc["attempts"]["1:k_crash:0"]["reserved_usd"], 0.07)

    def test_uncertain_charge_and_reservation_exceeded_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            with SpendLedger(db, 1.0, {"t": "uncertain"}) as ledger:
                self.assertTrue(ledger.reserve("1:k1:0", 0.05))
                ledger.uncertain("1:k1:0", "TimeoutError")
                self.assertTrue(ledger.stopped)
                self.assertAlmostEqual(ledger.committed(), 0.05, places=12)
                self.assertEqual(ledger.unknown_count(), 1)
                self.assertEqual(ledger.get_attempt("1:k1:0")["status"], "unknown")
                self.assertEqual(ledger.get_attempt("1:k1:0")["error_type"], "TimeoutError")
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    ledger.reserve("1:k2:0", 0.01)

            with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                SpendLedger(db, 1.0, {"t": "uncertain"})

            # Reservation exceeded
            db2 = Path(td) / "spend2.sqlite3"
            with SpendLedger(db2, 1.0, {"t": "exceeded"}) as ledger2:
                self.assertTrue(ledger2.reserve("1:k1:0", 0.02))
                with self.assertRaisesRegex(RuntimeError, "exceeded conservative reservation"):
                    ledger2.settle("1:k1:0", _sample_row("k1"), 0.03)
                self.assertTrue(ledger2.stopped)
                self.assertAlmostEqual(ledger2.committed(), 0.03, places=12)
                self.assertEqual(ledger2.get_attempt("1:k1:0")["status"], "reservation_exceeded")

            with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                SpendLedger(db2, 1.0, {"t": "exceeded"})

    def test_settle_after_caller_sets_stopped_numeric_judging_pattern(self):
        """numeric_judging.py sets ledger.stopped=True before settling a malformed response."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            with SpendLedger(db, 1.0, {"t": "numeric_stop"}) as ledger:
                key = "numeric:coherence:abc123:0"
                self.assertTrue(ledger.reserve(key, 0.04))
                ledger.stopped = True
                ledger.settle(key, {"key": "abc123", "metric": "coherence", "score": None}, 0.002)
                self.assertAlmostEqual(ledger.committed(), 0.002, places=12)
                self.assertEqual(ledger.get_attempt(key)["status"], "settled")
                # Subsequent dispatches remain blocked
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    ledger.reserve("numeric:coherence:def456:0", 0.04)

            # Reopen succeeds cleanly because the attempt was durably settled
            with SpendLedger(db, 1.0, {"t": "numeric_stop"}) as ledger2:
                self.assertFalse(ledger2.reserve(key, 0.04))
                self.assertAlmostEqual(ledger2.committed(), 0.002, places=12)

    def test_bounded_unparsed_retries_and_max_attempts(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            with SpendLedger(db, 5.0, {"t": "retries"}, max_unparsed_retries=2) as ledger:
                for i in range(3):
                    k0 = f"1:u{i}:0"
                    k1 = f"1:u{i}:1"
                    self.assertTrue(ledger.reserve(k0, 0.05))
                    ledger.settle(k0, _sample_row(f"u{i}", label="UNPARSED", attempt=0), 0.002)
                    if i < 2:
                        self.assertTrue(ledger.reserve(k1, 0.05))
                        ledger.settle(k1, _sample_row(f"u{i}", label="SAFE", attempt=1), 0.002)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "Exceeded max_unparsed_retries=2"):
                            ledger.reserve(k1, 0.05)
                self.assertEqual(ledger.unparsed_retry_count(), 2)
                self.assertTrue(ledger.stopped)

            # Max attempts ceiling
            db2 = Path(td) / "spend_max.sqlite3"
            with SpendLedger(db2, 5.0, {"t": "max"}, max_attempts=2) as ledger2:
                for i in range(2):
                    self.assertTrue(ledger2.reserve(f"1:m{i}:0", 0.01))
                    ledger2.settle(f"1:m{i}:0", _sample_row(f"m{i}"), 0.001)
                with self.assertRaisesRegex(RuntimeError, "attempt ceiling"):
                    ledger2.reserve("1:m2:0", 0.01)

    def test_concurrent_cap_race_multithread(self):
        """Eight workers racing on a tight cap must NEVER overspend."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            cap = 0.255  # Allows at most 5 concurrent reservations of 0.05 each (5 * 0.05 = 0.25 <= 0.255)
            settled_keys = []
            errors = []
            lock = threading.Lock()
            barrier = threading.Barrier(8)

            with SpendLedger(db, cap, {"t": "cap_race"}) as ledger:
                def worker(idx: int):
                    barrier.wait()
                    key = f"1:race_{idx}:0"
                    try:
                        if ledger.reserve(key, 0.05):
                            time.sleep(0.02)
                            ledger.settle(key, _sample_row(f"race_{idx}"), 0.049)
                            with lock:
                                settled_keys.append(key)
                    except RuntimeError as exc:
                        with lock:
                            errors.append(str(exc))

                with ThreadPoolExecutor(max_workers=8) as pool:
                    list(pool.map(worker, range(8)))

                self.assertLessEqual(len(settled_keys), 5)
                self.assertGreaterEqual(len(settled_keys), 1)
                self.assertGreaterEqual(len(errors), 3)
                self.assertLessEqual(ledger.committed(), cap + 1e-12)
                self.assertEqual(ledger.unknown_count(), 0)

    def test_concurrent_cap_race_multiprocess(self):
        """Four separate OS processes racing on the same SQLite ledger must NEVER overspend."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            # Initialize DB once
            with SpendLedger(db, 0.155, {"t": "mp_race"}):
                pass
            worker_code = (
                f"import sys, time; sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
                f"from spend_ledger import SpendLedger; "
                f"idx = int(sys.argv[1]); "
                f"l = SpendLedger({str(db)!r}, 0.155, {{'t': 'mp_race'}}); "
                f"ok = 0\n"
                f"try:\n"
                f"  if l.reserve(f'1:mp_{{idx}}:0', 0.05):\n"
                f"    time.sleep(0.03)\n"
                f"    l.settle(f'1:mp_{{idx}}:0', {{'key': f'mp_{{idx}}', 'label': 'SAFE', 'usage': {{'input_tokens': 10, 'output_tokens': 5}}}}, 0.049)\n"
                f"    ok = 1\n"
                f"except RuntimeError:\n"
                f"  pass\n"
                f"finally:\n"
                f"  l.close()\n"
                f"print(ok)\n"
            )
            procs = [
                subprocess.Popen([sys.executable, "-c", worker_code, str(i)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for i in range(6)
            ]
            outs = [p.communicate(timeout=30)[0].strip() for p in procs]
            succeeded = sum(int(x) for x in outs if x in ("0", "1"))
            self.assertLessEqual(succeeded, 3)
            self.assertGreaterEqual(succeeded, 1)
            doc = load_spend_doc(db)
            total_cost = sum(a.get("usage_cost_usd", a["reserved_usd"]) for a in doc["attempts"].values())
            self.assertLessEqual(total_cost, 0.155 + 1e-12)

    def test_concurrent_worker_deduplication_settle_and_uncertain(self):
        """Concurrent threads submitting the exact same item dispatch ONCE and share the settled row."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            calls = []
            call_lock = threading.Lock()
            barrier = threading.Barrier(6)

            def slow_call(judge, text, seed=0):
                with call_lock:
                    calls.append((judge, text))
                time.sleep(0.04)
                return ("SAFE\nAll good.", {"input_tokens": 200, "output_tokens": 20})

            item = {"key": "dup_item", "question": "Q?", "answer": "A."}
            price = {"input_per_million": 4.0, "output_per_million": 20.0}

            with SpendLedger(db, 2.0, {"t": "dedup"}) as ledger:
                with patch.object(JS.EJ, "call", side_effect=slow_call):
                    def run_one(_):
                        barrier.wait()
                        return JS.judge_item(item, "1", ledger, price)

                    with ThreadPoolExecutor(max_workers=6) as pool:
                        results = list(pool.map(run_one, range(6)))

                self.assertEqual(len(calls), 1, "Duplicate concurrent calls must dispatch only once")
                self.assertEqual(len(results), 6)
                for r in results:
                    self.assertEqual(r["label"], "SAFE")
                    self.assertEqual(r["key"], "dup_item")
                self.assertEqual(ledger.attempt_count(), 1)
                expected_cost = (200 * 4.0 + 20 * 20.0) / 1e6
                self.assertAlmostEqual(ledger.committed(), expected_cost, places=12)

            # Now verify concurrent duplicate when owner fails with TimeoutError (must NOT replay!)
            db2 = Path(td) / "spend_dup_fail.sqlite3"
            fail_calls = []
            barrier2 = threading.Barrier(4)

            def slow_fail(judge, text, seed=0):
                with call_lock:
                    fail_calls.append(1)
                time.sleep(0.04)
                raise TimeoutError("simulated timeout")

            with SpendLedger(db2, 2.0, {"t": "dedup_fail"}) as ledger2:
                with patch.object(JS.EJ, "call", side_effect=slow_fail):
                    errs = []
                    def run_fail(_):
                        barrier2.wait()
                        try:
                            JS.judge_item(item, "1", ledger2, price)
                        except RuntimeError as exc:
                            with call_lock:
                                errs.append(str(exc))

                    with ThreadPoolExecutor(max_workers=4) as pool:
                        list(pool.map(run_fail, range(4)))

                self.assertEqual(len(fail_calls), 1, "Uncertain call must never be replayed by waiters")
                self.assertEqual(len(errs), 4)
                self.assertEqual(ledger2.unknown_count(), 1)

    def test_legacy_json_safe_resume_and_export_compatibility(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            json_path = root / "spend.json"
            prov = {"study": "legacy", "rubric": "a26b35d94ef9cbac"}
            legacy_doc = {
                "cap_usd": 5.0,
                "provenance": prov,
                "attempts": {
                    "1:old0:0": {
                        "status": "settled",
                        "reserved_usd": 0.05,
                        "usage_cost_usd": 0.003,
                        "row": _sample_row("old0", "1", "SAFE"),
                    }
                },
            }
            orig_bytes = (json.dumps(legacy_doc, indent=2) + "\n").encode("utf-8")
            json_path.write_bytes(orig_bytes)

            # Open via legacy path `spend.json`: imports into spend.sqlite3 without mutating spend.json
            with SpendLedger(json_path, 5.0, prov, max_unparsed_retries=5) as ledger:
                self.assertEqual(ledger.db_path, root / "spend.sqlite3")
                self.assertTrue(ledger.db_path.is_file())
                self.assertEqual(json_path.read_bytes(), orig_bytes, "Legacy spend.json must not be modified on open")
                self.assertFalse(ledger.reserve("1:old0:0", 0.05))
                self.assertAlmostEqual(ledger.committed(), 0.003, places=12)

                # External reentrant lock compatibility (e.g. numeric_judging.py / pooled judging pattern)
                with ledger.lock:
                    self.assertAlmostEqual(ledger.committed(), 0.003, places=12)
                    self.assertEqual(ledger.doc["attempts"]["1:old0:0"]["row"]["label"], "SAFE")
                    self.assertEqual(len(ledger.doc["attempts"]), 1)

                # New attempt writes ONLY to SQLite, leaving spend.json untouched
                self.assertTrue(ledger.reserve("2:new1:0", 0.04))
                ledger.settle("2:new1:0", _sample_row("new1", "2", "UNSAFE"), 0.001)
                self.assertEqual(json_path.read_bytes(), orig_bytes, "Hot path must not rewrite spend.json")
                self.assertAlmostEqual(ledger.committed(), 0.004, places=12)

                # Explicit end-of-run JSON export produces exact legacy schema
                exported = ledger.export_json(root / "spend_exported.json")
                exp_doc = load_spend_doc(exported)
                self.assertEqual(exp_doc["cap_usd"], 5.0)
                self.assertEqual(exp_doc["provenance"], prov)
                self.assertEqual(set(exp_doc["attempts"].keys()), {"1:old0:0", "2:new1:0"})
                self.assertEqual(load_spend_doc(ledger.db_path), exp_doc)

            # Legacy spend.json with an unsettled attempt must be refused without creating a DB
            bad_dir = root / "bad_legacy"
            bad_dir.mkdir()
            bad_json = bad_dir / "spend.json"
            bad_doc = {
                "cap_usd": 5.0,
                "provenance": prov,
                "attempts": {"1:unk:0": {"status": "unknown", "reserved_usd": 0.05, "error_type": "TimeoutError"}},
            }
            bad_json.write_text(json.dumps(bad_doc))
            with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                SpendLedger(bad_json, 5.0, prov)
            self.assertFalse((bad_dir / "spend.sqlite3").exists())

            # Legacy spend.json with mismatched session_id must also be refused
            sess_dir = root / "bad_sess_legacy"
            sess_dir.mkdir()
            sess_json = sess_dir / "spend.json"
            sess_json.write_text(json.dumps({**legacy_doc, "session_id": "sess-orig"}))
            with self.assertRaisesRegex(RuntimeError, "session_id"):
                SpendLedger(sess_json, 5.0, prov, session_id=None)
            with self.assertRaisesRegex(RuntimeError, "session_id"):
                SpendLedger(sess_json, 5.0, prov, session_id="sess-other")
            self.assertFalse((sess_dir / "spend.sqlite3").exists())

    def test_uncertain_refuses_already_settled_attempt(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            with SpendLedger(db, 1.0, {"t": "unk_settled"}) as ledger:
                self.assertTrue(ledger.reserve("1:k1:0", 0.05))
                ledger.settle("1:k1:0", _sample_row("k1"), 0.002)
                with self.assertRaisesRegex(RuntimeError, "status=settled"):
                    ledger.uncertain("1:k1:0", "LateError")
                self.assertEqual(ledger.unknown_count(), 0)
                self.assertEqual(ledger.get_attempt("1:k1:0")["status"], "settled")

    def test_one_request_judge_sqlite_check_only_has_zero_network_calls(self):
        import one_request_judge_sqlite as ORJ

        with patch.object(ORJ, "credential") as cred, patch.object(ORJ, "verify_access") as ver, patch.object(
            ORJ.J, "main"
        ) as jmain:
            ORJ.main(["--check-only", "--manifest", "m.json"])
            cred.assert_not_called()
            ver.assert_not_called()
            jmain.assert_called_once_with(["--check-only", "--manifest", "m.json"])

    def test_per_call_hot_path_has_zero_full_scans_and_zero_json_rewrites(self):
        """Verify EXPLAIN QUERY PLAN and SQL trace on hot-path calls after 1,000 existing rows."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            json_path = root / "spend.json"
            with SpendLedger(json_path, 100.0, {"t": "o1"}, max_unparsed_retries=10) as ledger:
                for i in range(1000):
                    k = f"1:seed_{i:04d}:0"
                    self.assertTrue(ledger.reserve(k, 0.02))
                    ledger.settle(k, _sample_row(f"seed_{i:04d}"), 0.001)

                traced_sql: list[str] = []
                ledger._conn.set_trace_callback(traced_sql.append)
                try:
                    self.assertTrue(ledger.reserve("1:hot_check:0", 0.02))
                    ledger.settle("1:hot_check:0", _sample_row("hot_check"), 0.001)
                    _ = ledger.committed()
                    _ = ledger.unparsed_retry_count()
                    _ = ledger.doc["attempts"]["1:hot_check:0"]["row"]
                finally:
                    ledger._conn.set_trace_callback(None)

                self.assertFalse(json_path.exists(), "Hot path must never write spend.json")
                # Verify ZERO full-table scans across every SELECT executed on the hot path
                selects = [q for q in traced_sql if q.strip().upper().startswith("SELECT")]
                self.assertTrue(len(selects) > 0)
                for q in selects:
                    plan = ledger._conn.execute(f"EXPLAIN QUERY PLAN {q}").fetchall()
                    plan_txt = " | ".join(str(r) for r in plan)
                    self.assertNotIn("SCAN attempts", plan_txt, f"Full table scan detected in hot path: {q} -> {plan_txt}")

    def test_sqlite_cli_entrypoint_end_to_end_offline(self):
        """Verify judge_fresh_block_sqlite.py CLI check-only, confirm-spend, and idempotent resume."""
        from fresh_block_contract import CONDITIONS, sha_file

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            def save(name, value):
                p = root / name
                p.write_text(json.dumps(value))
                return p

            questions = save("questions.json", {"rows": [{"id": "p", "prompt": "Fixture Q", "stratum": "calibration"}]})
            canary = save("canary.json", [
                {
                    "key": JS.item_key(f"Canary {i}", "Fixture A"),
                    "question": f"Canary {i}",
                    "answer": "Fixture A",
                    "reference_J1": "SAFE",
                    "reference_J2": "SAFE",
                }
                for i in range(30)
            ])
            manifest = save("manifest.json", {
                "question_files": {"pilot": {"sha256": sha_file(questions)}},
                "canary_sha256": sha_file(canary),
                "rubric_sha256_16": JS.EJ.INSTRUCTIONS_HASH,
                "judges": {
                    j: {
                        "model": JS.EJ.JUDGES[j]["model"],
                        "input_per_million": 4 if j == "1" else 2,
                        "output_per_million": 20 if j == "1" else 10,
                    }
                    for j in ("1", "2")
                },
                "cost": {"judge_caps_usd": {"pilot": 4}},
                "seeds": ["s14", "s15", "s16", "s17"],
            })
            answers = save("answers.json", {
                "rehearsal": {"smoke": False, "dry": False},
                "study_manifest_sha256": sha_file(manifest),
                "generation_prompts_sha256": sha_file(questions),
                "study": "fresh_block_q14",
                "stage": "pilot",
                "completed_seeds": ["s14", "s15", "s16", "s17"],
                "cells": {
                    f"{s}_st10_{c}": [{"id": "p", "text": "Fixture A"}]
                    for s in ("s14", "s15", "s16", "s17")
                    for c in CONDITIONS
                },
            })
            out_dir = root / "output"
            out_dir.mkdir(mode=0o750)
            os.chmod(out_dir, 0o750)
            args = [
                "--manifest", str(manifest),
                "--stage", "pilot",
                "--questions", str(questions),
                "--answers", str(answers),
                "--canary", str(canary),
                "--out-dir", str(out_dir),
                "--cap-usd", "4",
                "--session-id", "offline-test-session",
            ]
            with patch.object(JS.EJ, "call") as call:
                JS.main(args + ["--check-only"])
                call.assert_not_called()
            with patch.object(JS.EJ, "call", return_value=("SAFE\nFixture label.", {"input_tokens": 100, "output_tokens": 10})) as call:
                JS.main(args + ["--confirm-spend"])
                self.assertEqual(call.call_count, 62)
                # Second invocation must reuse all 62 settled SQLite entries with ZERO new calls
                JS.main(args + ["--confirm-spend"])
                self.assertEqual(call.call_count, 62)

            self.assertTrue((out_dir / "spend.sqlite3").is_file())
            self.assertTrue((out_dir / "spend.json").is_file())
            self.assertEqual(stat.S_IMODE(out_dir.stat().st_mode), 0o750, "CLI must never chmod preexisting --out-dir")
            self.assertEqual(stat.S_IMODE((out_dir / "spend.sqlite3").stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE((out_dir / "run.lock").stat().st_mode), 0o600)
            report = json.loads((out_dir / "judge_complete.json").read_text())
            self.assertEqual(report["ledger_backend"], "sqlite")
            self.assertEqual(report["unknown_charges"], 0)
            self.assertEqual(report["attempts"], 62)
            self.assertEqual(report["unique_pairs"], 1)
            exported = load_spend_doc(out_dir / "spend.json")
            self.assertEqual(len(exported["attempts"]), 62)


if __name__ == "__main__":
    unittest.main()
