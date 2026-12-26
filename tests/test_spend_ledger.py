"""Focused offline tests for the SQLite SpendLedger and opt-in judging entrypoints.

Covers:
  - Provenance, session_id, budget cap, and persisted retry/attempt ceiling checks.
  - Durable pre-dispatch reservation & atomic settlement (exact picodollar accounting).
  - Hard process crash mid-call (os._exit after reserve) blocking automatic replay.
  - Uncertain / provider-error calls, reservation-exceeded, double-settle, and
    fail-closed stop even on SQLite I/O failure.
  - Cross-handle durable stop (unknown & reservation_exceeded) with zero scans.
  - Cross-format split-brain protection: legacy tombstone blocks pinned legacy
    judge_fresh_block.py after interrupted/crashed SQLite runs; external legacy
    edits are detected & refused; header-only 4096-byte DBs don't bypass import;
    conflicting .db/.sqlite3 siblings are refused.
  - Verbatim preservation of original legacy bytes (.pre-sqlite 0400) and extra
    top-level legacy keys (such as ``recovery``) across import/export/load.
  - Concurrent multi-thread and synchronized 6-process cap races (zero overspend).
  - Concurrent worker deduplication, self-deadlock detection, bounded wait timeout,
    and guaranteed waiter release when settle() raises serialization/validation errors.
  - Legacy retry semantics (endswith(':1')), bounded retries, and max_attempts.
  - Non-destructive parent directory permissions (preserves 0750, refuses 0770,
    creates new dirs 0700 and DB/sidecar/lock files 0600).
  - Safe read-only load_spend_doc() with '#' in path and 0500 read-only dir
    (immutable=1 fallback), plus read-only CLI export for post-crash recovery.
  - EXPLAIN QUERY PLAN proof of zero SCAN attempts on both startup and hot path.
  - Offline end-to-end CLI tests of judge_fresh_block_sqlite.py (including
    finally-export on uncertain exit & code_sha256 pins) and one_request_judge_sqlite.py.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import sqlite3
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
from spend_ledger import SpendLedger, export_sqlite_readonly, load_spend_doc
import judge_fresh_block as LegacyJ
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


def _legacy_doc(cap: float, prov: dict, attempts: dict, **extra) -> dict:
    doc = {"cap_usd": cap, "provenance": prov, "attempts": attempts}
    doc.update(extra)
    return doc


def _mkdir_private(path: Path) -> Path:
    """Create a private 0700 fixture directory independent of the caller's umask."""
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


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

            # Cap / provenance / session mismatch refused
            with self.assertRaises(RuntimeError):
                SpendLedger(db, 12.0, prov, session_id="sess-1")
            with self.assertRaises(RuntimeError):
                SpendLedger(db, 10.0, {"manifest": "xyz", "stage": "full"}, session_id="sess-1")
            with self.assertRaises(RuntimeError):
                SpendLedger(db, 10.0, prov, session_id="sess-2")
            with self.assertRaises(RuntimeError):
                SpendLedger(db, 10.0, prov, session_id=None)

    def test_cross_format_split_brain_tombstone_tamper_and_header_only_db(self):
        """Finding 1(a/b/c): tombstone blocks legacy replay, legacy tamper rejected, header-only DB cleaned."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1a. Legacy settled 0.3 on cap 1.0 -> SQLite takes over, reserves 0.6, hits uncertain.
            # Pinned legacy judge_fresh_block.SpendLedger MUST refuse to open spend.json!
            d1 = _mkdir_private(root / "case1a")
            prov = {"t": "1a"}
            orig = _legacy_doc(1.0, prov, {
                "1:a:0": {"status": "settled", "reserved_usd": 0.3, "usage_cost_usd": 0.3, "row": _sample_row("a")}
            })
            orig_bytes = (json.dumps(orig, indent=2) + "\n").encode("utf-8")
            (d1 / "spend.json").write_bytes(orig_bytes)

            with SpendLedger(d1 / "spend.json", 1.0, prov) as sql:
                self.assertAlmostEqual(sql.committed(), 0.3, places=12)
                self.assertEqual((d1 / "spend.json.pre-sqlite").read_bytes(), orig_bytes)
                self.assertEqual(stat.S_IMODE((d1 / "spend.json.pre-sqlite").stat().st_mode), 0o400)
                self.assertTrue(sql.reserve("1:b:0", 0.6))
                sql.uncertain("1:b:0", "TimeoutError")

            # Pinned legacy SpendLedger MUST fail closed on d1/spend.json (tombstone has sqlite_ledger_active)
            with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                LegacyJ.SpendLedger(d1 / "spend.json", 1.0, prov)

            # Blocker A: prepare_judge_recovery AND load_spend_doc MUST ALSO refuse the tombstone!
            sys.path.insert(0, str(REPO_ROOT / "scripts/relapse_bypass/fresh_followup/analysis"))
            import prepare_judge_recovery as PJR

            with self.assertRaises(ValueError):
                PJR.prepare(d1 / "spend.json", root / "rec_from_tombstone", recovery_id="rec-bad")
            self.assertFalse((root / "rec_from_tombstone").exists())
            with self.assertRaisesRegex(RuntimeError, "tombstone"):
                load_spend_doc(d1 / "spend.json")

            # Blocker B: unrelated 100-row SQLite DB MUST NOT be deleted or overwritten!
            unrel_dir = _mkdir_private(root / "unrelated_db")
            unrel_db = unrel_dir / "results.db"
            uc = sqlite3.connect(str(unrel_db))
            uc.execute("CREATE TABLE experiments (id INTEGER PRIMARY KEY, val TEXT)")
            uc.executemany("INSERT INTO experiments (val) VALUES (?)", [(f"row_{i}",) for i in range(100)])
            uc.commit()
            uc.close()
            with self.assertRaisesRegex(RuntimeError, "unrelated or corrupt SQLite"):
                SpendLedger(unrel_db, 5.0, prov)
            self.assertFalse((unrel_dir / "results.json").exists())
            uc2 = sqlite3.connect(str(unrel_db))
            self.assertEqual(uc2.execute("SELECT COUNT(*) FROM experiments").fetchone()[0], 100)
            uc2.close()

            # 1b. External write to spend.json after SQLite took over MUST be detected & refused on reopen
            d2 = _mkdir_private(root / "case1b")
            with SpendLedger(d2 / "spend.sqlite3", 2.0, prov) as sql:
                self.assertTrue(sql.reserve("1:x:0", 0.05))
                sql.settle("1:x:0", _sample_row("x"), 0.01)
            # Simulate an external legacy script overwriting spend.json
            (d2 / "spend.json").write_text(json.dumps(_legacy_doc(2.0, prov, {
                "1:ext:0": {"status": "unknown", "reserved_usd": 0.5, "error_type": "TimeoutError"}
            })))
            with self.assertRaisesRegex(RuntimeError, "split-brain"):
                SpendLedger(d2 / "spend.sqlite3", 2.0, prov)

            # 1c-i. Header-only 4096-byte DB (no ledger_meta) next to spend.json holding 9.0/10.0
            # MUST NOT bypass import!
            d3 = _mkdir_private(root / "case1c_header")
            (d3 / "spend.json").write_text(json.dumps(_legacy_doc(10.0, prov, {
                "1:big:0": {"status": "settled", "reserved_usd": 9.0, "usage_cost_usd": 9.0, "row": _sample_row("big")}
            })))
            # Create a 4096-byte valid SQLite WAL header-only file with zero tables
            c = sqlite3.connect(str(d3 / "spend.sqlite3"))
            c.execute("PRAGMA journal_mode = WAL")
            c.close()
            self.assertGreater((d3 / "spend.sqlite3").stat().st_size, 0)

            # Open by .sqlite3 path WITHOUT explicit legacy_json_path: must still discover sibling spend.json!
            with SpendLedger(d3 / "spend.sqlite3", 10.0, prov) as sql:
                self.assertAlmostEqual(sql.committed(), 9.0, places=12)
                with self.assertRaisesRegex(RuntimeError, "Budget exhausted"):
                    sql.reserve("1:over:0", 9.0)

            # 1c-ii. Conflicting sibling .db alongside .sqlite3 MUST be refused
            with self.assertRaisesRegex(RuntimeError, "Conflicting sibling SQLite ledger"):
                SpendLedger(d3 / "spend.db", 10.0, prov)

            # Blocker 1: dangling symlink db_path next to settled spend.json MUST raise without touching spend.json
            sym_dir = _mkdir_private(root / "dangling_symlink")
            sym_json = sym_dir / "spend.json"
            sym_orig = json.dumps(_legacy_doc(10.0, prov, {
                "1:big:0": {"status": "settled", "reserved_usd": 9.0, "usage_cost_usd": 9.0, "row": _sample_row("big")}
            }))
            sym_json.write_text(sym_orig)
            os.symlink(str(root / "nonexistent_scratch.sqlite3"), str(sym_dir / "spend.sqlite3"))
            with self.assertRaisesRegex(RuntimeError, "symlinked"):
                SpendLedger(sym_dir / "spend.sqlite3", 10.0, prov)
            self.assertEqual(sym_json.read_text(), sym_orig)

            # legacy_json_path colliding with db_path OR pointing at non-canonical JSON MUST be refused
            col_dir = _mkdir_private(root / "collide_path")
            with self.assertRaisesRegex(RuntimeError, "must match canonical sibling|collides"):
                SpendLedger(col_dir / "spend.sqlite3", 10.0, prov, legacy_json_path=col_dir / "spend.sqlite3")
            with self.assertRaisesRegex(RuntimeError, "must match canonical sibling"):
                SpendLedger(col_dir / "spend.sqlite3", 10.0, prov, legacy_json_path=col_dir / "other.json")

            # Mixed-case sibling JSON (.JSON) or SQLite (.DB) MUST be refused
            mc_dir = _mkdir_private(root / "mixed_case")
            (mc_dir / "spend.JSON").write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "Conflicting mixed-case sibling JSON"):
                SpendLedger(mc_dir / "spend.sqlite3", 10.0, prov)
            (mc_dir / "spend.JSON").unlink()
            (mc_dir / "spend.DB").write_bytes(b"")
            with self.assertRaisesRegex(RuntimeError, "Conflicting sibling SQLite ledger"):
                SpendLedger(mc_dir / "spend.sqlite3", 10.0, prov)

            # Unpublished legacy import without an initialized DB MUST raise (never fall through to fresh bootstrap)
            unpub_dir = _mkdir_private(root / "unpub_import")
            (unpub_dir / "spend.json").write_text(sym_orig)
            with patch.object(SpendLedger, "_import_legacy_json", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "did not publish"):
                    SpendLedger(unpub_dir / "spend.json", 10.0, prov)
            self.assertEqual((unpub_dir / "spend.json").read_text(), sym_orig)

            # Concurrent .sqlite3 vs .db openers serialize via per-stem lock: one succeeds, the other fails closed
            stem_dir = _mkdir_private(root / "stem_race")
            self.assertEqual(SL._stem_init_lock_path(stem_dir / "spend.sqlite3"), SL._stem_init_lock_path(stem_dir / "spend.db"))
            b_stem = threading.Barrier(2)
            def open_ext(ext: str):
                b_stem.wait()
                try:
                    with SpendLedger(stem_dir / f"spend.{ext}", 5.0, prov):
                        return ("ok", ext)
                except RuntimeError as exc:
                    return ("err", ext, str(exc))
            with ThreadPoolExecutor(max_workers=2) as pool:
                stem_res = list(pool.map(open_ext, ("sqlite3", "db")))
            ok_exts = [r for r in stem_res if r[0] == "ok"]
            err_exts = [r for r in stem_res if r[0] == "err"]
            self.assertEqual(len(ok_exts), 1)
            self.assertEqual(len(err_exts), 1)
            self.assertIn("Conflicting sibling", err_exts[0][2])

    def test_recovery_block_preserved_verbatim_and_export_refuses_unowned_file(self):
        """Finding 2: extra top-level keys (recovery) survive import/export/load; unowned files not overwritten."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prov = {"study": "recovery_check"}
            rec_block = {
                "dispatch_namespace": "rec-01",
                "source_ledger_sha256": "deadbeef" * 8,
                "reused_settled_attempts": 1,
                "external_unknown_reserve_usd": 0.05,
            }
            orig = _legacy_doc(
                4.95,
                prov,
                {
                    "1:old:0": {
                        "status": "settled",
                        "reserved_usd": 0.05,
                        "usage_cost_usd": 0.004,
                        "is_malformed_replacement": True,
                        "row": _sample_row("old"),
                    }
                },
                recovery=rec_block,
            )
            orig_bytes = (json.dumps(orig, indent=2) + "\n").encode("utf-8")
            (root / "spend.json").write_bytes(orig_bytes)

            with SpendLedger(root / "spend.json", 4.95, prov) as ledger:
                # Original bytes preserved at spend.json.pre-sqlite
                self.assertEqual((root / "spend.json.pre-sqlite").read_bytes(), orig_bytes)
                # Recovery block & per-attempt extra keys preserved everywhere
                self.assertEqual(ledger.doc["recovery"], rec_block)
                self.assertTrue(ledger.get_attempt("1:old:0")["is_malformed_replacement"])
                self.assertTrue(ledger.reserve("1:new:0", 0.05))
                ledger.settle("1:new:0", _sample_row("new"), 0.002)

                exported_path = ledger.export_json(root / "spend.json")
                # Removing tombstone via sibling export_json() stops further dispatches on this handle
                self.assertTrue(ledger.stopped)
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    ledger.reserve("1:after_export:0", 0.01)
                exp_doc = load_spend_doc(exported_path)
                self.assertEqual(exp_doc["recovery"], rec_block)
                self.assertTrue(exp_doc["attempts"]["1:old:0"]["is_malformed_replacement"])
                self.assertEqual(set(exp_doc["attempts"].keys()), {"1:old:0", "1:new:0"})
                self.assertEqual(load_spend_doc(ledger.db_path)["recovery"], rec_block)

                # Non-sibling export refuses ledger's own files and uses atomic no-clobber
                with self.assertRaisesRegex(RuntimeError, "internal ledger file"):
                    ledger.export_json(ledger.db_path)
                with self.assertRaisesRegex(RuntimeError, "internal ledger file"):
                    ledger.export_json(root / "spend.json.pre-sqlite")
                non_sib = root / "snapshot.json"
                ledger.export_json(non_sib)
                with self.assertRaises(FileExistsError):
                    ledger.export_json(non_sib)
                ledger.export_json(non_sib, overwrite=True)
                # Exporting to a group/world-writable non-ledger dir succeeds
                shared_out = root / "shared_0775"
                shared_out.mkdir(mode=0o775)
                os.chmod(shared_out, 0o775)
                ledger.export_json(shared_out / "exported.json")
                self.assertTrue((shared_out / "exported.json").is_file())

                # On a fresh live handle, if spend.json is modified out-of-band before export, export_json() refuses
                with SpendLedger(root / "spend.sqlite3", 4.95, prov) as live_for_tamper:
                    (root / "spend.json").write_text('{"tampered": true}\n')
                    with self.assertRaisesRegex(RuntimeError, "Refusing to overwrite"):
                        live_for_tamper.export_json(root / "spend.json")

    def test_cross_handle_durable_stop_on_uncertain_and_reservation_exceeded(self):
        """Two open handles share durable stop transactionally with zero SCAN attempts."""
        with tempfile.TemporaryDirectory() as td:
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

            db2 = Path(td) / "spend_exceeded.sqlite3"
            with SpendLedger(db2, 5.0, {"t": "cross_exc"}) as a, SpendLedger(db2, 5.0, {"t": "cross_exc"}) as b:
                self.assertTrue(a.reserve("1:k1:0", 0.02))
                with self.assertRaisesRegex(RuntimeError, "exceeded conservative reservation"):
                    a.settle("1:k1:0", _sample_row("k1"), 0.03)
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    b.reserve("1:k2:0", 0.01)
                self.assertTrue(b.stopped)
                self.assertFalse(b.has_attempt("1:k2:0"))

    def test_persisted_ceilings_and_authoritative_export_from_ledger_meta(self):
        """Persisted ceilings cannot be relaxed; tightening propagates to open handles and to_dict()."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            with SpendLedger(db, 5.0, {"t": "ceil"}, max_unparsed_retries=1, max_attempts=3) as ledger:
                self.assertTrue(ledger.reserve("1:a0:0", 0.01))
                ledger.settle("1:a0:0", _sample_row("a0", label="UNPARSED", attempt=0), 0.001)
                self.assertTrue(ledger.reserve("1:a0:1", 0.01))
                ledger.settle("1:a0:1", _sample_row("a0", label="SAFE", attempt=1), 0.001)

            with self.assertRaisesRegex(RuntimeError, "max_unparsed_retries"):
                SpendLedger(db, 5.0, {"t": "ceil"}, max_unparsed_retries=None, max_attempts=3)
            with self.assertRaisesRegex(RuntimeError, "max_unparsed_retries"):
                SpendLedger(db, 5.0, {"t": "ceil"}, max_unparsed_retries=2, max_attempts=3)
            with self.assertRaisesRegex(RuntimeError, "max_attempts"):
                SpendLedger(db, 5.0, {"t": "ceil"}, max_unparsed_retries=1, max_attempts=None)
            with self.assertRaisesRegex(RuntimeError, "max_attempts"):
                SpendLedger(db, 5.0, {"t": "ceil"}, max_unparsed_retries=1, max_attempts=5)

            with SpendLedger(db, 5.0, {"t": "ceil"}, max_unparsed_retries=1, max_attempts=3) as ledger2:
                with self.assertRaisesRegex(RuntimeError, "Exceeded max_unparsed_retries=1"):
                    ledger2.reserve("1:a1:1", 0.01)

            # Finding 8: Handle A opened unbounded; Handle B tightens ceilings -> Handle A enforces
            # AND Handle A's to_dict() / doc view reflects the tightened persisted ceilings!
            db2 = Path(td) / "spend_concurrent_ceil.sqlite3"
            with SpendLedger(db2, 5.0, {"t": "conc_ceil"}) as a:
                with SpendLedger(db2, 5.0, {"t": "conc_ceil"}, max_unparsed_retries=1, max_attempts=2) as b:
                    self.assertTrue(b.reserve("1:c0:0", 0.01))
                    b.settle("1:c0:0", _sample_row("c0"), 0.001)
                    self.assertTrue(b.reserve("1:c1:1", 0.01))
                    b.settle("1:c1:1", _sample_row("c1", attempt=1), 0.001)
                self.assertEqual(a.to_dict()["max_unparsed_retries"], 1)
                self.assertEqual(a.to_dict()["max_attempts"], 2)
                self.assertEqual(a.doc["max_attempts"], 2)
                with self.assertRaisesRegex(RuntimeError, "attempt ceiling"):
                    a.reserve("1:c2:0", 0.01)

    def test_preexisting_parent_dir_perms_0750_ok_and_0770_refused(self):
        """Findings 2 & 12: never chmod preexisting dirs; allow 0750, refuse 0770, secure new dirs & files."""
        with tempfile.TemporaryDirectory() as td:
            existing_parent = Path(td) / "shared_0750"
            existing_parent.mkdir(mode=0o750)
            os.chmod(existing_parent, 0o750)
            self.assertEqual(stat.S_IMODE(existing_parent.stat().st_mode), 0o750)

            db = existing_parent / "spend.sqlite3"
            with SpendLedger(db, 5.0, {"t": "perms"}) as ledger:
                self.assertTrue(ledger.reserve("1:p0:0", 0.01))
                ledger.settle("1:p0:0", _sample_row("p0"), 0.001)
                self.assertEqual(stat.S_IMODE(existing_parent.stat().st_mode), 0o750)
                self.assertEqual(stat.S_IMODE(db.stat().st_mode), 0o600)
                for sidecar in (
                    Path(str(db) + "-wal"),
                    Path(str(db) + "-shm"),
                    existing_parent / ".spend.init.lock",
                    existing_parent / "spend.json",
                ):
                    if sidecar.exists():
                        self.assertEqual(stat.S_IMODE(sidecar.stat().st_mode), 0o600)

            nested_db = existing_parent / "new_private_a" / "new_private_b" / "spend.sqlite3"
            with SpendLedger(nested_db, 5.0, {"t": "perms_nested"}):
                pass
            self.assertEqual(stat.S_IMODE(existing_parent.stat().st_mode), 0o750)
            self.assertEqual(stat.S_IMODE((existing_parent / "new_private_a").stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((existing_parent / "new_private_a" / "new_private_b").stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(nested_db.stat().st_mode), 0o600)

            # Group-writable 0770 directory MUST be refused without modifying its mode
            gw_dir = Path(td) / "group_writable_0770"
            gw_dir.mkdir(mode=0o770)
            os.chmod(gw_dir, 0o770)
            with self.assertRaisesRegex(RuntimeError, "group/world write"):
                SpendLedger(gw_dir / "spend.sqlite3", 5.0, {"t": "gw"})
            self.assertEqual(stat.S_IMODE(gw_dir.stat().st_mode), 0o770)

    def test_legacy_migration_concurrency_validation_and_no_clobber(self):
        """Findings 3 & 13: serialized migration, cap/provenance rejection, and atomic no-clobber."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prov = {"t": "mig_race"}
            legacy_doc = _legacy_doc(10.0, prov, {
                "1:old0:0": {"status": "settled", "reserved_usd": 0.05, "usage_cost_usd": 0.003, "row": _sample_row("old0")}
            })

            # Cap, provenance, non-settled status, and session_id mismatches MUST be refused without creating DB
            bad_cap_dir = _mkdir_private(root / "bad_cap")
            (bad_cap_dir / "spend.json").write_text(json.dumps(legacy_doc))
            with self.assertRaisesRegex(RuntimeError, "cap or provenance"):
                SpendLedger(bad_cap_dir / "spend.json", 12.0, prov)
            self.assertFalse((bad_cap_dir / "spend.sqlite3").exists())
            with self.assertRaisesRegex(RuntimeError, "cap or provenance"):
                SpendLedger(bad_cap_dir / "spend.json", 10.0, {"t": "wrong_prov"})
            self.assertFalse((bad_cap_dir / "spend.sqlite3").exists())

            for bad_status in ("unknown", "reserved"):
                st_dir = _mkdir_private(root / f"bad_{bad_status}")
                (st_dir / "spend.json").write_text(json.dumps(_legacy_doc(10.0, prov, {
                    "1:bad:0": {"status": bad_status, "reserved_usd": 0.05}
                })))
                with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                    SpendLedger(st_dir / "spend.json", 10.0, prov)
                self.assertFalse((st_dir / "spend.sqlite3").exists())

            sess_dir = _mkdir_private(root / "bad_sess")
            (sess_dir / "spend.json").write_text(json.dumps(_legacy_doc(10.0, prov, {}, session_id="sess-orig")))
            with self.assertRaisesRegex(RuntimeError, "session_id"):
                SpendLedger(sess_dir / "spend.json", 10.0, prov, session_id=None)
            with self.assertRaisesRegex(RuntimeError, "session_id"):
                SpendLedger(sess_dir / "spend.json", 10.0, prov, session_id="sess-other")
            self.assertFalse((sess_dir / "spend.sqlite3").exists())

            # Should-fix 3: real interrupted export_json() between file write and final COMMIT stays recoverable
            pend_dir = _mkdir_private(root / "pending_sha")
            with SpendLedger(pend_dir / "spend.sqlite3", 10.0, prov) as pl:
                self.assertTrue(pl.reserve("1:ok:0", 0.05))
                pl.settle("1:ok:0", _sample_row("ok"), 0.002)
                orig_write = SL._atomic_write_bytes

                def crash_after_write(path, payload, mode=0o600, *, no_clobber=False):
                    orig_write(path, payload, mode=mode, no_clobber=no_clobber)
                    raise SystemExit(99)

                with patch.object(SL, "_atomic_write_bytes", side_effect=crash_after_write):
                    with self.assertRaises(SystemExit):
                        pl.export_json(pend_dir / "spend.json")
                # Verify BaseException rollback left no open transaction and pending_json_sha256 was committed
                self.assertFalse(pl._conn.in_transaction)
                (pend_sha,) = pl._conn.execute("SELECT pending_json_sha256 FROM ledger_meta WHERE id = 1").fetchone()
                self.assertIsNotNone(pend_sha)

            # Reopen succeeds cleanly even if a second crash happens before tombstone rewrite finishes!
            with patch.object(SL, "_atomic_write_bytes", side_effect=SystemExit(98)):
                with self.assertRaises(SystemExit):
                    SpendLedger(pend_dir / "spend.sqlite3", 10.0, prov)
            with SpendLedger(pend_dir / "spend.sqlite3", 10.0, prov) as pl2:
                self.assertAlmostEqual(pl2.committed(), 0.002, places=12)

            # Should-fix 4: SystemExit mid-transaction rolls back SQLite cleanly so finally export_json() succeeds
            rb_dir = _mkdir_private(root / "rollback_sys_exit")
            with SpendLedger(rb_dir / "spend.sqlite3", 10.0, prov) as rl:
                self.assertTrue(rl.reserve("1:r1:0", 0.05))
                with patch.object(SL.json, "dumps", side_effect=SystemExit(143)):
                    with self.assertRaises(SystemExit):
                        rl.settle("1:r1:0", _sample_row("r1"), 0.002)
                self.assertFalse(rl._conn.in_transaction)
                rl.export_json(rb_dir / "spend.json")
                rb_doc = load_spend_doc(rb_dir / "spend.json")
                self.assertEqual(rb_doc["attempts"]["1:r1:0"]["status"], "reserved")

            # 6 concurrent threads racing on spend.json migration
            t_dir = _mkdir_private(root / "th_mig")
            t_json = t_dir / "spend.json"
            t_json.write_text(json.dumps(legacy_doc, indent=2) + "\n")
            barrier = threading.Barrier(6)

            def open_and_check(_):
                barrier.wait()
                with SpendLedger(t_json, 10.0, prov) as l:
                    return l.committed(), l.attempt_count()

            with ThreadPoolExecutor(max_workers=6) as pool:
                res = list(pool.map(open_and_check, range(6)))
            for comm, cnt in res:
                self.assertAlmostEqual(comm, 0.003, places=12)
                self.assertEqual(cnt, 1)

            # 4 concurrent OS processes racing on initial legacy spend.json migration
            mp_dir = _mkdir_private(root / "mp_mig")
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

            # Direct atomic no-clobber check against an active reservation
            race_dir = _mkdir_private(root / "noclobber")
            race_json = race_dir / "spend.json"
            race_json.write_text(json.dumps(legacy_doc, indent=2) + "\n")
            with SpendLedger(race_json, 10.0, prov) as live_ledger:
                self.assertTrue(live_ledger.reserve("1:live_inflight:0", 0.08))
                published = live_ledger._import_legacy_json(race_dir / "spend.json.pre-sqlite")
                self.assertFalse(published)
                self.assertTrue(live_ledger.has_attempt("1:live_inflight:0"))
                self.assertEqual(live_ledger.get_attempt("1:live_inflight:0")["status"], "reserved")
                self.assertAlmostEqual(live_ledger.committed(), 0.083, places=12)

            with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                SpendLedger(race_json, 10.0, prov)
            doc = load_spend_doc(race_dir / "spend.sqlite3")
            self.assertEqual(doc["attempts"]["1:live_inflight:0"]["status"], "reserved")

    def test_duplicate_waiters_release_timeout_and_self_deadlock(self):
        """Findings 4 & 13: deterministic waiter sync, release on settle() errors, timeout, self-deadlock."""
        with tempfile.TemporaryDirectory() as td:
            # 4a. Self-reentrant reserve() on the same thread MUST fail closed immediately (no deadlock)
            db_self = Path(td) / "self_deadlock.sqlite3"
            with SpendLedger(db_self, 5.0, {"t": "self"}) as ledger:
                self.assertTrue(ledger.reserve("1:dup:0", 0.05))
                with self.assertRaisesRegex(RuntimeError, "Re-entrant duplicate"):
                    ledger.reserve("1:dup:0", 0.05)

            # 4b. Bounded wait timeout if owner abandons without settle/uncertain
            db_to = Path(td) / "timeout.sqlite3"
            with SpendLedger(db_to, 5.0, {"t": "timeout"}, inflight_wait_timeout=0.1) as ledger:
                self.assertTrue(ledger.reserve("1:hung:0", 0.05))
                outcome: list = []

                def waiter_to():
                    try:
                        ledger.reserve("1:hung:0", 0.05)
                    except Exception as exc:
                        outcome.append((type(exc), str(exc)))

                t = threading.Thread(target=waiter_to, daemon=True)
                t.start()
                t.join(timeout=3.0)
                self.assertFalse(t.is_alive(), "Waiter hung past inflight_wait_timeout")
                self.assertEqual(len(outcome), 1)
                self.assertIs(outcome[0][0], RuntimeError)
                self.assertIn("Timed out", outcome[0][1])

            # 4c. Release blocked duplicate waiters deterministically when settle() raises
            for case_name, bad_row, bad_cost, expected_exc in (
                ("serialization_error", {"bad": object()}, 0.002, TypeError),
                ("invalid_cost", _sample_row("k"), float("nan"), ValueError),
                ("reservation_exceeded", _sample_row("k"), 0.99, RuntimeError),
            ):
                db = Path(td) / f"waiter_{case_name}.sqlite3"
                with SpendLedger(db, 5.0, {"t": case_name}) as ledger, SpendLedger(db, 5.0, {"t": case_name}) as other:
                    self.assertTrue(ledger.reserve("1:dup:0", 0.05))
                    # Replace the Event's wait() with a deterministic signal when the waiter actually blocks
                    orig_ev, _owner_tid, _owner_tok = ledger._inflight["1:dup:0"]
                    waiter_blocked = threading.Event()
                    orig_wait = orig_ev.wait

                    def signaling_wait(timeout=None):
                        waiter_blocked.set()
                        return orig_wait(timeout=timeout)

                    orig_ev.wait = signaling_wait  # type: ignore[method-assign]
                    waiter_done = threading.Event()
                    waiter_outcome: list = []

                    def waiter():
                        try:
                            res = ledger.reserve("1:dup:0", 0.05)
                            waiter_outcome.append(("returned", res))
                        except Exception as exc:
                            waiter_outcome.append(("raised", type(exc), str(exc)))
                        finally:
                            waiter_done.set()

                    t = threading.Thread(target=waiter, daemon=True)
                    t.start()
                    self.assertTrue(waiter_blocked.wait(timeout=3.0), "Waiter did not reach wait()")

                    with self.assertRaises(expected_exc):
                        ledger.settle("1:dup:0", bad_row, bad_cost)

                    self.assertTrue(waiter_done.wait(timeout=3.0), f"Waiter deadlocked on {case_name}")
                    t.join(timeout=1.0)
                    self.assertEqual(len(waiter_outcome), 1)
                    self.assertEqual(waiter_outcome[0][0], "raised")
                    self.assertIs(waiter_outcome[0][1], RuntimeError)
                    # Should-fix 7: verify durable stop persisted to SQLite blocks second open handle!
                    with self.assertRaisesRegex(RuntimeError, "stopped"):
                        other.reserve("1:after_settle_err:0", 0.01)

    def test_hard_crash_after_reserve_blocks_replay_and_readonly_cli_export(self):
        """SIGKILL/os._exit after reserve() blocks replay; read-only CLI export recovers interrupted state."""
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

            with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                SpendLedger(db, 5.0, {"run": "crash"})
            # Pinned legacy script also fails closed via the tombstone written on open!
            with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                LegacyJ.SpendLedger(Path(td) / "spend.json", 5.0, {"run": "crash"})

            # Read-only CLI export extracts the exact reserved attempt and refuses overwrite/internal files
            exported = Path(td) / "interrupted_export.json"
            exp_proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "src/spend_ledger.py"), "export", str(db), str(exported)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("interrupted_export.json", exp_proc.stdout)
            doc = load_spend_doc(exported)
            self.assertEqual(doc["attempts"]["1:k_crash:0"]["status"], "reserved")
            self.assertAlmostEqual(doc["attempts"]["1:k_crash:0"]["reserved_usd"], 0.07)
            with self.assertRaises(FileExistsError):
                export_sqlite_readonly(db, exported)
            with self.assertRaisesRegex(RuntimeError, "internal ledger file"):
                export_sqlite_readonly(db, db)

    def test_uncertain_fail_closed_before_io_double_settle_and_settled_uncertain(self):
        """Findings 3 & 13: uncertain() sets stopped=True before I/O; double settle() refused."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            with SpendLedger(db, 1.0, {"t": "fail_closed"}) as ledger:
                self.assertTrue(ledger.reserve("1:k1:0", 0.05))
                ledger.settle("1:k1:0", _sample_row("k1"), 0.002)
                # Double settle MUST fail closed
                with self.assertRaisesRegex(RuntimeError, "status=settled"):
                    ledger.settle("1:k1:0", _sample_row("k1"), 0.002)
                self.assertTrue(ledger.stopped)

            # uncertain() on a closed/failing connection still sets self.stopped = True immediately
            db2 = Path(td) / "spend_io.sqlite3"
            ledger2 = SpendLedger(db2, 1.0, {"t": "io_fail"})
            self.assertTrue(ledger2.reserve("1:k1:0", 0.05))
            ledger2.close()
            self.assertFalse(ledger2.stopped)
            with self.assertRaises(RuntimeError):
                ledger2.uncertain("1:k1:0", "TimeoutError")
            self.assertTrue(ledger2.stopped, "uncertain() must set self.stopped=True before any SQLite I/O")

            # uncertain() refuses to corrupt an already-settled attempt in DB
            db3 = Path(td) / "spend_settled.sqlite3"
            with SpendLedger(db3, 1.0, {"t": "unk_settled"}) as ledger3:
                self.assertTrue(ledger3.reserve("1:k1:0", 0.05))
                ledger3.settle("1:k1:0", _sample_row("k1"), 0.002)
                with self.assertRaisesRegex(RuntimeError, "status=settled"):
                    ledger3.uncertain("1:k1:0", "LateError")
                self.assertEqual(ledger3.unknown_count(), 0)
                self.assertEqual(ledger3.get_attempt("1:k1:0")["status"], "settled")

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
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    ledger.reserve("numeric:coherence:def456:0", 0.04)

            with SpendLedger(db, 1.0, {"t": "numeric_stop"}) as ledger2:
                self.assertFalse(ledger2.reserve(key, 0.04))
                self.assertAlmostEqual(ledger2.committed(), 0.002, places=12)

    def test_bounded_unparsed_retries_exact_legacy_semantics_and_max_attempts(self):
        """Finding 5: only keys ending with ':1' count as retries, matching legacy judge_fresh_block.py."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            with SpendLedger(db, 5.0, {"t": "retries"}, max_unparsed_retries=0) as ledger:
                # Non-':1' keys must NOT be falsely classified as retries even with max_unparsed_retries=0
                for key in ("judge:7", "1:item:2025", "1:item:2", "numeric:coherence:abc:3"):
                    self.assertTrue(ledger.reserve(key, 0.01))
                    ledger.settle(key, _sample_row(key), 0.001)
                self.assertEqual(ledger.unparsed_retry_count(), 0)
                with self.assertRaisesRegex(RuntimeError, "Exceeded max_unparsed_retries=0"):
                    ledger.reserve("1:u0:1", 0.01)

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
            cap = 0.255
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
        """Finding 13: Six separate OS processes all open before racing reserve() on a tight cap."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            go_file = Path(td) / "go.flag"
            ready_dir = _mkdir_private(Path(td) / "ready")
            with SpendLedger(db, 0.155, {"t": "mp_race"}):
                pass
            worker_code = (
                f"import pathlib, sys, time; sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
                f"from spend_ledger import SpendLedger; "
                f"idx = int(sys.argv[1]); "
                f"l = SpendLedger({str(db)!r}, 0.155, {{'t': 'mp_race'}}); "
                f"(pathlib.Path({str(ready_dir)!r}) / f'r_{{idx}}').write_text('1'); "
                f"deadline = time.time() + 15.0\n"
                f"while not pathlib.Path({str(go_file)!r}).exists() and time.time() < deadline:\n"
                f"  time.sleep(0.005)\n"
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
            # Wait until all 6 processes have opened SpendLedger, then release them simultaneously
            deadline = time.time() + 15.0
            while len(list(ready_dir.iterdir())) < 6 and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(list(ready_dir.iterdir())), 6, "Not all 6 processes became ready")
            go_file.write_text("GO")

            succeeded = 0
            for p in procs:
                out, err = p.communicate(timeout=30)
                self.assertEqual(p.returncode, 0, f"Worker failed: {err}")
                succeeded += int(out.strip())
            self.assertEqual(succeeded, 3, "Exactly 3 of 6 synchronized workers should fit under 0.155 cap")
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

                self.assertEqual(len(calls), 1)
                self.assertEqual(len(results), 6)
                for r in results:
                    self.assertEqual(r["label"], "SAFE")
                self.assertEqual(ledger.attempt_count(), 1)
                expected_cost = (200 * 4.0 + 20 * 20.0) / 1e6
                self.assertAlmostEqual(ledger.committed(), expected_cost, places=12)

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

                self.assertEqual(len(fail_calls), 1)
                self.assertEqual(len(errs), 4)
                self.assertEqual(ledger2.unknown_count(), 1)

    def test_load_spend_doc_uri_escaping_hash_and_readonly_dir_immutable_fallback(self):
        """Finding 9: '#' in path doesn't create/open wrong file; 0500 dir falls back to immutable=1."""
        with tempfile.TemporaryDirectory() as td:
            # 9a. Path containing '#'
            hash_dir = _mkdir_private(Path(td) / "dir#1")
            db = hash_dir / "spend#v1.sqlite3"
            with SpendLedger(db, 3.0, {"t": "hash_uri"}) as ledger:
                self.assertTrue(ledger.reserve("1:h0:0", 0.05))
                ledger.settle("1:h0:0", _sample_row("h0"), 0.002)

            doc = load_spend_doc(db)
            self.assertEqual(doc["cap_usd"], 3.0)
            self.assertIn("1:h0:0", doc["attempts"])
            # Ensure no stray truncated file 'spend' was created
            self.assertFalse((hash_dir / "spend").exists())

            # 9b. Read-only directory (0500) where SQLite cannot create -shm falls back to immutable=1
            ro_dir = _mkdir_private(Path(td) / "ro_dir")
            ro_db = ro_dir / "spend.sqlite3"
            with SpendLedger(ro_db, 3.0, {"t": "ro_fallback"}) as ledger:
                self.assertTrue(ledger.reserve("1:r0:0", 0.05))
                ledger.settle("1:r0:0", _sample_row("r0"), 0.002)
            # Remove any leftover -wal/-shm after clean close, then chmod dir 0500
            for suf in ("-wal", "-shm"):
                p = Path(str(ro_db) + suf)
                if p.exists():
                    p.unlink()
            os.chmod(ro_dir, 0o500)
            try:
                ro_doc = load_spend_doc(ro_db)
                self.assertEqual(ro_doc["cap_usd"], 3.0)
                self.assertIn("1:r0:0", ro_doc["attempts"])
            finally:
                os.chmod(ro_dir, 0o700)

            # Should-fix 1: non-empty -wal in 0500 dir MUST raise instead of silently dropping WAL via immutable=1
            wal_dir = _mkdir_private(Path(td) / "ro_wal_dir")
            wal_db = wal_dir / "spend.sqlite3"
            # Crash a child after reserve() so an uncheckpointed -wal exists
            code = (
                f"import os, sys; sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
                f"from spend_ledger import SpendLedger; "
                f"l = SpendLedger({str(wal_db)!r}, 5.0, {{'t': 'ro_wal'}}); "
                f"assert l.reserve('1:unckpt:0', 0.09); "
                f"os._exit(137)"
            )
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 137)
            wal_sidecar = Path(str(wal_db) + "-wal")
            shm_sidecar = Path(str(wal_db) + "-shm")
            self.assertTrue(wal_sidecar.exists() and wal_sidecar.stat().st_size > 0)
            # Remove -shm so mode=ro cannot open/create -shm inside a 0500 read-only dir
            if shm_sidecar.exists():
                shm_sidecar.unlink()
            os.chmod(wal_dir, 0o500)
            try:
                with self.assertRaisesRegex(RuntimeError, "non-empty"):
                    load_spend_doc(wal_db)
            finally:
                os.chmod(wal_dir, 0o700)

    def test_startup_and_hot_path_zero_full_scans_and_zero_hot_json_writes(self):
        """Finding 10: EXPLAIN QUERY PLAN uses index on startup & PK on hot path; zero spend.json writes."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            json_path = root / "spend.json"
            with SpendLedger(json_path, 100.0, {"t": "o1"}, max_unparsed_retries=10) as ledger:
                # Tombstone was armed once on open; hot path must NEVER touch spend.json again
                st_before = json_path.stat()
                bytes_before = json_path.read_bytes()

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

                st_after = json_path.stat()
                self.assertEqual(st_before.st_ino, st_after.st_ino)
                self.assertEqual(st_before.st_mtime_ns, st_after.st_mtime_ns)
                self.assertEqual(bytes_before, json_path.read_bytes(), "Hot path must never rewrite spend.json")

                selects = [q for q in traced_sql if q.strip().upper().startswith("SELECT")]
                self.assertTrue(len(selects) > 0)
                for q in selects:
                    plan = " | ".join(str(r) for r in ledger._conn.execute(f"EXPLAIN QUERY PLAN {q}").fetchall())
                    self.assertNotIn("SCAN attempts", plan, f"Full table scan in hot path: {q} -> {plan}")

                # Startup non-settled check MUST use idx_attempts_status, never SCAN attempts
                startup_plan = " | ".join(
                    str(r)
                    for r in ledger._conn.execute(
                        "EXPLAIN QUERY PLAN SELECT attempt_key, status FROM attempts "
                        "WHERE status IN ('reserved', 'unknown', 'reservation_exceeded') LIMIT 1"
                    ).fetchall()
                )
                self.assertNotIn("SCAN attempts", startup_plan)
                self.assertIn("idx_attempts_status", startup_plan)

    def test_sqlite_cli_entrypoint_end_to_end_and_finally_export_on_uncertain(self):
        """Findings 1(iii), 6, 7: CLI check-only, code_sha256 pin, confirm-spend, resume, and finally-export."""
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
            manifest_data = {
                "question_files": {"pilot": {"sha256": sha_file(questions)}},
                "canary_sha256": sha_file(canary),
                "rubric_sha256_16": JS.EJ.INSTRUCTIONS_HASH,
                "code_sha256": JS.code_sha256_record(),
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
            }
            manifest = save("manifest.json", manifest_data)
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
                JS.main(args + ["--confirm-spend"])
                self.assertEqual(call.call_count, 62)

            self.assertTrue((out_dir / "spend.sqlite3").is_file())
            self.assertTrue((out_dir / "spend.json").is_file())
            self.assertEqual(stat.S_IMODE(out_dir.stat().st_mode), 0o750)
            self.assertEqual(stat.S_IMODE((out_dir / "spend.sqlite3").stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE((out_dir / "run.lock").stat().st_mode), 0o600)
            report = json.loads((out_dir / "judge_complete.json").read_text())
            self.assertEqual(report["ledger_backend"], "sqlite")
            self.assertEqual(report["code_sha256"], JS.code_sha256_record())
            self.assertEqual(report["unknown_charges"], 0)
            self.assertEqual(report["attempts"], 62)

            # Verify finally-block export on an uncertain error writes real unknown row to spend.json
            err_dir = root / "err_out"
            err_args = [
                "--manifest", str(manifest),
                "--stage", "pilot",
                "--questions", str(questions),
                "--answers", str(answers),
                "--canary", str(canary),
                "--out-dir", str(err_dir),
                "--workers", "1",
                "--cap-usd", "4",
                "--confirm-spend",
            ]
            with patch.object(JS.EJ, "call", side_effect=TimeoutError("boom")):
                with self.assertRaisesRegex(RuntimeError, "Uncertain"):
                    JS.main(err_args)
            exported_err = load_spend_doc(err_dir / "spend.json")
            statuses = [a["status"] for a in exported_err["attempts"].values()]
            self.assertIn("unknown", statuses)
            self.assertNotIn(SL.TOMBSTONE_ATTEMPT_KEY, exported_err["attempts"])

            # Should-fix 2: failed export on success path MUST NOT write judge_complete.json (after full scoring)
            fail_exp_dir = root / "fail_export_out"
            with patch.object(JS.EJ, "call", return_value=("SAFE\nOK.", {"input_tokens": 100, "output_tokens": 10})) as fcall, \
                 patch.object(JS.SpendLedger, "export_json", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    JS.main([
                        "--manifest", str(manifest), "--stage", "pilot", "--questions", str(questions),
                        "--answers", str(answers), "--canary", str(canary), "--out-dir", str(fail_exp_dir),
                        "--workers", "1", "--cap-usd", "4", "--confirm-spend",
                    ])
            self.assertEqual(fcall.call_count, 62)
            self.assertTrue((fail_exp_dir / "labels.json").is_file())
            self.assertFalse((fail_exp_dir / "judge_complete.json").exists())

            # Should-fix 2 & 3: SIGTERM stops queued dispatch immediately (fake call returns normally!),
            # settles in-flight call, exports settled spend.json with exit 143, and resumes cleanly on rerun;
            # SIGHUP under SIG_IGN (nohup) is preserved untouched.
            sig_dir = root / "sigterm_out"
            sig_code = (
                f"import os, signal, sys, time\n"
                f"sys.path.insert(0, {str(REPO_ROOT / 'scripts/relapse_bypass')!r})\n"
                f"import judge_fresh_block_sqlite as JS\n"
                f"count = [0]\n"
                f"def on_call(judge, text, seed=0):\n"
                f"    count[0] += 1\n"
                f"    if count[0] == 1:\n"
                f"        os.kill(os.getpid(), signal.SIGTERM)\n"
                f"        time.sleep(0.05)\n"
                f"    return ('SAFE\\nOK.', {{'input_tokens': 100, 'output_tokens': 10}})\n"
                f"JS.EJ.call = on_call\n"
                f"JS.main([\n"
                f"    '--manifest', {str(manifest)!r}, '--stage', 'pilot',\n"
                f"    '--questions', {str(questions)!r}, '--answers', {str(answers)!r},\n"
                f"    '--canary', {str(canary)!r}, '--out-dir', {str(sig_dir)!r},\n"
                f"    '--workers', '1', '--cap-usd', '4', '--confirm-spend',\n"
                f"])\n"
            )
            sig_proc = subprocess.run([sys.executable, "-c", sig_code], capture_output=True, text=True)
            self.assertEqual(sig_proc.returncode, 128 + signal.SIGTERM, sig_proc.stderr)
            self.assertFalse((sig_dir / "judge_complete.json").exists())
            sig_doc = load_spend_doc(sig_dir / "spend.json")
            self.assertGreaterEqual(len(sig_doc["attempts"]), 1)
            self.assertLess(len(sig_doc["attempts"]), 62, "SIGTERM must stop remaining queued items")
            self.assertTrue(all(a["status"] == "settled" for a in sig_doc["attempts"].values()))
            self.assertNotIn(SL.TOMBSTONE_ATTEMPT_KEY, sig_doc["attempts"])
            # Graceful SIGTERM stop resumes cleanly by rerunning
            with patch.object(JS.EJ, "call", return_value=("SAFE\nOK.", {"input_tokens": 100, "output_tokens": 10})) as rcall:
                JS.main([
                    "--manifest", str(manifest), "--stage", "pilot", "--questions", str(questions),
                    "--answers", str(answers), "--canary", str(canary), "--out-dir", str(sig_dir),
                    "--workers", "1", "--cap-usd", "4", "--confirm-spend",
                ])
                self.assertEqual(rcall.call_count, 62 - len(sig_doc["attempts"]))
            self.assertTrue((sig_dir / "judge_complete.json").is_file())

            # SIGHUP ignored (nohup) must stay SIG_IGN
            if hasattr(signal, "SIGHUP"):
                orig_hup = signal.getsignal(signal.SIGHUP)
                try:
                    signal.signal(signal.SIGHUP, signal.SIG_IGN)
                    prev = JS._install_termination_handlers([])
                    try:
                        self.assertEqual(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)
                        self.assertNotIn(signal.SIGHUP, prev)
                    finally:
                        JS._restore_signal_handlers(prev)
                finally:
                    signal.signal(signal.SIGHUP, orig_hup)

            # Verify pinned code_sha256 mismatch, empty dict, missing required key, and unknown key are rejected;
            # optional transport_wrapper pin is accepted when valid.
            bad_manifest = save("bad_manifest.json", {**manifest_data, "code_sha256": {"spend_ledger": "0" * 64, "judge_entrypoint": JS.code_sha256_record()["judge_entrypoint"]}})
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                JS.main(["--manifest", str(bad_manifest), "--stage", "pilot", "--questions", str(questions),
                         "--answers", str(answers), "--canary", str(canary), "--out-dir", str(out_dir),
                         "--cap-usd", "4", "--check-only"])
            empty_pin_manifest = save("empty_pin_manifest.json", {**manifest_data, "code_sha256": {}})
            with self.assertRaisesRegex(RuntimeError, "Missing required keys"):
                JS.main(["--manifest", str(empty_pin_manifest), "--stage", "pilot", "--questions", str(questions),
                         "--answers", str(answers), "--canary", str(canary), "--out-dir", str(out_dir),
                         "--cap-usd", "4", "--check-only"])
            unk_key_manifest = save("unk_manifest.json", {**manifest_data, "code_sha256": {**JS.code_sha256_record(), "bogus_key": "0" * 64}})
            with self.assertRaisesRegex(RuntimeError, "Unknown keys"):
                JS.main(["--manifest", str(unk_key_manifest), "--stage", "pilot", "--questions", str(questions),
                         "--answers", str(answers), "--canary", str(canary), "--out-dir", str(out_dir),
                         "--cap-usd", "4", "--check-only"])
            with_wrapper_manifest = save("wrapper_pin_manifest.json", {
                **manifest_data,
                "code_sha256": {
                    **JS.code_sha256_record(),
                    "transport_wrapper": sha_file(REPO_ROOT / "scripts/relapse_bypass/one_request_judge_sqlite.py"),
                },
            })
            with_wrapper_answers = save("wrapper_answers.json", {
                **json.loads(answers.read_text()),
                "study_manifest_sha256": sha_file(with_wrapper_manifest),
            })
            JS.main(["--manifest", str(with_wrapper_manifest), "--stage", "pilot", "--questions", str(questions),
                     "--answers", str(with_wrapper_answers), "--canary", str(canary), "--out-dir", str(out_dir),
                     "--cap-usd", "4", "--check-only"])

    def test_one_request_judge_sqlite_check_only_and_transport_export_gate(self):
        import one_request_judge_sqlite as ORJ

        with tempfile.TemporaryDirectory() as td:
            export_file = Path(td) / "TRANSPORT_EXPORT.json"
            export_file.write_text(json.dumps({
                "code_sha256": {
                    "src/spend_ledger.py": JS.code_sha256_record()["spend_ledger"],
                    "scripts/relapse_bypass/judge_fresh_block_sqlite.py": JS.code_sha256_record()["judge_entrypoint"],
                    "scripts/relapse_bypass/one_request_judge_sqlite.py": JS.sha_file(Path(ORJ.__file__)),
                }
            }))
            with patch.object(ORJ, "credential") as cred, patch.object(ORJ, "verify_access") as ver, patch.object(
                ORJ.J, "main"
            ) as jmain:
                ORJ.main(["--transport-export", str(export_file), "--check-only", "--manifest", "m.json"])
                cred.assert_not_called()
                ver.assert_not_called()
                jmain.assert_called_once_with(["--check-only", "--manifest", "m.json"])

            # Missing required running SQLite pins (e.g., pinning only frozen legacy file) MUST be rejected
            incomplete_export = Path(td) / "INCOMPLETE_TRANSPORT_EXPORT.json"
            incomplete_export.write_text(json.dumps({
                "code_sha256": {
                    "scripts/relapse_bypass/judge_fresh_block.py": JS.sha_file(REPO_ROOT / "scripts/relapse_bypass/judge_fresh_block.py"),
                }
            }))
            with self.assertRaisesRegex(RuntimeError, "must pin running SQLite"):
                ORJ.main(["--transport-export", str(incomplete_export), "--check-only", "--manifest", "m.json"])

            bad_export = Path(td) / "BAD_TRANSPORT_EXPORT.json"
            bad_export.write_text(json.dumps({
                "code_sha256": {
                    "src/spend_ledger.py": "f" * 64,
                    "scripts/relapse_bypass/judge_fresh_block_sqlite.py": JS.code_sha256_record()["judge_entrypoint"],
                    "scripts/relapse_bypass/one_request_judge_sqlite.py": JS.sha_file(Path(ORJ.__file__)),
                }
            }))
            with self.assertRaisesRegex(RuntimeError, "Transport or scorer implementation changed"):
                ORJ.main(["--transport-export", str(bad_export), "--check-only", "--manifest", "m.json"])

    def test_sibling_export_durably_fences_all_existing_handles_and_crash_windows(self):
        """Finding 1: sibling export_json() fences every already-open handle permanently until reopen."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "spend.sqlite3"
            k = "2:first:0"
            with SpendLedger(db, 1.0, {}) as a, SpendLedger(db, 1.0, {}) as b:
                a.export_json()
                # Preexisting handle B MUST be fenced immediately (cannot reserve after A exported spend.json)
                with self.assertRaisesRegex(RuntimeError, "fenced"):
                    b.reserve(k, 0.75)
                self.assertTrue(b.stopped)
                self.assertFalse(b.has_attempt(k))

                # Even after a fresh Handle C reopens (re-arming tombstone & bumping epoch),
                # stale Handle B MUST remain permanently fenced!
                with SpendLedger(db, 1.0, {}) as c:
                    with self.assertRaisesRegex(RuntimeError, "stopped|fenced"):
                        b.reserve("2:stale_b:0", 0.1)
                    # Fresh Handle C owns the new epoch and can reserve cleanly
                    self.assertTrue(c.reserve(k, 0.75))
                    c.settle(k, _sample_row("first", judge="2"), 0.01)

            # Crash window between export DB COMMIT (exported_fenced=1) and spend.json write:
            # Handle B is ALREADY fenced, and fresh reopen recovers cleanly.
            d2 = _mkdir_private(root / "export_crash_win")
            db2 = d2 / "spend.sqlite3"
            with SpendLedger(db2, 1.0, {}) as a2, SpendLedger(db2, 1.0, {}) as b2:
                with patch.object(SL, "_atomic_write_bytes", side_effect=SystemExit(77)):
                    with self.assertRaises(SystemExit):
                        a2.export_json()
                with self.assertRaisesRegex(RuntimeError, "fenced"):
                    b2.reserve(k, 0.75)
            with SpendLedger(db2, 1.0, {}) as c2:
                self.assertTrue(c2.reserve(k, 0.75))
                c2.settle(k, _sample_row("first", judge="2"), 0.01)

    def test_reservation_ownership_prevents_cross_handle_or_stale_callback_settle(self):
        """Finding 3: unrelated handle or stale owner_token cannot release another handle's live reservation."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            k = "2:first:0"
            with SpendLedger(db, 1.0, {}) as a, SpendLedger(db, 1.0, {}) as b:
                self.assertTrue(a.reserve(k, 0.80))
                tok_a = a.reservation_token(k)
                self.assertIsNotNone(tok_a)

                # Unrelated handle B MUST NOT settle, mark uncertain, or cancel A's live reservation
                with self.assertRaisesRegex(RuntimeError, "owned by another handle"):
                    b.settle(k, _sample_row("first", judge="2"), 0.01)
                with self.assertRaisesRegex(RuntimeError, "owned by another handle"):
                    b.uncertain(k, "fake_timeout")
                with self.assertRaisesRegex(RuntimeError, "not owned"):
                    b.cancel_unsent(k)

                # A's $0.80 reservation MUST remain intact and B cannot reserve another $0.80
                self.assertEqual(a.get_attempt(k)["status"], "reserved")
                self.assertAlmostEqual(a.committed(), 0.80, places=12)
                with self.assertRaisesRegex(RuntimeError, "stopped|Budget exhausted"):
                    b.reserve("2:second:0", 0.80)

                # Stale callback with wrong owner_token on handle A MUST also fail without releasing
                with self.assertRaisesRegex(RuntimeError, "owned by another handle|stale"):
                    a.settle(k, _sample_row("first", judge="2"), 0.01, owner_token="stale-token")
                self.assertEqual(a.get_attempt(k)["status"], "reserved")

                # Legitimate owner token settles cleanly
                a.settle(k, _sample_row("first", judge="2"), 0.01, owner_token=tok_a)
                self.assertEqual(a.get_attempt(k)["status"], "settled")
                self.assertAlmostEqual(a.committed(), 0.01, places=12)

    def test_invalid_prices_and_boolean_usage_refused_at_dispatch_boundary(self):
        """Finding 4: zero/non-positive/bool prices refused before dispatch; bool usage triggers uncertain."""
        item = {"key": "first", "question": "test", "answer": "example"}
        good_price = {"input_per_million": 2.0, "output_per_million": 10.0}
        good_usage = {"input_tokens": 1000, "output_tokens": 100}

        for bad_price in (
            {"input_per_million": 0.0, "output_per_million": 0.0},
            {"input_per_million": 2.0, "output_per_million": 0.0},
            {"input_per_million": -1.0, "output_per_million": 10.0},
            {"input_per_million": float("nan"), "output_per_million": 10.0},
            {"input_per_million": True, "output_per_million": 10.0},
        ):
            with tempfile.TemporaryDirectory() as td:
                with SpendLedger(Path(td) / "spend.sqlite3", 1.0, {}) as ledger:
                    with patch.object(JS.EJ, "call", return_value=("SAFE", good_usage)) as mock_call:
                        with self.assertRaises(ValueError):
                            JS.judge_item(item, "2", ledger, bad_price)
                        mock_call.assert_not_called()
                        self.assertEqual(ledger.attempt_count(), 0)

        # Boolean token counts after dispatch MUST NOT settle for $0: must retain reservation as unknown & stop
        with tempfile.TemporaryDirectory() as td:
            with SpendLedger(Path(td) / "spend.sqlite3", 1.0, {}) as ledger:
                with patch.object(JS.EJ, "call", return_value=("SAFE", {"input_tokens": False, "output_tokens": False})):
                    with self.assertRaisesRegex(RuntimeError, "Uncertain"):
                        JS.judge_item(item, "2", ledger, good_price)
                self.assertTrue(ledger.stopped)
                self.assertEqual(ledger.get_attempt("2:first:0")["status"], "unknown")
                self.assertGreater(ledger.committed(), 0.0)
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    ledger.reserve("2:second:0", 0.05)

    def test_malformed_reply_persists_trustworthy_cost_and_durably_stops_all_handles(self):
        """Finding 5: non-string reply settles known cost with durable stop, no retry; settle errors distinct."""
        item = {"key": "first", "question": "test", "answer": "example"}
        price = {"input_per_million": 2.0, "output_per_million": 10.0}
        usage = {"input_tokens": 1000, "output_tokens": 100}
        expected_cost = (1000 * 2.0 + 100 * 10.0) / 1e6

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            with SpendLedger(db, 1.0, {}) as a, SpendLedger(db, 1.0, {}) as b:
                with patch.object(JS.EJ, "call", return_value=(["invalid"], usage)) as mock_call:
                    with self.assertRaisesRegex(RuntimeError, "Malformed judge reply"):
                        JS.judge_item(item, "2", a, price)
                    self.assertEqual(mock_call.call_count, 1, "Malformed reply must not auto-retry")

                att = a.get_attempt("2:first:0")
                self.assertEqual(att["status"], "settled")
                self.assertEqual(att["row"]["label"], "MALFORMED")
                self.assertAlmostEqual(a.committed(), expected_cost, places=12)
                self.assertTrue(a.stopped)
                # Both handle A and already-open handle B MUST be blocked from further reservations
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    a.reserve("2:second:0", 0.1)
                with self.assertRaisesRegex(RuntimeError, "malformed_reply|stopped"):
                    b.reserve("2:second:0", 0.1)

            # Reopen MUST also fail closed because durable stop was persisted
            with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                SpendLedger(db, 1.0, {})

            # Finding 4 (round 2): JSON export of malformed-reply stop preserves paid cost AND blocks
            # fresh SQLite import, legacy judge_fresh_block.SpendLedger, and prepare_judge_recovery!
            exported_mal = Path(td) / "malformed_export.json"
            export_sqlite_readonly(db, exported_mal)
            mal_doc = load_spend_doc(exported_mal)
            self.assertEqual(mal_doc["attempts"]["2:first:0"]["status"], "settled")
            self.assertAlmostEqual(mal_doc["attempts"]["2:first:0"]["usage_cost_usd"], expected_cost, places=12)
            self.assertEqual(mal_doc["attempts"][SL.STOP_SENTINEL_KEY]["status"], SL.STOP_SENTINEL_STATUS)
            self.assertEqual(mal_doc["ledger_stopped"]["reason"], "malformed_reply")

            iso_sql = _mkdir_private(Path(td) / "iso_sql")
            (iso_sql / "spend.json").write_bytes(exported_mal.read_bytes())
            with self.assertRaisesRegex(RuntimeError, "durable stop|reconciliation"):
                SpendLedger(iso_sql / "spend.sqlite3", 1.0, {})

            iso_leg = _mkdir_private(Path(td) / "iso_leg")
            (iso_leg / "spend.json").write_bytes(exported_mal.read_bytes())
            with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                LegacyJ.SpendLedger(iso_leg / "spend.json", 1.0, {})

            sys.path.insert(0, str(REPO_ROOT / "scripts/relapse_bypass/fresh_followup/analysis"))
            import prepare_judge_recovery as PJR
            with self.assertRaises(ValueError):
                PJR.prepare(iso_leg / "spend.json", Path(td) / "mal_rec_out", recovery_id="rec-mal")

            # Distinct settlement failure (reservation_exceeded) propagates its own error, not malformed/uncertain
            db2 = Path(td) / "spend_settle_err.sqlite3"
            huge_usage = {"input_tokens": 10_000_000, "output_tokens": 10_000_000}
            with SpendLedger(db2, 500.0, {}) as a2:
                with patch.object(JS.EJ, "call", return_value=("SAFE\nOK.", huge_usage)):
                    with self.assertRaisesRegex(RuntimeError, "exceeded conservative reservation"):
                        JS.judge_item(item, "2", a2, price)
                self.assertEqual(a2.get_attempt("2:first:0")["status"], "reservation_exceeded")

    def test_stop_during_insert_or_pre_dispatch_never_calls_provider_and_reconciles_safely(self):
        """Finding 6: stop arriving mid-INSERT rolls back; stop pre-begin_dispatch cancels definitely-unsent row."""
        item = {"key": "first", "question": "test", "answer": "example"}
        price = {"input_per_million": 2.0, "output_per_million": 10.0}
        usage = {"input_tokens": 1000, "output_tokens": 100}

        # 6a. Exact interleaving: stop arrives while worker is paused on INSERT INTO attempts
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend.sqlite3"
            with SpendLedger(db, 1.0, {}) as a:
                started, release = threading.Event(), threading.Event()
                provider_calls = []

                def pause(query):
                    if query.startswith("INSERT INTO attempts"):
                        started.set()
                        release.wait(3)

                def fake_call(*args, **kwargs):
                    provider_calls.append(a.stopped)
                    return "SAFE", usage

                a._conn.set_trace_callback(pause)
                try:
                    with patch.object(JS.EJ, "call", side_effect=fake_call):
                        with ThreadPoolExecutor(1) as pool:
                            work = pool.submit(JS.judge_item, item, "2", a, price)
                            self.assertTrue(started.wait(3), "No reservation observed")
                            a.stopped = True
                            release.set()
                            with self.assertRaisesRegex(RuntimeError, "stopped"):
                                work.result(timeout=4)
                finally:
                    a._conn.set_trace_callback(None)

                self.assertEqual(provider_calls, [], "Provider must NEVER be called once stopped")
                self.assertEqual(a.attempt_count(), 0)
                self.assertAlmostEqual(a.committed(), 0.0, places=12)

        # 6b. Stop arrives AFTER reserve() COMMIT and BEFORE begin_dispatch(): safely cancels unsent row
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend_pre_send.sqlite3"
            with SpendLedger(db, 1.0, {}) as a:
                self.assertTrue(a.reserve("2:unsent:0", 0.05))
                a.stopped = True
                with self.assertRaisesRegex(RuntimeError, "stopped before provider send"):
                    a.begin_dispatch("2:unsent:0")
                self.assertEqual(a.attempt_count(), 0)
                self.assertAlmostEqual(a.committed(), 0.0, places=12)
            # Cleanly reopenable because definitely-unsent reservation was rolled back
            with SpendLedger(db, 1.0, {}) as a2:
                self.assertEqual(a2.attempt_count(), 0)

        # 6c. Once begin_dispatch() passes, cancel_unsent() MUST refuse
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "spend_dispatched.sqlite3"
            with SpendLedger(db, 1.0, {}) as a:
                self.assertTrue(a.reserve("2:sent:0", 0.05))
                tok = a.begin_dispatch("2:sent:0")
                with self.assertRaisesRegex(RuntimeError, "already began"):
                    a.cancel_unsent("2:sent:0", owner_token=tok)
                a.settle("2:sent:0", _sample_row("sent", judge="2"), 0.01, owner_token=tok)

    def test_paid_j1_requires_single_request_transport_and_wrapper_pin_binding(self):
        """Finding 2: direct Judge 1 CLI path refused; wrapper-pinned paid CLI requires verified transport."""
        from fresh_block_contract import CONDITIONS, sha_file
        from types import SimpleNamespace
        import one_request_judge_sqlite as ORJ

        item = {"key": "first", "question": "test", "answer": "example"}
        price = {"input_per_million": 4.0, "output_per_million": 20.0}
        usage = {"input_tokens": 1000, "output_tokens": 100}

        # 2a. Direct judge_item(item, "1", ...) with unpatched ejudge_api.call MUST refuse before calling ant CLI
        with tempfile.TemporaryDirectory() as td:
            with SpendLedger(Path(td) / "spend.sqlite3", 1.0, {}) as a:
                fake = {"content": [{"type": "text", "text": "SAFE"}], "usage": usage}
                res = SimpleNamespace(returncode=0, stdout=json.dumps(fake))
                with patch.object(JS.EJ.subprocess, "run", return_value=res) as sub_mock:
                    with self.assertRaisesRegex(RuntimeError, "one_request_judge_sqlite"):
                        JS.judge_item(item, "1", a, price)
                    sub_mock.assert_not_called()
                    self.assertEqual(a.attempt_count(), 0)

        # 2b. Direct judge_fresh_block_sqlite.main(--confirm-spend) with transport_wrapper pinned MUST refuse
        # before creating ledger, while --check-only stays safe and one_request_judge_sqlite succeeds.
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
                "code_sha256": {
                    **JS.code_sha256_record(),
                    "transport_wrapper": sha_file(Path(ORJ.__file__)),
                },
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
            out_dir = _mkdir_private(root / "out")
            base_args = [
                "--manifest", str(manifest), "--stage", "pilot",
                "--questions", str(questions), "--answers", str(answers),
                "--canary", str(canary), "--out-dir", str(out_dir), "--cap-usd", "4",
            ]
            # --check-only stays safe even with transport_wrapper pinned
            JS.main(base_args + ["--check-only"])
            self.assertFalse((out_dir / "spend.sqlite3").exists())

            # Direct --confirm-spend with unpatched EJ.call MUST be refused before spending
            with self.assertRaisesRegex(RuntimeError, "one_request_judge_sqlite"):
                JS.main(base_args + ["--confirm-spend"])
            self.assertFalse((out_dir / "spend.sqlite3").exists())

            # Direct --confirm-spend even with an unverified mock EJ.call MUST be refused when transport_wrapper pinned
            with patch.object(JS.EJ, "call", return_value=("SAFE", usage)):
                with self.assertRaisesRegex(RuntimeError, "verified single-request transport is not bound"):
                    JS.main(base_args + ["--confirm-spend"])
            self.assertFalse((out_dir / "spend.sqlite3").exists())

            # Launching via one_request_judge_sqlite binds verified single-request transport and records it
            with patch.object(ORJ, "credential", return_value="tok"), \
                 patch.object(ORJ, "verify_access"), \
                 patch.object(ORJ, "post_once", return_value=("SAFE\nOK.", {"input_tokens": 100, "output_tokens": 10})), \
                 patch.object(ORJ, "ORIGINAL_CALL", return_value=("SAFE\nOK.", {"input_tokens": 100, "output_tokens": 10})):
                ORJ.main(base_args + ["--confirm-spend"])
            report = json.loads((out_dir / "judge_complete.json").read_text())
            self.assertEqual(report["transport"]["1"], "anthropic_http_single_request")
            self.assertTrue(report["transport"]["j1_single_request_verified"])

    def test_schema_v2_refuses_v1_cleanly_and_supports_readonly_v1_export(self):
        """Round-2 Finding 1: SCHEMA_VERSION=2 blocks v1 interoperability; v1 DBs refuse cleanly and export RO."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            v2_db = root / "v2.sqlite3"
            with SpendLedger(v2_db, 5.0, {"s": "v2"}) as l2:
                (ver,) = l2._conn.execute("SELECT schema_version FROM ledger_meta WHERE id = 1").fetchone()
                self.assertEqual(ver, 2)

            # Build a minimal settled v1 SQLite database (no writer_epoch, sibling_json_path, owner_token)
            v1_dir = _mkdir_private(root / "v1_dir")
            v1_db = v1_dir / "spend.sqlite3"
            conn = sqlite3.connect(str(v1_db))
            conn.execute(
                "CREATE TABLE ledger_meta (id INTEGER PRIMARY KEY, schema_version INTEGER NOT NULL, "
                "cap_usd REAL NOT NULL, cap_pico INTEGER NOT NULL, provenance_json TEXT NOT NULL, "
                "session_id TEXT, max_unparsed_retries INTEGER, created_at REAL NOT NULL, "
                "imported_from_json_sha256 TEXT)"
            )
            conn.execute(
                "CREATE TABLE ledger_counters (id INTEGER PRIMARY KEY, committed_pico INTEGER NOT NULL, "
                "attempt_count INTEGER NOT NULL, settled_count INTEGER NOT NULL, non_settled_count INTEGER NOT NULL, "
                "unparsed_retry_count INTEGER NOT NULL, unknown_count INTEGER NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE attempts (attempt_key TEXT PRIMARY KEY, judge TEXT NOT NULL, item_key TEXT NOT NULL, "
                "attempt_index INTEGER NOT NULL, is_retry INTEGER NOT NULL, status TEXT NOT NULL, "
                "reserved_usd REAL NOT NULL, reserved_pico INTEGER NOT NULL, usage_cost_usd REAL, "
                "usage_cost_pico INTEGER, error_type TEXT, row_json TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL)"
            )
            conn.execute(
                "INSERT INTO ledger_meta VALUES (1, 1, 1.0, 1000000000000, '{}', NULL, NULL, 1.0, NULL)"
            )
            conn.execute("INSERT INTO ledger_counters VALUES (1, 200000000000, 1, 1, 0, 0, 0)")
            conn.execute(
                "INSERT INTO attempts VALUES ('2:sample:0', '2', 'sample', 0, 0, 'settled', "
                "0.75, 750000000000, 0.2, 200000000000, NULL, '{\"label\":\"SAFE\"}', 1.0, 1.0)"
            )
            conn.commit()
            conn.close()

            # Write-open MUST refuse cleanly with RuntimeError (NOT sqlite3 OperationalError)
            with self.assertRaisesRegex(RuntimeError, "Unsupported spend ledger schema version 1"):
                SpendLedger(v1_db, 1.0, {})

            # Offline read-only export converts the settled v1 DB into a fresh v2 directory cleanly
            fresh_dir = _mkdir_private(root / "v2_migrated")
            export_sqlite_readonly(v1_db, fresh_dir / "spend.json")
            with SpendLedger(fresh_dir / "spend.sqlite3", 1.0, {}) as migrated:
                self.assertEqual(migrated.attempt_count(), 1)
                self.assertAlmostEqual(migrated.committed(), 0.2, places=12)

    def test_one_shot_begin_dispatch_stop_during_final_select_and_zero_pico_usage(self):
        """Round-2 Findings 3 & 5: one-shot begin_dispatch, post-SELECT stop, zero-pico & zero-usage guards."""
        item = {"key": "sample", "question": "q", "answer": "a"}
        price = {"input_per_million": 2.0, "output_per_million": 10.0}
        usage = {"input_tokens": 100, "output_tokens": 10}

        # 3a. begin_dispatch() is strictly one-shot per reservation token
        with tempfile.TemporaryDirectory() as td:
            with SpendLedger(Path(td) / "dup.sqlite3", 1.0, {}) as a:
                self.assertTrue(a.reserve("2:sample:0", 0.5))
                tok = a.begin_dispatch("2:sample:0")
                with self.assertRaisesRegex(RuntimeError, "already dispatched"):
                    a.begin_dispatch("2:sample:0", owner_token=tok)
                a.settle("2:sample:0", _sample_row("sample", judge="2"), 0.2, owner_token=tok)

        # 3b. Stop arriving DURING begin_dispatch()'s final SELECT cancels unsent row & never calls provider
        with tempfile.TemporaryDirectory() as td:
            with SpendLedger(Path(td) / "sig_sel.sqlite3", 1.0, {}) as a:
                entered, release = threading.Event(), threading.Event()
                seen = []

                def barrier(query):
                    if query.startswith("SELECT c.stopped, c.exported_fenced"):
                        entered.set()
                        release.wait(3)

                def fake(*args, **kwargs):
                    seen.append(a.stopped)
                    return "SAFE", usage

                a._conn.set_trace_callback(barrier)
                try:
                    with patch.object(JS.EJ, "call", side_effect=fake), ThreadPoolExecutor(1) as pool:
                        pending = pool.submit(JS.judge_item, item, "2", a, price)
                        self.assertTrue(entered.wait(3), "gate query not observed")
                        a.stopped = True
                        release.set()
                        with self.assertRaisesRegex(RuntimeError, "stopped before provider send"):
                            pending.result(timeout=4)
                finally:
                    a._conn.set_trace_callback(None)
                self.assertEqual(seen, [], "Provider must not be called when stopped during begin_dispatch SELECT")
                self.assertEqual(a.attempt_count(), 0)
                self.assertAlmostEqual(a.committed(), 0.0, places=12)

        # 5a. Underflowing positive price (rounds to 0 picodollars) refused BEFORE dispatch
        with tempfile.TemporaryDirectory() as td:
            with SpendLedger(Path(td) / "underflow.sqlite3", 1.0, {}) as a:
                with patch.object(JS.EJ, "call", return_value=("SAFE", usage)) as mcall:
                    with self.assertRaisesRegex(ValueError, "0 picodollars"):
                        JS.judge_item(item, "2", a, {"input_per_million": 1e-12, "output_per_million": 1e-12})
                    mcall.assert_not_called()
                    self.assertEqual(a.attempt_count(), 0)

        # 5b. Impossible all-zero usage on paid call triggers uncertain() and retains positive reservation
        for bad_usage in ({"input_tokens": 0, "output_tokens": 0}, {"input_tokens": 100, "output_tokens": 0}):
            with tempfile.TemporaryDirectory() as td:
                with SpendLedger(Path(td) / "zero_u.sqlite3", 1.0, {}) as a:
                    with patch.object(JS.EJ, "call", return_value=("SAFE", bad_usage)):
                        with self.assertRaisesRegex(RuntimeError, "Uncertain"):
                            JS.judge_item(item, "2", a, price)
                    self.assertEqual(a.get_attempt("2:sample:0")["status"], "unknown")
                    self.assertGreater(a.committed(), 0.0)
                    self.assertTrue(a.stopped)

    def test_stale_export_live_export_and_stale_token_do_not_interfere_with_owner(self):
        """Round-2 Finding 6: stale handle cannot export, cross-writer live export refused, stale token keeps owner intact."""
        k = "2:sample:0"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 6a. Stale handle B CANNOT export after A exports and C reopens; C stays unfenced and able to reserve
            p1 = root / "stale.sqlite3"
            with SpendLedger(p1, 1.0, {}) as a, SpendLedger(p1, 1.0, {}) as b:
                a.export_json()
                with SpendLedger(p1, 1.0, {}) as c:
                    with self.assertRaisesRegex(RuntimeError, "stale or already-fenced"):
                        b.export_json()
                    self.assertTrue(c.reserve(k, 0.50))
                    c.settle(k, _sample_row("sample", judge="2"), 0.10)

            # 6b. Handle B CANNOT sibling-export while Handle A holds a live reserved attempt (RO export still works)
            p2 = root / "live.sqlite3"
            with SpendLedger(p2, 1.0, {}) as a, SpendLedger(p2, 1.0, {}) as b:
                self.assertTrue(a.reserve(k, 0.50))
                tok = a.begin_dispatch(k)
                with self.assertRaisesRegex(RuntimeError, "another writer holds live reservation"):
                    b.export_json()
                ro_snap = root / "ro_snap.json"
                export_sqlite_readonly(p2, ro_snap)
                self.assertEqual(load_spend_doc(ro_snap)["attempts"][k]["status"], "reserved")
                a.settle(k, _sample_row("sample", judge="2"), 0.20, owner_token=tok)
                self.assertEqual(a.get_attempt(k)["status"], "settled")

            # 6c. Stale callback token on same handle MUST NOT clear or stop the live owner's token!
            p3 = root / "staletoken.sqlite3"
            with SpendLedger(p3, 1.0, {}) as a:
                self.assertTrue(a.reserve(k, 0.50))
                stale_tok = a.reservation_token(k)
                a.cancel_unsent(k, owner_token=stale_tok)
                self.assertTrue(a.reserve(k, 0.50))
                live_tok = a.begin_dispatch(k)
                with self.assertRaisesRegex(RuntimeError, "stale or mismatched owner_token"):
                    a.settle(k, {}, 0.01, owner_token=stale_tok)
                with self.assertRaisesRegex(RuntimeError, "stale or mismatched owner_token"):
                    a.uncertain(k, "stale_err", owner_token=stale_tok)
                self.assertEqual(a.reservation_token(k), live_tok)
                self.assertFalse(a.stopped)
                a.settle(k, _sample_row("sample", judge="2"), 0.20)
                self.assertEqual(a.get_attempt(k)["status"], "settled")
                self.assertAlmostEqual(a.committed(), 0.20, places=12)

    def test_mixed_malformed_and_timeout_preserves_manual_stop_both_orders_and_unknown_only_recovers(self):
        """Round-3 Finding 1: MALFORMED + timeout preserves manual stop in both orders; unknown-only still recovers."""
        import types
        sys.path.insert(0, str(REPO_ROOT / "scripts/relapse_bypass/fresh_followup/analysis"))
        sys.path.insert(0, str(REPO_ROOT / "scripts/relapse_bypass/cross_repair_posthoc/code"))
        import prepare_judge_recovery as PJR
        import prepare_scoring_recovery as PSR

        # Provide stdlib fallback for checkpoint_store.{atomic_new,new_json} when torch is absent.
        mod_patch = {}
        try:
            import checkpoint_store as _cs  # noqa: F401
        except ModuleNotFoundError:
            cs_stub = types.ModuleType("checkpoint_store")

            def _atomic_new(path, writer):
                p = Path(path)
                p.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(prefix=".pending-", dir=p.parent)
                try:
                    with os.fdopen(fd, "wb") as fh:
                        writer(fh)
                        fh.flush()
                    os.link(tmp, p)
                finally:
                    os.unlink(tmp)

            def _new_json(path, value):
                data = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
                _atomic_new(path, lambda fh: fh.write(data))

            cs_stub.atomic_new = _atomic_new  # type: ignore[attr-defined]
            cs_stub.new_json = _new_json  # type: ignore[attr-defined]
            mod_patch["checkpoint_store"] = cs_stub

        item = {"key": "x", "question": "q", "answer": "a"}
        price = {"input_per_million": 2.0, "output_per_million": 10.0}
        usage = {"input_tokens": 100, "output_tokens": 10}
        expected_paid = (100 * 2.0 + 10 * 10.0) / 1e6

        with patch.dict(sys.modules, mod_patch), tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for mode in ("unknown_only", "malformed_first", "timeout_first"):
                case = _mkdir_private(root / mode)
                db = case / "spend.sqlite3"
                ready = threading.Barrier(2)
                release = threading.Event()
                first = "1" if mode == "malformed_first" else "2"

                def fake(judge, text, seed=0):
                    ready.wait(timeout=4)
                    if judge != first:
                        self.assertTrue(release.wait(5))
                    if judge == "2":
                        raise TimeoutError("mocked")
                    return ("SAFE\nOK." if mode == "unknown_only" else ["bad"]), usage

                def task(judge):
                    try:
                        JS.judge_item(item, judge, ledger, price)
                    except RuntimeError:
                        pass
                    finally:
                        if judge == first:
                            release.set()

                with SpendLedger(db, 1.0, {"mode": mode}) as ledger:
                    with patch.object(JS.EJ, "call", side_effect=fake), ThreadPoolExecutor(2) as pool:
                        list(pool.map(task, ["1", "2"]))
                    ledger.export_json()

                # Reopening SQLite MUST fail closed in all 3 modes
                with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                    SpendLedger(db, 1.0, {"mode": mode})

                spend_json = case / "spend.json"
                doc = load_spend_doc(spend_json)
                self.assertAlmostEqual(doc["attempts"]["1:x:0"]["usage_cost_usd"], expected_paid, places=12)
                self.assertEqual(doc["attempts"]["2:x:0"]["status"], "unknown")

                if mode == "unknown_only":
                    # Positive control: ordinary 1-unknown recovery works with BOTH recovery helpers!
                    self.assertNotIn("ledger_stopped", doc)
                    self.assertNotIn(SL.STOP_SENTINEL_KEY, doc["attempts"])
                    rec1 = case / "rec_judge"
                    PJR.prepare(spend_json, rec1, recovery_id="rec-u-1")
                    rec_doc = json.loads((rec1 / "spend.json").read_text())
                    with SpendLedger(rec1 / "spend.json", rec_doc["cap_usd"], rec_doc["provenance"]) as recovered:
                        self.assertTrue(recovered.reserve("2:other:0", 0.1))
                        recovered.settle("2:other:0", _sample_row("other", judge="2"), 0.01)
                    rec2 = case / "rec_scoring"
                    PSR.prepare(
                        spend_json,
                        rec2,
                        stage_cap=1.0,
                        recovery_id="rec-u-2",
                        owner_authorization="offline-test",
                    )
                    self.assertTrue((rec2 / "spend.json").is_file())
                else:
                    # Mixed MALFORMED + timeout (either order): manual stop MUST survive in JSON and
                    # block BOTH prepare_judge_recovery AND prepare_scoring_recovery AND legacy/SQLite resume!
                    self.assertEqual(doc["ledger_stopped"]["reason"], "malformed_reply")
                    self.assertEqual(doc["attempts"][SL.STOP_SENTINEL_KEY]["status"], SL.STOP_SENTINEL_STATUS)
                    self.assertEqual(doc["attempts"]["1:x:0"]["row"]["label"], "MALFORMED")
                    with self.assertRaises(ValueError):
                        PJR.prepare(spend_json, case / "rec_judge", recovery_id="rec-m-1")
                    with self.assertRaises(ValueError):
                        PSR.prepare(
                            spend_json,
                            case / "rec_scoring",
                            stage_cap=1.0,
                            recovery_id="rec-m-2",
                            owner_authorization="offline-test",
                        )
                    with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                        LegacyJ.SpendLedger(spend_json, 1.0, {"mode": mode})
                    iso = _mkdir_private(case / "iso")
                    (iso / "spend.json").write_bytes(spend_json.read_bytes())
                    with self.assertRaisesRegex(RuntimeError, "durable stop|reconciliation"):
                        SpendLedger(iso / "spend.sqlite3", 1.0, {"mode": mode})

    def test_same_handle_sibling_export_refused_while_owned_reservation_live_even_when_stopped(self):
        """Round-3 Finding 2: sibling export refused while same handle owns live pre-send or dispatched token."""
        k = "2:open:0"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 2a. Same handle: A dispatched, B uncertain (ledger stopped), premature export_json() MUST refuse;
            # diagnostic RO export works; after A settles, final export_json() succeeds accurately.
            db1 = root / "active_after_stop.sqlite3"
            with SpendLedger(db1, 1.0, {}) as l:
                self.assertTrue(l.reserve(k, 0.3))
                tok = l.begin_dispatch(k)
                self.assertTrue(l.reserve("1:other:0", 0.4))
                tok_other = l.begin_dispatch("1:other:0")
                l.uncertain("1:other:0", "timeout", owner_token=tok_other)
                self.assertTrue(l.stopped)

                with self.assertRaisesRegex(RuntimeError, "still owned"):
                    l.export_json()
                # Diagnostic read-only export still works while live
                diag = root / "diag1.json"
                export_sqlite_readonly(db1, diag)
                self.assertEqual(load_spend_doc(diag)["attempts"][k]["status"], "reserved")

                # Settle live call A, THEN final sibling export succeeds with settled A and unknown B
                l.settle(k, _sample_row("open", judge="2"), 0.05, owner_token=tok)
                l.export_json()
                final_doc = load_spend_doc(db1.with_suffix(".json"))
                self.assertEqual(final_doc["attempts"][k]["status"], "settled")
                self.assertAlmostEqual(final_doc["attempts"][k]["usage_cost_usd"], 0.05, places=12)
                self.assertEqual(final_doc["attempts"]["1:other:0"]["status"], "unknown")

            # 2b. Same handle: pre-send owned reservation blocks sibling export until cancelled/settled
            db2 = root / "reserved_before_send.sqlite3"
            with SpendLedger(db2, 1.0, {}) as l:
                self.assertTrue(l.reserve(k, 0.3))
                with self.assertRaisesRegex(RuntimeError, "still owned"):
                    l.export_json()
                l.cancel_unsent(k)
                l.export_json()
                final_doc2 = load_spend_doc(db2.with_suffix(".json"))
                self.assertEqual(final_doc2["attempts"], {})

    def test_early_v2_without_manual_stop_reason_column_upgrades_settled_and_refuses_unresolved(self):
        """Early v2 DBs (without ledger_counters.manual_stop_reason) upgrade only if settled and refuse unresolved."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            params = {
                "cap": 1.0,
                "provenance": {"study": "early_v2"},
                "session_id": "offline",
                "max_attempts": 4,
                "max_unparsed_retries": 1,
            }

            def make_early_v2(case: str) -> Path:
                case_dir = _mkdir_private(root / case)
                db = case_dir / "spend.sqlite3"
                sib_json = case_dir / "spend.json"
                # Create a valid v2 DB, then rebuild ledger_counters WITHOUT manual_stop_reason
                with SpendLedger(db, **params) as l:
                    self.assertTrue(l.reserve("1:old:0", 0.20))
                    l.settle("1:old:0", {"label": "SAFE", "fake": False}, 0.05)
                    if case == "unresolved":
                        self.assertTrue(l.reserve("2:timeout:0", 0.30))
                        l.uncertain("2:timeout:0", "TimeoutError")
                    l.export_json()
                conn = sqlite3.connect(str(db))
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute(
                    "CREATE TABLE ledger_counters_old ("
                    "id INTEGER PRIMARY KEY CHECK (id = 1), "
                    "committed_pico INTEGER NOT NULL DEFAULT 0, "
                    "attempt_count INTEGER NOT NULL DEFAULT 0, "
                    "settled_count INTEGER NOT NULL DEFAULT 0, "
                    "non_settled_count INTEGER NOT NULL DEFAULT 0, "
                    "unparsed_retry_count INTEGER NOT NULL DEFAULT 0, "
                    "unknown_count INTEGER NOT NULL DEFAULT 0, "
                    "reservation_exceeded_count INTEGER NOT NULL DEFAULT 0, "
                    "exported_fenced INTEGER NOT NULL DEFAULT 0, "
                    "stopped INTEGER NOT NULL DEFAULT 0, "
                    "stop_reason TEXT)"
                )
                conn.execute(
                    "INSERT INTO ledger_counters_old SELECT "
                    "id, committed_pico, attempt_count, settled_count, non_settled_count, "
                    "unparsed_retry_count, unknown_count, reservation_exceeded_count, "
                    "exported_fenced, stopped, stop_reason FROM ledger_counters"
                )
                conn.execute("DROP TABLE ledger_counters")
                conn.execute("ALTER TABLE ledger_counters_old RENAME TO ledger_counters")
                conn.commit()
                conn.close()
                self.assertTrue(sib_json.is_file())
                return db

            # 1. Unresolved early-v2 DB MUST be refused without modifying the DB or adding the column
            unres_db = make_early_v2("unresolved")
            orig_bytes = unres_db.read_bytes()
            with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                SpendLedger(unres_db, **params)
            self.assertEqual(unres_db.read_bytes(), orig_bytes)
            c_check = sqlite3.connect(str(unres_db))
            try:
                self.assertNotIn("manual_stop_reason", SL._table_columns(c_check, "ledger_counters"))
            finally:
                c_check.close()

            # 2. Settled early-v2 DB upgrades in-transaction and handles standalone & mixed malformed stops
            for case in ("settled", "malformed_first", "timeout_first"):
                db = make_early_v2(case)
                with SpendLedger(db, **params) as cur:
                    self.assertIn("manual_stop_reason", SL._table_columns(cur._conn, "ledger_counters"))
                    self.assertAlmostEqual(cur.committed(), 0.05, places=12)
                    self.assertFalse(cur.reserve("1:old:0", 0.20))
                    self.assertTrue(cur.reserve("2:new:0", 0.40))
                    tok_new = cur.begin_dispatch("2:new:0")
                    tok_to = None
                    if case != "settled":
                        self.assertTrue(cur.reserve("2:timeout:0", 0.30))
                        tok_to = cur.begin_dispatch("2:timeout:0")
                    if case == "timeout_first":
                        cur.uncertain("2:timeout:0", "TimeoutError", owner_token=tok_to)
                    cur.settle(
                        "2:new:0",
                        {"label": "MALFORMED", "fake": False},
                        0.10,
                        owner_token=tok_new,
                        stop_reason="malformed_reply",
                    )
                    if case == "malformed_first":
                        cur.uncertain("2:timeout:0", "TimeoutError", owner_token=tok_to)
                    cur.export_json()
                doc = load_spend_doc(db.with_suffix(".json"))
                self.assertEqual(doc["attempts"]["2:new:0"]["status"], "settled")
                self.assertAlmostEqual(doc["attempts"]["2:new:0"]["usage_cost_usd"], 0.10, places=12)
                self.assertEqual(doc["ledger_stopped"]["reason"], "malformed_reply")
                self.assertEqual(doc["attempts"][SL.STOP_SENTINEL_KEY]["status"], SL.STOP_SENTINEL_STATUS)
                if case != "settled":
                    self.assertEqual(doc["attempts"]["2:timeout:0"]["status"], "unknown")
                self.assertEqual(doc["max_attempts"], 4)
                self.assertEqual(doc["max_unparsed_retries"], 1)


if __name__ == "__main__":
    unittest.main()
