"""SQLite-backed durable pre-dispatch SpendLedger for metered LLM judge runs.

Drop-in replacement for the legacy whole-file JSON SpendLedger that avoids
O(N) whole-history scans and twice-per-call multi-megabyte JSON rewrites while
preserving strict spend safety invariants:

- Provenance, optional session_id, budget cap, and persisted retry/attempt
  ceiling checks on open/resume (ceilings cannot be silently relaxed).
- Durable pre-dispatch reservation and atomic settlement via SQLite WAL +
  PRAGMA synchronous=FULL + BEGIN IMMEDIATE transactions.
- Cross-handle durable fail-closed stop: once any handle records an ``unknown``
  or ``reservation_exceeded`` attempt, every other open handle sees the durable
  stop transactionally in O(1) before dispatching any new request.
- Cross-format split-brain protection: resolves sibling ``<stem>.json`` by
  default, rejects conflicting ``.sqlite3``/``.sqlite``/``.db`` siblings,
  validates schema existence via ``ledger_meta`` (not file size), preserves
  original legacy bytes in ``<stem>.json.pre-sqlite`` (0400), persists extra
  top-level legacy keys (such as ``recovery``) verbatim, arms a legacy-schema
  tombstone in ``<stem>.json`` so pinned legacy scripts fail closed, and
  verifies the sibling JSON SHA-256 on every open and export.
- O(1) per-call reserve/settle/uncertain/committed/unparsed_retry_count and
  O(1) point lookups on ``ledger.doc["attempts"][key]`` (zero whole-history
  table scans or JSON rewrites on the hot path).
- Exact integer picodollar accounting (1 USD = 10^12 picodollars) to eliminate
  cumulative floating-point drift across tens of thousands of calls.
- Concurrent worker deduplication with bounded wait timeout, self-deadlock
  prevention, and ``finally``-guaranteed waiter release on ``settle`` /
  ``uncertain`` errors (including JSON serialization errors).
- Non-destructive directory creation: refuses group/world-writable parent
  directories instead of silently ``chmod``-ing preexisting dirs; newly created
  directories receive 0700 and DB/sidecar/lock/exported JSON files receive 0600.
- Safe read-only inspection via ``load_spend_doc()`` (escaped file URI +
  ``immutable=1`` fallback) and a read-only CLI export command:
  ``python3 src/spend_ledger.py export <spend.sqlite3> <dest.json>``.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple


SCHEMA_VERSION = 1
PICO_PER_USD = 1_000_000_000_000  # 10^12 picodollars per USD
EPS_PICO = 1_000                  # 1e-9 USD tolerance (matches legacy 1e-9)
SQLITE_SUFFIXES = (".sqlite3", ".sqlite", ".db")
NON_SETTLED_STATUSES = ("reserved", "unknown", "reservation_exceeded")
KNOWN_TOP_LEVEL_KEYS = frozenset({
    "cap_usd",
    "provenance",
    "attempts",
    "session_id",
    "max_unparsed_retries",
    "max_attempts",
})
TOMBSTONE_ATTEMPT_KEY = "__sqlite_ledger_active__"
DEFAULT_INFLIGHT_WAIT_TIMEOUT_S = 300.0

_INIT_LOCKS_GUARD = threading.Lock()
_INIT_THREAD_LOCKS: Dict[str, threading.Lock] = {}


def _to_pico(usd: float, *, allow_zero: bool = True) -> int:
    if isinstance(usd, bool) or not isinstance(usd, (int, float)):
        raise ValueError(f"Expected numeric USD value, got {usd!r}")
    val = float(usd)
    if not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
        raise ValueError(f"Invalid USD value: {usd!r}")
    return int(round(val * PICO_PER_USD))


def _from_pico(pico: int) -> float:
    return float(pico) / float(PICO_PER_USD)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tighter_limit(a: Optional[int], b: Optional[int]) -> Optional[int]:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def _parse_attempt_key(key: str) -> Tuple[str, str, int, int]:
    """Extract (judge, item_key, attempt_index, is_retry) matching legacy ``endswith(':1')`` retry semantics."""
    if not isinstance(key, str) or not key:
        raise ValueError(f"Invalid attempt key: {key!r}")
    parts = key.split(":")
    judge = parts[0]
    item_key = parts[1] if len(parts) >= 2 else key
    attempt_index = 0
    if len(parts) >= 3:
        try:
            attempt_index = int(parts[-1])
        except ValueError:
            attempt_index = 0
    is_retry = 1 if key.endswith(":1") else 0
    return judge, item_key, attempt_index, is_retry


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _fsync_file(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _check_dir_not_group_or_world_writable(directory: Path) -> None:
    """Refuse group- or world-writable directories so untrusted writers cannot reset or lock the ledger."""
    st = directory.stat()
    if not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"Expected directory, got non-directory path: {directory}")
    mode = stat.S_IMODE(st.st_mode)
    if mode & 0o022:
        raise RuntimeError(
            f"Ledger directory {directory} has group/world write permission ({oct(mode)}); "
            "refusing to open without modifying preexisting directory permissions"
        )


def ensure_private_dir(directory: Path | str) -> Path:
    """Create missing directories with mode 0700 without ever chmodding preexisting directories.

    Refuses preexisting directories that are group- or world-writable (mode & 0o022 != 0).
    """
    d = Path(directory)
    if d.exists():
        _check_dir_not_group_or_world_writable(d)
        return d
    missing = []
    cur = d
    while not cur.exists():
        missing.append(cur)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    for p in reversed(missing):
        try:
            os.mkdir(p, 0o700)
        except FileExistsError:
            # Preexisting or created concurrently; never chmod it, just validate safety.
            _check_dir_not_group_or_world_writable(p)
            continue
        try:
            os.chmod(p, 0o700)
        except OSError:
            pass
    _check_dir_not_group_or_world_writable(d)
    return d


def _create_private_file_if_missing(path: Path) -> bool:
    """Atomically create a 0600 file only if it does not yet exist. Returns True if created."""
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    except FileExistsError:
        return False
    try:
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
    finally:
        os.close(fd)
    return True


def _secure_sqlite_files(db_path: Path) -> None:
    """Ensure the SQLite DB file and any WAL/SHM sidecars are 0600 (never touches parent dirs)."""
    for candidate in (db_path, Path(str(db_path) + "-wal"), Path(str(db_path) + "-shm")):
        if candidate.exists():
            try:
                os.chmod(candidate, 0o600)
            except OSError:
                pass


@contextmanager
def _init_open_lock(db_path: Path) -> Iterator[None]:
    """Serialize first-open, legacy migration, and bootstrap across threads and OS processes."""
    lock_key = os.path.realpath(str(db_path))
    with _INIT_LOCKS_GUARD:
        tlock = _INIT_THREAD_LOCKS.get(lock_key)
        if tlock is None:
            tlock = threading.Lock()
            _INIT_THREAD_LOCKS[lock_key] = tlock

    lock_path = db_path.parent / f".{db_path.name}.init.lock"
    with tlock:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _atomic_write_bytes(path: Path, payload: bytes, mode: int = 0o600) -> Path:
    """Write raw bytes atomically with file + directory fsync and explicit permissions."""
    dest = Path(path)
    ensure_private_dir(dest.parent)
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
        try:
            try:
                os.fchmod(fd, mode)
            except OSError:
                pass
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        os.chmod(tmp, mode)
        os.replace(tmp, dest)
        _fsync_dir(dest.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return dest


def _write_backup_no_clobber(backup_path: Path, raw: bytes) -> None:
    """Preserve original legacy bytes in a read-only (0400) backup file without ever overwriting."""
    if backup_path.exists():
        if _sha256_bytes(backup_path.read_bytes()) != _sha256_bytes(raw):
            raise RuntimeError(
                f"Pre-SQLite backup {backup_path} already exists with different bytes; refusing to overwrite"
            )
        return
    tmp = backup_path.parent / f".{backup_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        os.chmod(tmp, 0o400)
        try:
            os.link(str(tmp), str(backup_path))
        except FileExistsError:
            if _sha256_bytes(backup_path.read_bytes()) != _sha256_bytes(raw):
                raise RuntimeError(
                    f"Pre-SQLite backup {backup_path} appeared concurrently with different bytes"
                )
        except OSError as exc:
            if exc.errno in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV):
                if not backup_path.exists():
                    os.replace(tmp, backup_path)
            else:
                raise
        _fsync_dir(backup_path.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_json(path: Path, data: Any) -> Path:
    """Write JSON atomically with file + directory fsync and 0600 permissions."""
    payload = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return _atomic_write_bytes(Path(path), payload, mode=0o600)


def _row_to_attempt_dict(
    status: str,
    reserved_usd: float,
    usage_cost_usd: Optional[float],
    error_type: Optional[str],
    row_json: Optional[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "status": status,
        "reserved_usd": float(reserved_usd),
    }
    if usage_cost_usd is not None:
        out["usage_cost_usd"] = float(usage_cost_usd)
    if error_type is not None:
        out["error_type"] = error_type
    if row_json is not None:
        out["row"] = json.loads(row_json)
    return out


def _resolve_paths(
    path: Path,
    legacy_json_path: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Map caller path (spend.json or spend.sqlite3/.sqlite/.db) to (db_path, sibling_json_path)."""
    p = Path(path)
    if p.suffix.lower() in SQLITE_SUFFIXES:
        db_path = p
        json_path = Path(legacy_json_path) if legacy_json_path is not None else p.with_suffix(".json")
    elif p.suffix.lower() == ".json":
        db_path = p.with_suffix(".sqlite3")
        json_path = Path(legacy_json_path) if legacy_json_path is not None else p
    else:
        db_path = p.with_suffix(p.suffix + ".sqlite3") if p.suffix else Path(str(p) + ".sqlite3")
        json_path = Path(legacy_json_path) if legacy_json_path is not None else Path(str(p) + ".json")
    return db_path, json_path


def _check_conflicting_sqlite_siblings(db_path: Path) -> None:
    """Refuse when another SQLite ledger file with a different extension shares the same stem."""
    cur_suffix = db_path.suffix.lower()
    for suf in SQLITE_SUFFIXES:
        if suf == cur_suffix:
            continue
        other = db_path.with_suffix(suf)
        if other.exists():
            raise RuntimeError(
                f"Conflicting sibling SQLite ledger exists ({other} alongside {db_path}); "
                "refusing to create a second ledger under the same stem"
            )


def _is_sqlite_file(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as fh:
        return fh.read(16) == b"SQLite format 3\x00"


def _db_has_initialized_meta(db_path: Path) -> bool:
    """Return True iff db_path is an initialized SpendLedger SQLite DB with a ledger_meta row.

    Under ``_init_open_lock``, removes a 0-byte or header-only (no schema / empty tables)
    aborted first-open file so legacy import cannot be bypassed. Fails closed if an
    unrecognized non-SQLite file or an orphan attempts table exists.
    """
    if not db_path.exists():
        return False
    size = db_path.stat().st_size
    if size == 0:
        for p in (db_path, Path(str(db_path) + "-wal"), Path(str(db_path) + "-shm")):
            if p.exists():
                p.unlink()
        return False

    if not _is_sqlite_file(db_path):
        raise RuntimeError(f"Existing file {db_path} is not a valid SQLite database")

    conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
    try:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "ledger_meta" in tables:
            row = conn.execute("SELECT 1 FROM ledger_meta WHERE id = 1").fetchone()
            if row is not None:
                return True
        if "attempts" in tables:
            att = conn.execute("SELECT 1 FROM attempts LIMIT 1").fetchone()
            if att is not None:
                raise RuntimeError(f"Corrupt SQLite spend ledger missing ledger_meta: {db_path}")
        # Header-only or empty-schema file from an aborted pre-bootstrap first open.
    finally:
        conn.close()

    for p in (db_path, Path(str(db_path) + "-wal"), Path(str(db_path) + "-shm")):
        if p.exists():
            p.unlink()
    return False


def _open_connection(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(
        str(db_path),
        timeout=30.0,
        isolation_level=None,  # explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK
        check_same_thread=False,
    )
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = FULL")
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA foreign_keys = ON")
    _secure_sqlite_files(db_path)
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ledger_meta (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            schema_version INTEGER NOT NULL,
            cap_usd REAL NOT NULL,
            cap_pico INTEGER NOT NULL,
            provenance_json TEXT NOT NULL,
            session_id TEXT,
            max_unparsed_retries INTEGER,
            max_attempts INTEGER,
            created_at REAL NOT NULL,
            imported_from_json_sha256 TEXT,
            tombstone_json_sha256 TEXT,
            last_exported_json_sha256 TEXT,
            extra_top_level_json TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ledger_counters (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            committed_pico INTEGER NOT NULL DEFAULT 0,
            attempt_count INTEGER NOT NULL DEFAULT 0,
            settled_count INTEGER NOT NULL DEFAULT 0,
            non_settled_count INTEGER NOT NULL DEFAULT 0,
            unparsed_retry_count INTEGER NOT NULL DEFAULT 0,
            unknown_count INTEGER NOT NULL DEFAULT 0,
            reservation_exceeded_count INTEGER NOT NULL DEFAULT 0,
            stopped INTEGER NOT NULL DEFAULT 0,
            stop_reason TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS attempts (
            attempt_key TEXT PRIMARY KEY,
            judge TEXT NOT NULL,
            item_key TEXT NOT NULL,
            attempt_index INTEGER NOT NULL,
            is_retry INTEGER NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('reserved', 'settled', 'unknown', 'reservation_exceeded')),
            reserved_usd REAL NOT NULL,
            reserved_pico INTEGER NOT NULL,
            usage_cost_usd REAL,
            usage_cost_pico INTEGER,
            error_type TEXT,
            row_json TEXT,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_attempts_status ON attempts(status)")


class _SQLiteAttemptsView(Mapping):
    """Lazy O(1) Mapping view over the SQLite attempts table for legacy ``ledger.doc['attempts']`` consumers."""

    def __init__(self, ledger: "SpendLedger") -> None:
        self._ledger = ledger

    def __getitem__(self, key: str) -> Dict[str, Any]:
        att = self._ledger.get_attempt(key)
        if att is None:
            raise KeyError(key)
        return att

    def get(self, key: str, default: Any = None) -> Any:
        att = self._ledger.get_attempt(key)
        return default if att is None else att

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return self._ledger.has_attempt(key)

    def __len__(self) -> int:
        return self._ledger.attempt_count()

    def __iter__(self) -> Iterator[str]:
        with self._ledger.lock:
            rows = self._ledger._conn.execute(
                "SELECT attempt_key FROM attempts ORDER BY rowid"
            ).fetchall()
        for (k,) in rows:
            yield k

    def items(self):  # type: ignore[override]
        with self._ledger.lock:
            rows = self._ledger._conn.execute(
                "SELECT attempt_key, status, reserved_usd, usage_cost_usd, error_type, row_json "
                "FROM attempts ORDER BY rowid"
            ).fetchall()
        return [
            (k, _row_to_attempt_dict(st, res, cost, err, rj))
            for k, st, res, cost, err, rj in rows
        ]

    def values(self):  # type: ignore[override]
        return [v for _, v in self.items()]

    def keys(self):  # type: ignore[override]
        return list(iter(self))


class _SQLiteDocView(Mapping):
    """Lightweight read-through view matching legacy ``ledger.doc`` shape without caching all attempts."""

    def __init__(self, ledger: "SpendLedger") -> None:
        self._ledger = ledger
        self._attempts = _SQLiteAttemptsView(ledger)

    def _top_level_map(self) -> Dict[str, Any]:
        max_r, max_a, extra = self._ledger._persisted_meta_extras()
        out: Dict[str, Any] = dict(extra)
        out["cap_usd"] = self._ledger.cap
        out["provenance"] = self._ledger.provenance
        out["attempts"] = self._attempts
        if self._ledger.session_id is not None:
            out["session_id"] = self._ledger.session_id
        if max_r is not None:
            out["max_unparsed_retries"] = max_r
        if max_a is not None:
            out["max_attempts"] = max_a
        return out

    def __getitem__(self, key: str) -> Any:
        if key == "attempts":
            return self._attempts
        if key == "cap_usd":
            return self._ledger.cap
        if key == "provenance":
            return self._ledger.provenance
        return self._top_level_map()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._top_level_map())

    def __len__(self) -> int:
        return len(self._top_level_map())


class SpendLedger:
    """Durable SQLite pre-dispatch spend ledger (O(1) hot path, WAL + FULL sync).

    Compatible with existing ``judge_fresh_block.SpendLedger`` consumers while
    eliminating whole-history scans, repeated JSON rewrites, and cross-format
    split-brain between ``spend.sqlite3`` and ``spend.json``.
    """

    def __init__(
        self,
        path: Path | str,
        cap: float,
        provenance: Dict[str, Any],
        *,
        max_unparsed_retries: Optional[int] = None,
        session_id: Optional[str] = None,
        max_attempts: Optional[int] = None,
        legacy_json_path: Optional[Path | str] = None,
        inflight_wait_timeout: float = DEFAULT_INFLIGHT_WAIT_TIMEOUT_S,
    ) -> None:
        self.cap = float(cap)
        self._cap_pico = _to_pico(self.cap, allow_zero=False)
        self.provenance = dict(provenance) if isinstance(provenance, dict) else provenance
        self._provenance_json = _canonical_json(self.provenance)
        self.max_unparsed_retries = None if max_unparsed_retries is None else int(max_unparsed_retries)
        if self.max_unparsed_retries is not None and self.max_unparsed_retries < 0:
            raise ValueError(f"max_unparsed_retries must be >= 0, got {self.max_unparsed_retries}")
        self.session_id = None if session_id is None else str(session_id)
        self.max_attempts = None if max_attempts is None else int(max_attempts)
        if self.max_attempts is not None and self.max_attempts < 0:
            raise ValueError(f"max_attempts must be >= 0, got {self.max_attempts}")
        self.inflight_wait_timeout = float(inflight_wait_timeout)
        if not math.isfinite(self.inflight_wait_timeout) or self.inflight_wait_timeout <= 0:
            raise ValueError(f"inflight_wait_timeout must be > 0, got {inflight_wait_timeout!r}")

        self.db_path, self.legacy_json_path = _resolve_paths(
            Path(path),
            Path(legacy_json_path) if legacy_json_path is not None else None,
        )
        # Preserve .path attribute pointing at the live SQLite ledger file.
        self.path = self.db_path
        ensure_private_dir(self.db_path.parent)
        _check_conflicting_sqlite_siblings(self.db_path)

        # RLock so callers doing `with ledger.lock: ledger.committed()` never deadlock.
        self.lock = threading.RLock()
        # Map attempt_key -> (wait_event, owner_thread_ident)
        self._inflight: Dict[str, Tuple[threading.Event, int]] = {}
        self.stopped = False
        self._closed = False
        self._imported_from_json_sha256: Optional[str] = None

        with _init_open_lock(self.db_path):
            _check_conflicting_sqlite_siblings(self.db_path)
            db_initialized = _db_has_initialized_meta(self.db_path)
            if not db_initialized and self.legacy_json_path.is_file():
                self._import_legacy_json(self.legacy_json_path)

            _create_private_file_if_missing(self.db_path)
            self._conn = _open_connection(self.db_path)
            try:
                self._bootstrap_or_validate()
                _secure_sqlite_files(self.db_path)
            except Exception:
                self._conn.close()
                self._closed = True
                raise

        self.doc = _SQLiteDocView(self)

    def _validate_ceiling_transition(
        self,
        name: str,
        stored: Optional[int],
        requested: Optional[int],
    ) -> Optional[int]:
        if stored is not None and (requested is None or requested > stored):
            raise RuntimeError(
                f"Ledger {name} cannot be relaxed (persisted={stored}, requested={requested})"
            )
        return _tighter_limit(stored, requested)

    def _build_tombstone_bytes(
        self,
        *,
        extra_top_level: Dict[str, Any],
        pre_sqlite_sha: Optional[str],
        pre_sqlite_name: Optional[str],
    ) -> bytes:
        """Build a legacy-schema spend.json tombstone that causes pinned legacy scripts to fail closed."""
        doc: Dict[str, Any] = dict(extra_top_level)
        doc["cap_usd"] = self.cap
        doc["provenance"] = self.provenance
        if self.session_id is not None:
            doc["session_id"] = self.session_id
        doc["attempts"] = {
            TOMBSTONE_ATTEMPT_KEY: {
                "status": "unknown",
                "reserved_usd": 0.0,
                "error_type": (
                    f"SQLiteLedgerActive: live ledger is {self.db_path.name}; "
                    "legacy JSON SpendLedger must not open or replay this directory"
                ),
            }
        }
        doc["sqlite_ledger"] = {
            "active": True,
            "db_file": self.db_path.name,
            "pre_sqlite_backup": pre_sqlite_name,
            "pre_sqlite_sha256": pre_sqlite_sha,
        }
        return (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")

    def _import_legacy_json(self, json_path: Path) -> bool:
        """Validate a legacy settled-only spend.json and publish into SQLite with atomic no-clobber.

        Preserves original bytes verbatim in ``<json_path>.pre-sqlite`` (0400) and
        persists extra top-level legacy keys (such as ``recovery``) in ``ledger_meta``.
        Returns True if this call published the new DB file, or False if another opener
        already published ``self.db_path`` first (never overwrites an existing DB).
        """
        raw = json_path.read_bytes()
        raw_sha = _sha256_bytes(raw)
        legacy = json.loads(raw.decode("utf-8"))
        if not isinstance(legacy, dict) or not {"cap_usd", "provenance", "attempts"} <= set(legacy.keys()):
            raise RuntimeError("Invalid legacy spend.json schema")
        if "sqlite_ledger" in legacy or TOMBSTONE_ATTEMPT_KEY in legacy.get("attempts", {}):
            raise RuntimeError(
                "Sibling spend.json is a SQLite ledger tombstone without a matching SQLite DB; "
                "refusing automatic import/replay"
            )
        if float(legacy["cap_usd"]) != self.cap or _canonical_json(legacy["provenance"]) != self._provenance_json:
            raise RuntimeError("Ledger cap or provenance changed")
        legacy_sess = legacy.get("session_id")
        if legacy_sess is not None and legacy_sess != self.session_id:
            raise RuntimeError("Ledger session_id changed")
        legacy_retries = legacy.get("max_unparsed_retries")
        legacy_attempts = legacy.get("max_attempts")
        eff_retries = self._validate_ceiling_transition(
            "max_unparsed_retries",
            None if legacy_retries is None else int(legacy_retries),
            self.max_unparsed_retries,
        )
        eff_attempts = self._validate_ceiling_transition(
            "max_attempts",
            None if legacy_attempts is None else int(legacy_attempts),
            self.max_attempts,
        )
        attempts = legacy["attempts"]
        if not isinstance(attempts, dict):
            raise RuntimeError("Invalid legacy spend.json attempts mapping")
        if any(a.get("status") != "settled" for a in attempts.values()):
            raise RuntimeError("Uncertain or interrupted dispatch requires reconciliation; no automatic replay")

        extra_top_level = {k: v for k, v in legacy.items() if k not in KNOWN_TOP_LEVEL_KEYS}
        extra_json = _canonical_json(extra_top_level) if extra_top_level else None

        # Preserve original legacy bytes verbatim before taking ownership of spend.json.
        backup_path = json_path.with_name(json_path.name + ".pre-sqlite")
        _write_backup_no_clobber(backup_path, raw)

        # Build SQLite DB in a private temp file and publish via atomic no-clobber os.link().
        tmp_db = self.db_path.parent / f".{self.db_path.name}.import.{os.getpid()}.{threading.get_ident()}"
        for p in (tmp_db, Path(str(tmp_db) + "-wal"), Path(str(tmp_db) + "-shm")):
            if p.exists():
                p.unlink()
        _create_private_file_if_missing(tmp_db)
        conn = _open_connection(tmp_db)
        try:
            now = time.time()
            conn.execute("BEGIN IMMEDIATE")
            _init_schema(conn)
            conn.execute(
                "INSERT INTO ledger_meta "
                "(id, schema_version, cap_usd, cap_pico, provenance_json, session_id, "
                " max_unparsed_retries, max_attempts, created_at, imported_from_json_sha256, "
                " tombstone_json_sha256, last_exported_json_sha256, extra_top_level_json) "
                "VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?)",
                (
                    SCHEMA_VERSION,
                    self.cap,
                    self._cap_pico,
                    self._provenance_json,
                    self.session_id,
                    eff_retries,
                    eff_attempts,
                    now,
                    raw_sha,
                    extra_json,
                ),
            )
            committed_pico = 0
            retry_count = 0
            settled_count = 0
            for k, att in attempts.items():
                judge, item_k, att_idx, is_retry = _parse_attempt_key(k)
                res_usd = float(att["reserved_usd"])
                res_pico = _to_pico(res_usd)
                cost_usd = float(att["usage_cost_usd"]) if "usage_cost_usd" in att else res_usd
                cost_pico = _to_pico(cost_usd)
                row_json = json.dumps(att["row"]) if "row" in att else None
                err = att.get("error_type")
                conn.execute(
                    "INSERT INTO attempts "
                    "(attempt_key, judge, item_key, attempt_index, is_retry, status, "
                    " reserved_usd, reserved_pico, usage_cost_usd, usage_cost_pico, "
                    " error_type, row_json, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, 'settled', ?, ?, ?, ?, ?, ?, ?, ?)",
                    (k, judge, item_k, att_idx, is_retry, res_usd, res_pico, cost_usd, cost_pico, err, row_json, now, now),
                )
                committed_pico += cost_pico
                retry_count += is_retry
                settled_count += 1
            conn.execute(
                "INSERT INTO ledger_counters "
                "(id, committed_pico, attempt_count, settled_count, non_settled_count, "
                " unparsed_retry_count, unknown_count, reservation_exceeded_count, stopped, stop_reason) "
                "VALUES (1, ?, ?, ?, 0, ?, 0, 0, 0, NULL)",
                (committed_pico, settled_count, settled_count, retry_count),
            )
            conn.execute("COMMIT")
            # Collapse WAL into a single self-contained file before atomic no-clobber link.
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute("PRAGMA journal_mode = DELETE")
            conn.close()
            conn = None  # type: ignore[assignment]
            os.chmod(tmp_db, 0o600)
            _fsync_file(tmp_db)

            published = False
            try:
                os.link(str(tmp_db), str(self.db_path))
                published = True
            except FileExistsError:
                # Never clobber an existing DB that appeared concurrently.
                published = False
            except OSError as exc:
                if exc.errno in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV):
                    if not self.db_path.exists():
                        os.replace(tmp_db, self.db_path)
                        published = True
                else:
                    raise

            if published:
                _fsync_dir(self.db_path.parent)
                self._imported_from_json_sha256 = raw_sha
                self.max_unparsed_retries = eff_retries
                self.max_attempts = eff_attempts
            return published
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            for p in (tmp_db, Path(str(tmp_db) + "-wal"), Path(str(tmp_db) + "-shm")):
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

    def _bootstrap_or_validate(self) -> None:
        with self.lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                _init_schema(self._conn)
                meta = self._conn.execute(
                    "SELECT schema_version, cap_usd, cap_pico, provenance_json, session_id, "
                    "max_unparsed_retries, max_attempts, imported_from_json_sha256, "
                    "tombstone_json_sha256, last_exported_json_sha256, extra_top_level_json "
                    "FROM ledger_meta WHERE id = 1"
                ).fetchone()
                if meta is None:
                    now = time.time()
                    tomb_bytes = self._build_tombstone_bytes(
                        extra_top_level={},
                        pre_sqlite_sha=None,
                        pre_sqlite_name=None,
                    )
                    tomb_sha = _sha256_bytes(tomb_bytes)
                    _atomic_write_bytes(self.legacy_json_path, tomb_bytes, mode=0o600)
                    self._conn.execute(
                        "INSERT INTO ledger_meta "
                        "(id, schema_version, cap_usd, cap_pico, provenance_json, session_id, "
                        " max_unparsed_retries, max_attempts, created_at, imported_from_json_sha256, "
                        " tombstone_json_sha256, last_exported_json_sha256, extra_top_level_json) "
                        "VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, NULL)",
                        (
                            SCHEMA_VERSION,
                            self.cap,
                            self._cap_pico,
                            self._provenance_json,
                            self.session_id,
                            self.max_unparsed_retries,
                            self.max_attempts,
                            now,
                            tomb_sha,
                        ),
                    )
                    self._conn.execute(
                        "INSERT INTO ledger_counters "
                        "(id, committed_pico, attempt_count, settled_count, non_settled_count, "
                        " unparsed_retry_count, unknown_count, reservation_exceeded_count, stopped, stop_reason) "
                        "VALUES (1, 0, 0, 0, 0, 0, 0, 0, 0, NULL)"
                    )
                    self._conn.execute("COMMIT")
                    return

                (
                    schema_ver,
                    cap_usd,
                    _cap_pico,
                    prov_json,
                    sess_id,
                    stored_retries,
                    stored_attempts,
                    imp_sha,
                    tomb_sha,
                    last_exp_sha,
                    extra_json,
                ) = meta
                if int(schema_ver) != SCHEMA_VERSION:
                    raise RuntimeError(f"Unsupported spend ledger schema version: {schema_ver}")
                if float(cap_usd) != self.cap or prov_json != self._provenance_json:
                    raise RuntimeError("Ledger cap or provenance changed")
                if sess_id != self.session_id:
                    raise RuntimeError("Ledger session_id changed")

                # Verify sibling spend.json has not been modified outside SQLite (prevents split-brain).
                allowed_shas = {s for s in (imp_sha, tomb_sha, last_exp_sha) if s is not None}
                sibling_exists = self.legacy_json_path.is_file()
                cur_sibling_sha: Optional[str] = None
                if sibling_exists:
                    cur_sibling_sha = _sha256_bytes(self.legacy_json_path.read_bytes())
                    if cur_sibling_sha not in allowed_shas:
                        raise RuntimeError(
                            f"Sibling {self.legacy_json_path.name} changed outside SQLite SpendLedger; "
                            "refusing to open to prevent split-brain or replay"
                        )

                eff_retries = self._validate_ceiling_transition(
                    "max_unparsed_retries",
                    None if stored_retries is None else int(stored_retries),
                    self.max_unparsed_retries,
                )
                eff_attempts = self._validate_ceiling_transition(
                    "max_attempts",
                    None if stored_attempts is None else int(stored_attempts),
                    self.max_attempts,
                )
                if eff_retries != stored_retries or eff_attempts != stored_attempts:
                    self._conn.execute(
                        "UPDATE ledger_meta SET max_unparsed_retries = ?, max_attempts = ? WHERE id = 1",
                        (eff_retries, eff_attempts),
                    )
                self.max_unparsed_retries = eff_retries
                self.max_attempts = eff_attempts
                self._imported_from_json_sha256 = imp_sha

                # O(1) indexed check using idx_attempts_status (avoids full SCAN attempts).
                non_settled = self._conn.execute(
                    "SELECT attempt_key, status FROM attempts "
                    "WHERE status IN ('reserved', 'unknown', 'reservation_exceeded') LIMIT 1"
                ).fetchone()
                if non_settled is not None:
                    raise RuntimeError(
                        "Uncertain or interrupted dispatch requires reconciliation; no automatic replay"
                    )

                # Verify ledger_counters consistency & durable stop state on startup.
                c_row = self._conn.execute(
                    "SELECT committed_pico, attempt_count, settled_count, non_settled_count, "
                    "unparsed_retry_count, unknown_count, reservation_exceeded_count, stopped "
                    "FROM ledger_counters WHERE id = 1"
                ).fetchone()
                if (
                    c_row is None
                    or int(c_row[3]) != 0
                    or int(c_row[5]) != 0
                    or int(c_row[6]) != 0
                    or int(c_row[7]) != 0
                ):
                    raise RuntimeError(
                        "Uncertain or interrupted dispatch requires reconciliation; no automatic replay"
                    )

                # Arm (or re-arm) the legacy tombstone in sibling spend.json so pinned legacy scripts
                # fail closed if this SQLite session crashes or stops with an uncertain call.
                if not sibling_exists or cur_sibling_sha != tomb_sha:
                    extra_dict = json.loads(extra_json) if extra_json else {}
                    backup_name = (
                        self.legacy_json_path.name + ".pre-sqlite" if imp_sha is not None else None
                    )
                    new_tomb_bytes = self._build_tombstone_bytes(
                        extra_top_level=extra_dict,
                        pre_sqlite_sha=imp_sha,
                        pre_sqlite_name=backup_name,
                    )
                    new_tomb_sha = _sha256_bytes(new_tomb_bytes)
                    _atomic_write_bytes(self.legacy_json_path, new_tomb_bytes, mode=0o600)
                    self._conn.execute(
                        "UPDATE ledger_meta SET tombstone_json_sha256 = ? WHERE id = 1",
                        (new_tomb_sha,),
                    )

                self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def _persisted_meta_extras(self) -> Tuple[Optional[int], Optional[int], Dict[str, Any]]:
        with self.lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT max_unparsed_retries, max_attempts, extra_top_level_json "
                "FROM ledger_meta WHERE id = 1"
            ).fetchone()
            if row is None:
                return self.max_unparsed_retries, self.max_attempts, {}
            max_r, max_a, extra_json = row
            return (
                None if max_r is None else int(max_r),
                None if max_a is None else int(max_a),
                json.loads(extra_json) if extra_json else {},
            )

    def close(self) -> None:
        with self.lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> "SpendLedger":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("SpendLedger is closed")

    def committed(self) -> float:
        """O(1) committed spend in USD (settled usage + active/unknown reservations)."""
        with self.lock:
            self._ensure_open()
            (pico,) = self._conn.execute(
                "SELECT committed_pico FROM ledger_counters WHERE id = 1"
            ).fetchone()
            return _from_pico(int(pico))

    def unparsed_retry_count(self) -> int:
        """O(1) count of metered retry attempts."""
        with self.lock:
            self._ensure_open()
            (cnt,) = self._conn.execute(
                "SELECT unparsed_retry_count FROM ledger_counters WHERE id = 1"
            ).fetchone()
            return int(cnt)

    def attempt_count(self) -> int:
        """O(1) total recorded attempts."""
        with self.lock:
            self._ensure_open()
            (cnt,) = self._conn.execute(
                "SELECT attempt_count FROM ledger_counters WHERE id = 1"
            ).fetchone()
            return int(cnt)

    def unknown_count(self) -> int:
        """O(1) count of uncertain/unknown attempts."""
        with self.lock:
            self._ensure_open()
            (cnt,) = self._conn.execute(
                "SELECT unknown_count FROM ledger_counters WHERE id = 1"
            ).fetchone()
            return int(cnt)

    def has_attempt(self, key: str) -> bool:
        """O(1) primary-key existence check."""
        with self.lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT 1 FROM attempts WHERE attempt_key = ?", (key,)
            ).fetchone()
            return row is not None

    def get_attempt(self, key: str) -> Optional[Dict[str, Any]]:
        """O(1) primary-key lookup returning the legacy attempt dict shape."""
        with self.lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT status, reserved_usd, usage_cost_usd, error_type, row_json "
                "FROM attempts WHERE attempt_key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            return _row_to_attempt_dict(*row)

    def get_row(self, key: str) -> Optional[Dict[str, Any]]:
        """O(1) primary-key lookup returning the settled result row dict."""
        att = self.get_attempt(key)
        if att is None:
            return None
        return att.get("row")

    def reserve(self, key: str, amount: float) -> bool:
        """Atomically reserve ``amount`` USD before provider dispatch (O(1)).

        Enforces durable cross-handle stop (from ``unknown`` or
        ``reservation_exceeded`` attempts), persisted retry/attempt ceilings,
        and budget cap transactionally inside ``BEGIN IMMEDIATE`` without scans.

        Returns:
            True if a new reservation was durably committed and caller should dispatch.
            False if ``key`` is already settled (or an in-process duplicate settled while waiting).
        Raises:
            RuntimeError on stop, non-settled duplicate, self-reentrant duplicate,
            wait timeout, retry limit, attempt ceiling, or cap exhaustion.
        """
        amount_usd = float(amount)
        amount_pico = _to_pico(amount_usd)
        judge, item_k, att_idx, is_retry = _parse_attempt_key(key)
        cur_tid = threading.get_ident()

        while True:
            wait_event: Optional[threading.Event] = None
            with self.lock:
                self._ensure_open()
                if self.stopped:
                    raise RuntimeError("Judge dispatch stopped")
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    (
                        committed_pico,
                        attempt_cnt,
                        retry_cnt,
                        db_stopped,
                        stop_reason,
                        unknown_cnt,
                        res_exc_cnt,
                        db_max_retries,
                        db_max_attempts,
                    ) = self._conn.execute(
                        "SELECT c.committed_pico, c.attempt_count, c.unparsed_retry_count, "
                        "       c.stopped, c.stop_reason, c.unknown_count, c.reservation_exceeded_count, "
                        "       m.max_unparsed_retries, m.max_attempts "
                        "FROM ledger_counters c "
                        "JOIN ledger_meta m ON m.id = c.id "
                        "WHERE c.id = 1"
                    ).fetchone()
                    committed_pico = int(committed_pico)
                    attempt_cnt = int(attempt_cnt)
                    retry_cnt = int(retry_cnt)

                    if int(db_stopped) != 0 or int(unknown_cnt) > 0 or int(res_exc_cnt) > 0:
                        self.stopped = True
                        raise RuntimeError(
                            f"Judge dispatch stopped ({stop_reason or 'reconciliation required'})"
                        )

                    existing = self._conn.execute(
                        "SELECT status FROM attempts WHERE attempt_key = ?", (key,)
                    ).fetchone()
                    if existing is not None:
                        status = existing[0]
                        self._conn.execute("COMMIT")
                        if status == "settled":
                            return False
                        inflight_entry = self._inflight.get(key)
                        if status == "reserved" and inflight_entry is not None:
                            ev, owner_tid = inflight_entry
                            if owner_tid == cur_tid:
                                self.stopped = True
                                raise RuntimeError(
                                    f"Re-entrant duplicate reserve() on in-flight attempt {key}"
                                )
                            wait_event = ev
                        else:
                            self.stopped = True
                            raise RuntimeError(
                                f"Attempt {key} has non-settled status={status}; "
                                "automatic replay of uncertain/interrupted calls is forbidden"
                            )
                    else:
                        eff_max_retries = _tighter_limit(
                            None if db_max_retries is None else int(db_max_retries),
                            self.max_unparsed_retries,
                        )
                        eff_max_attempts = _tighter_limit(
                            None if db_max_attempts is None else int(db_max_attempts),
                            self.max_attempts,
                        )
                        if eff_max_retries is not None and is_retry and retry_cnt >= eff_max_retries:
                            self.stopped = True
                            raise RuntimeError(f"Exceeded max_unparsed_retries={eff_max_retries}")
                        if eff_max_attempts is not None and attempt_cnt + 1 > eff_max_attempts:
                            self.stopped = True
                            raise RuntimeError(
                                f"Cumulative attempt ceiling exceeded ({attempt_cnt + 1} > {eff_max_attempts})"
                            )
                        if committed_pico + amount_pico > self._cap_pico - EPS_PICO:
                            self.stopped = True
                            raise RuntimeError("Budget exhausted before dispatch")

                        now = time.time()
                        self._conn.execute(
                            "INSERT INTO attempts "
                            "(attempt_key, judge, item_key, attempt_index, is_retry, status, "
                            " reserved_usd, reserved_pico, usage_cost_usd, usage_cost_pico, "
                            " error_type, row_json, created_at, updated_at) "
                            "VALUES (?, ?, ?, ?, ?, 'reserved', ?, ?, NULL, NULL, NULL, NULL, ?, ?)",
                            (key, judge, item_k, att_idx, is_retry, amount_usd, amount_pico, now, now),
                        )
                        self._conn.execute(
                            "UPDATE ledger_counters SET "
                            "committed_pico = committed_pico + ?, "
                            "attempt_count = attempt_count + 1, "
                            "non_settled_count = non_settled_count + 1, "
                            "unparsed_retry_count = unparsed_retry_count + ? "
                            "WHERE id = 1",
                            (amount_pico, is_retry),
                        )
                        self._conn.execute("COMMIT")
                        self._inflight[key] = (threading.Event(), cur_tid)
                        return True
                except Exception:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise

            # Concurrent in-process duplicate: wait outside self.lock with bounded timeout.
            if wait_event is not None:
                if not wait_event.wait(timeout=self.inflight_wait_timeout):
                    with self.lock:
                        self.stopped = True
                    raise RuntimeError(
                        f"Timed out waiting for in-flight attempt {key} after "
                        f"{self.inflight_wait_timeout}s; failing closed without replay"
                    )

    def _best_effort_persist_stop(self, reason: str) -> None:
        """Persist durable stop flag without masking the primary exception."""
        if self._closed:
            return
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            self._conn.execute(
                "UPDATE ledger_counters SET stopped = 1, stop_reason = COALESCE(stop_reason, ?) WHERE id = 1",
                (reason,),
            )
            self._conn.execute("COMMIT")
        except Exception:
            try:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
            except Exception:
                pass

    def settle(self, key: str, row: Dict[str, Any], cost: float) -> None:
        """Atomically settle a reserved attempt with actual usage cost and result row (O(1)).

        Fails closed (sets ``self.stopped = True`` and best-effort persists durable stop)
        and always releases blocked duplicate waiters in ``finally`` if validation,
        serialization, or SQLite execution raises.
        """
        with self.lock:
            inflight_entry = self._inflight.get(key)
            ev = inflight_entry[0] if inflight_entry is not None else None
            try:
                self._ensure_open()
                cost_usd = float(cost)
                cost_pico = _to_pico(cost_usd)
                row_json = json.dumps(row)

                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    rec = self._conn.execute(
                        "SELECT status, reserved_pico FROM attempts WHERE attempt_key = ?", (key,)
                    ).fetchone()
                    if rec is None:
                        raise KeyError(f"Attempt not reserved: {key}")
                    status, reserved_pico = rec[0], int(rec[1])
                    if status != "reserved":
                        raise RuntimeError(f"Cannot settle attempt {key} with status={status}")
                    delta_pico = cost_pico - reserved_pico
                    now = time.time()

                    if cost_pico > reserved_pico + EPS_PICO:
                        self.stopped = True
                        self._conn.execute(
                            "UPDATE attempts SET status = 'reservation_exceeded', "
                            "usage_cost_usd = ?, usage_cost_pico = ?, row_json = ?, updated_at = ? "
                            "WHERE attempt_key = ?",
                            (cost_usd, cost_pico, row_json, now, key),
                        )
                        self._conn.execute(
                            "UPDATE ledger_counters SET "
                            "committed_pico = committed_pico + ?, "
                            "reservation_exceeded_count = reservation_exceeded_count + 1, "
                            "stopped = 1, "
                            "stop_reason = 'reservation_exceeded' "
                            "WHERE id = 1",
                            (delta_pico,),
                        )
                        self._conn.execute("COMMIT")
                        raise RuntimeError("Provider usage exceeded conservative reservation")

                    self._conn.execute(
                        "UPDATE attempts SET status = 'settled', "
                        "usage_cost_usd = ?, usage_cost_pico = ?, row_json = ?, updated_at = ? "
                        "WHERE attempt_key = ?",
                        (cost_usd, cost_pico, row_json, now, key),
                    )
                    self._conn.execute(
                        "UPDATE ledger_counters SET "
                        "committed_pico = committed_pico + ?, "
                        "settled_count = settled_count + 1, "
                        "non_settled_count = non_settled_count - 1 "
                        "WHERE id = 1",
                        (delta_pico,),
                    )
                    self._conn.execute("COMMIT")
                except Exception:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise
            except Exception as exc:
                self.stopped = True
                if inflight_entry is not None and not isinstance(exc, RuntimeError):
                    self._best_effort_persist_stop(f"settle_error:{type(exc).__name__}")
                raise
            finally:
                if ev is not None:
                    self._inflight.pop(key, None)
                    ev.set()

    def uncertain(self, key: str, error_type: str) -> None:
        """Mark a reserved attempt as uncertain/unknown, durably stopping dispatch across all handles (O(1))."""
        with self.lock:
            # Fail closed immediately before any SQLite I/O so BUSY/EIO can never allow further dispatches.
            self.stopped = True
            inflight_entry = self._inflight.get(key)
            ev = inflight_entry[0] if inflight_entry is not None else None
            try:
                self._ensure_open()
                err_txt = str(error_type)
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    rec = self._conn.execute(
                        "SELECT status FROM attempts WHERE attempt_key = ?", (key,)
                    ).fetchone()
                    if rec is None:
                        raise KeyError(f"Attempt not reserved: {key}")
                    prev_status = rec[0]
                    if prev_status not in ("reserved", "unknown"):
                        raise RuntimeError(f"Cannot mark attempt {key} with status={prev_status} as unknown")
                    now = time.time()
                    self._conn.execute(
                        "UPDATE attempts SET status = 'unknown', error_type = ?, updated_at = ? "
                        "WHERE attempt_key = ?",
                        (err_txt, now, key),
                    )
                    inc_unknown = 1 if prev_status != "unknown" else 0
                    self._conn.execute(
                        "UPDATE ledger_counters SET "
                        "unknown_count = unknown_count + ?, "
                        "stopped = 1, "
                        "stop_reason = 'uncertain_charge' "
                        "WHERE id = 1",
                        (inc_unknown,),
                    )
                    self._conn.execute("COMMIT")
                except Exception:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise
            finally:
                if ev is not None:
                    self._inflight.pop(key, None)
                    ev.set()

    def summary_stats(self) -> Dict[str, Any]:
        """Compute aggregate spend/token/status statistics directly from SQLite."""
        with self.lock:
            self._ensure_open()
            (
                committed_pico,
                attempt_cnt,
                settled_cnt,
                non_settled_cnt,
                retry_cnt,
                unknown_cnt,
                res_exc_cnt,
                db_stopped,
            ) = self._conn.execute(
                "SELECT committed_pico, attempt_count, settled_count, non_settled_count, "
                "unparsed_retry_count, unknown_count, reservation_exceeded_count, stopped "
                "FROM ledger_counters WHERE id = 1"
            ).fetchone()
            per_judge_rows = self._conn.execute(
                "SELECT judge, SUM(COALESCE(usage_cost_pico, reserved_pico)), COUNT(*) "
                "FROM attempts GROUP BY judge"
            ).fetchall()
            by_judge_usd = {str(j): _from_pico(int(p or 0)) for j, p, _ in per_judge_rows}
            by_judge_calls = {str(j): int(c) for j, _, c in per_judge_rows}

            by_judge_tokens: Dict[str, Dict[str, int]] = {
                j: {"input_tokens": 0, "output_tokens": 0, "calls": by_judge_calls[j]}
                for j in by_judge_calls
            }
            cur = self._conn.execute("SELECT judge, row_json FROM attempts WHERE row_json IS NOT NULL")
            for j, rj in cur:
                u = json.loads(rj).get("usage", {})
                bt = by_judge_tokens.setdefault(str(j), {"input_tokens": 0, "output_tokens": 0, "calls": 0})
                bt["input_tokens"] += int(u.get("input_tokens", u.get("prompt_tokens", 0)) or 0)
                bt["output_tokens"] += int(u.get("output_tokens", u.get("completion_tokens", 0)) or 0)

            return {
                "cap_usd": self.cap,
                "committed_usd": _from_pico(int(committed_pico)),
                "attempt_count": int(attempt_cnt),
                "settled_count": int(settled_cnt),
                "non_settled_count": int(non_settled_cnt),
                "unparsed_retries": int(retry_cnt),
                "unknown_charges": int(unknown_cnt),
                "reservation_exceeded": int(res_exc_cnt),
                "stopped": bool(db_stopped or self.stopped),
                "by_judge_usd": by_judge_usd,
                "by_judge_tokens": by_judge_tokens,
            }

    def to_dict(self) -> Dict[str, Any]:
        """Materialize a full legacy-compatible spend.json dict reading authoritative ceilings/extras from SQLite."""
        with self.lock:
            self._ensure_open()
            meta = self._conn.execute(
                "SELECT cap_usd, provenance_json, session_id, max_unparsed_retries, "
                "max_attempts, extra_top_level_json FROM ledger_meta WHERE id = 1"
            ).fetchone()
            cap_usd, prov_json, sess_id, max_r, max_a, extra_json = meta
            attempts: Dict[str, Dict[str, Any]] = {}
            cur = self._conn.execute(
                "SELECT attempt_key, status, reserved_usd, usage_cost_usd, error_type, row_json "
                "FROM attempts ORDER BY rowid"
            )
            for k, st, res, cost, err, rj in cur:
                attempts[k] = _row_to_attempt_dict(st, res, cost, err, rj)
            out: Dict[str, Any] = json.loads(extra_json) if extra_json else {}
            out["cap_usd"] = float(cap_usd)
            out["provenance"] = json.loads(prov_json)
            out["attempts"] = attempts
            if sess_id is not None:
                out["session_id"] = sess_id
            if max_r is not None:
                out["max_unparsed_retries"] = int(max_r)
            if max_a is not None:
                out["max_attempts"] = int(max_a)
            return out

    def export_json(self, dest_path: Optional[Path | str] = None) -> Path:
        """Export a full legacy-compatible spend.json snapshot atomically.

        When exporting to the sibling ``spend.json``, refuses to overwrite any file
        whose SHA-256 does not match this ledger's tombstone or last export, and
        records the new ``last_exported_json_sha256`` in ``ledger_meta``.
        """
        target = Path(dest_path) if dest_path is not None else self.legacy_json_path
        with self.lock:
            self._ensure_open()
            is_sibling = os.path.realpath(str(target)) == os.path.realpath(str(self.legacy_json_path))
            doc = self.to_dict()
            payload = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
            new_sha = _sha256_bytes(payload)

            if is_sibling:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    tomb_sha, last_exp_sha, imp_sha = self._conn.execute(
                        "SELECT tombstone_json_sha256, last_exported_json_sha256, imported_from_json_sha256 "
                        "FROM ledger_meta WHERE id = 1"
                    ).fetchone()
                    allowed = {s for s in (tomb_sha, last_exp_sha, imp_sha) if s is not None}
                    if target.is_file():
                        cur_sha = _sha256_bytes(target.read_bytes())
                        if cur_sha not in allowed:
                            raise RuntimeError(
                                f"Refusing to overwrite unowned or externally modified {target}"
                            )
                    _atomic_write_bytes(target, payload, mode=0o600)
                    self._conn.execute(
                        "UPDATE ledger_meta SET last_exported_json_sha256 = ? WHERE id = 1",
                        (new_sha,),
                    )
                    self._conn.execute("COMMIT")
                except Exception:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise
                return target

            return _atomic_write_bytes(target, payload, mode=0o600)


def _connect_sqlite_readonly(path: Path) -> sqlite3.Connection:
    """Open SQLite strictly read-only with properly escaped file URI and immutable=1 fallback."""
    base_uri = path.resolve().as_uri()
    try:
        conn = sqlite3.connect(f"{base_uri}?mode=ro", uri=True, timeout=30.0)
        # Probe readability (WAL DBs in read-only directories fail on first query when -shm cannot open).
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return conn
    except sqlite3.OperationalError:
        try:
            conn.close()  # type: ignore[possibly-undefined]
        except Exception:
            pass
        return sqlite3.connect(f"{base_uri}?mode=ro&immutable=1", uri=True, timeout=30.0)


def load_spend_doc(path: Path | str) -> Dict[str, Any]:
    """Read either a SQLite SpendLedger (.sqlite3/.sqlite/.db) or a legacy spend.json into the legacy dict schema."""
    p = Path(path)
    if p.suffix.lower() in SQLITE_SUFFIXES or _is_sqlite_file(p):
        conn = _connect_sqlite_readonly(p)
        try:
            meta = conn.execute(
                "SELECT cap_usd, provenance_json, session_id, max_unparsed_retries, "
                "max_attempts, extra_top_level_json FROM ledger_meta WHERE id = 1"
            ).fetchone()
            if meta is None:
                raise RuntimeError(f"Empty or corrupt SQLite spend ledger: {p}")
            cap_usd, prov_json, sess_id, max_retries, max_attempts, extra_json = meta
            attempts: Dict[str, Dict[str, Any]] = {}
            for k, st, res, cost, err, rj in conn.execute(
                "SELECT attempt_key, status, reserved_usd, usage_cost_usd, error_type, row_json "
                "FROM attempts ORDER BY rowid"
            ):
                attempts[k] = _row_to_attempt_dict(st, res, cost, err, rj)
            out: Dict[str, Any] = json.loads(extra_json) if extra_json else {}
            out["cap_usd"] = float(cap_usd)
            out["provenance"] = json.loads(prov_json)
            out["attempts"] = attempts
            if sess_id is not None:
                out["session_id"] = sess_id
            if max_retries is not None:
                out["max_unparsed_retries"] = int(max_retries)
            if max_attempts is not None:
                out["max_attempts"] = int(max_attempts)
            return out
        finally:
            conn.close()
    return json.loads(p.read_text(encoding="utf-8"))


def export_sqlite_readonly(db_path: Path | str, dest_json: Path | str) -> Path:
    """Read-only export of a SQLite ledger (including crashed/stopped ledgers) to a JSON file."""
    doc = load_spend_doc(db_path)
    return atomic_write_json(Path(dest_json), doc)


def _cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Inspect or export a SQLite SpendLedger read-only.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_exp = sub.add_parser("export", help="Export a SQLite ledger to legacy-compatible JSON read-only")
    p_exp.add_argument("db_path", type=Path)
    p_exp.add_argument("dest_json", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "export":
        out = export_sqlite_readonly(args.db_path, args.dest_json)
        print(json.dumps({"exported": str(out)}))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
