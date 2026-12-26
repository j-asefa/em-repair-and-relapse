"""SQLite-backed durable pre-dispatch SpendLedger for metered LLM judge runs.

Drop-in replacement for the legacy whole-file JSON SpendLedger that avoids
O(N) whole-history scans and twice-per-call multi-megabyte JSON rewrites while
preserving strict spend safety invariants:

- Schema versioned (``SCHEMA_VERSION = 2``): prevents older v1 code from opening
  v2 ledgers and bypassing export fencing; refuses v1 DBs cleanly before reading
  v2 columns while ``load_spend_doc()`` / ``export_sqlite_readonly()`` support
  read-only export of settled v1 DBs for offline conversion.
- Provenance, optional session_id, budget cap, canonical sibling JSON path, and
  persisted retry/attempt ceiling checks on open/resume (ceilings cannot be
  silently relaxed).
- Durable pre-dispatch reservation (strictly positive integer picodollars after
  rounding) and atomic owner-bound settlement via SQLite WAL +
  PRAGMA synchronous=FULL + BEGIN IMMEDIATE transactions with ``BaseException``
  rollback guards.
- Reservation ownership binding: each live reservation carries a unique
  ``owner_token`` persisted in ``attempts``; unrelated handles and stale
  callbacks cannot settle, mark uncertain, cancel, or clear the real owner's
  token.
- One-shot coordinated pre-send gate (``begin_dispatch()``): rejects duplicate
  dispatch of the same token, re-checks ``self.stopped`` both before and after
  its DB read (treating missing metadata as a stop), and atomically cancels
  definitely-unsent reservations while forbidding cancellation once dispatch
  has begun.
- Cross-handle durable fail-closed stop: once any handle records an ``unknown``,
  ``reservation_exceeded``, ``malformed_reply`` stop, or an owned ``settle()``
  non-``RuntimeError`` failure, every other open handle sees the durable stop
  transactionally in O(1). When a stopped ledger has no non-settled rows (e.g.
  ``malformed_reply``), JSON exports preserve paid usage AND include a durable
  ``__ledger_stopped__`` sentinel so legacy JSON readers, fresh SQLite imports,
  and automated recovery helpers all refuse automatic restart.
- Durable export fencing & cross-format split-brain protection: binds the active
  companion JSON strictly to the canonical ``<stem>.json`` sibling (persisted in
  ``ledger_meta``; refuses alternate ``legacy_json_path`` aliases and mixed-case
  collisions), serializes sibling ``export_json()`` with opening under
  ``.<stem>.init.lock``, rejects exports from stale handles or while another
  writer holds a live reservation, increments ``writer_epoch`` and sets
  ``exported_fenced = 1`` before replacing the ``sqlite_ledger_active``
  tombstone, and verifies sibling SHA-256 on open/export with crash-safe
  ``pending_json_sha256``.
- O(1) per-call hot path with exact integer picodollar accounting (1 USD = 10^12
  picodollars) and zero table scans.
- Safe read-only inspection via ``load_spend_doc()`` and CLI export:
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
import tempfile
import threading
import time
from typing import Any, Dict, Optional, Tuple
import uuid


SCHEMA_VERSION = 2
PICO_PER_USD = 1_000_000_000_000  # 10^12 picodollars per USD
EPS_PICO = 1_000                  # 1e-9 USD tolerance (matches legacy 1e-9)
SQLITE_SUFFIXES = (".sqlite3", ".sqlite", ".db")
KNOWN_TOP_LEVEL_KEYS = frozenset({
    "cap_usd",
    "provenance",
    "attempts",
    "session_id",
    "max_unparsed_retries",
    "max_attempts",
})
KNOWN_ATTEMPT_KEYS = frozenset({
    "status",
    "reserved_usd",
    "usage_cost_usd",
    "error_type",
    "row",
})
TOMBSTONE_ATTEMPT_KEY = "__sqlite_ledger_active__"
TOMBSTONE_STATUS = "sqlite_ledger_active"
STOP_SENTINEL_KEY = "__ledger_stopped__"
STOP_SENTINEL_STATUS = "ledger_stopped"
DEFAULT_INFLIGHT_WAIT_TIMEOUT_S = 300.0

_INIT_LOCKS_GUARD = threading.Lock()
_INIT_THREAD_LOCKS: Dict[str, threading.Lock] = {}


def _to_pico(usd: float, *, allow_zero: bool = True) -> int:
    if isinstance(usd, bool) or not isinstance(usd, (int, float)):
        raise ValueError(f"Expected numeric USD value, got {usd!r}")
    val = float(usd)
    if not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
        raise ValueError(f"Invalid USD value: {usd!r}")
    pico = int(round(val * PICO_PER_USD))
    if not allow_zero and pico <= 0:
        raise ValueError(
            f"USD value {usd!r} rounds to 0 picodollars; strictly positive amount required"
        )
    return pico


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


def _fsync_path(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _remove_sqlite_files(db_path: Path) -> None:
    for p in (db_path, Path(str(db_path) + "-wal"), Path(str(db_path) + "-shm")):
        if os.path.lexists(str(p)):
            try:
                p.unlink()
            except OSError:
                pass


def _link_no_clobber(src: Path, dst: Path) -> bool:
    """Publish ``src`` to ``dst`` without ever overwriting an existing ``dst``. Returns True if published."""
    try:
        os.link(str(src), str(dst))
        return True
    except FileExistsError:
        return False
    except OSError as exc:
        if exc.errno in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV):
            if not os.path.lexists(str(dst)):
                os.replace(src, dst)
                return True
            return False
        raise


def _check_dir_not_group_or_world_writable(directory: Path, *, operation: str = "open ledger") -> None:
    """Refuse group- or world-writable ledger directories so untrusted writers cannot reset or lock the ledger."""
    st = directory.stat()
    if not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"Cannot {operation}: expected directory, got {directory}")
    mode = stat.S_IMODE(st.st_mode)
    if mode & 0o022:
        raise RuntimeError(
            f"Cannot {operation}: directory {directory} has group/world write permission ({oct(mode)}); "
            "refusing to proceed without modifying preexisting directory permissions"
        )


def ensure_private_dir(directory: Path | str, *, operation: str = "open ledger") -> Path:
    """Create missing directories with mode 0700 without ever chmodding preexisting directories.

    Refuses preexisting directories that are group- or world-writable (mode & 0o022 != 0).
    """
    d = Path(directory)
    if d.exists():
        _check_dir_not_group_or_world_writable(d, operation=operation)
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
            _check_dir_not_group_or_world_writable(p, operation=operation)
            continue
        try:
            os.chmod(p, 0o700)
        except OSError:
            pass
    _check_dir_not_group_or_world_writable(d, operation=operation)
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


def _stem_init_lock_path(db_path: Path) -> Path:
    return db_path.parent / f".{db_path.stem.lower()}.init.lock"


@contextmanager
def _init_open_lock(db_path: Path) -> Iterator[None]:
    """Serialize open, legacy migration, bootstrap, and sibling export per case-folded ledger stem."""
    lock_path = _stem_init_lock_path(db_path)
    lock_key = os.path.realpath(str(lock_path))
    with _INIT_LOCKS_GUARD:
        tlock = _INIT_THREAD_LOCKS.get(lock_key)
        if tlock is None:
            tlock = threading.Lock()
            _INIT_THREAD_LOCKS[lock_key] = tlock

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


def _atomic_write_bytes(path: Path, payload: bytes, mode: int = 0o600, *, no_clobber: bool = False) -> Path:
    """Write raw bytes atomically via ``tempfile.mkstemp`` with file + directory fsync and explicit permissions."""
    dest = Path(path)
    if not dest.parent.exists():
        ensure_private_dir(dest.parent, operation=f"write {dest.name}")
    if no_clobber and os.path.lexists(str(dest)):
        raise FileExistsError(f"Destination already exists (refusing to overwrite): {dest}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.tmp.", dir=str(dest.parent))
    tmp = Path(tmp_name)
    try:
        try:
            try:
                os.fchmod(fd, mode)
            except OSError:
                pass
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        os.chmod(tmp, mode)
        if no_clobber:
            if not _link_no_clobber(tmp, dest):
                raise FileExistsError(f"Destination appeared concurrently (refusing to overwrite): {dest}")
            try:
                tmp.unlink()
            except OSError:
                pass
        else:
            os.replace(tmp, dest)
        _fsync_path(dest.parent)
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
    try:
        _atomic_write_bytes(backup_path, raw, mode=0o400, no_clobber=True)
    except FileExistsError:
        if _sha256_bytes(backup_path.read_bytes()) != _sha256_bytes(raw):
            raise RuntimeError(
                f"Pre-SQLite backup {backup_path} appeared concurrently with different bytes"
            )


def atomic_write_json(path: Path, data: Any, *, no_clobber: bool = False) -> Path:
    """Write JSON atomically with file + directory fsync and 0600 permissions."""
    payload = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return _atomic_write_bytes(Path(path), payload, mode=0o600, no_clobber=no_clobber)


def _row_to_attempt_dict(
    status: str,
    reserved_usd: float,
    usage_cost_usd: Optional[float],
    error_type: Optional[str],
    row_json: Optional[str],
    extra_json: Optional[str] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = json.loads(extra_json) if extra_json else {}
    out["status"] = status
    out["reserved_usd"] = float(reserved_usd)
    if usage_cost_usd is not None:
        out["usage_cost_usd"] = float(usage_cost_usd)
    if error_type is not None:
        out["error_type"] = error_type
    if row_json is not None:
        out["row"] = json.loads(row_json)
    return out


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}


def _build_meta_from_conn(conn: sqlite3.Connection, db_label: Any = "") -> Dict[str, Any]:
    """Single authoritative metadata dict builder supporting both v2 and read-only v1 ledgers."""
    cols = _table_columns(conn, "ledger_meta")
    if not cols:
        raise RuntimeError(f"Empty or corrupt SQLite spend ledger: {db_label}")
    select_max_att = "max_attempts" if "max_attempts" in cols else "NULL"
    select_extra = "extra_top_level_json" if "extra_top_level_json" in cols else "NULL"
    meta = conn.execute(
        f"SELECT cap_usd, provenance_json, session_id, max_unparsed_retries, "
        f"{select_max_att}, {select_extra} FROM ledger_meta WHERE id = 1"
    ).fetchone()
    if meta is None:
        raise RuntimeError(f"Empty or corrupt SQLite spend ledger: {db_label}")
    cap_usd, prov_json, sess_id, max_retries, max_attempts, extra_json = meta
    out: Dict[str, Any] = json.loads(extra_json) if extra_json else {}
    out["cap_usd"] = float(cap_usd)
    out["provenance"] = json.loads(prov_json)
    if sess_id is not None:
        out["session_id"] = sess_id
    if max_retries is not None:
        out["max_unparsed_retries"] = int(max_retries)
    if max_attempts is not None:
        out["max_attempts"] = int(max_attempts)
    return out


def _build_doc_from_conn(conn: sqlite3.Connection, db_label: Any = "") -> Dict[str, Any]:
    """Shared legacy-compatible full document builder (preserves durable manual/malformed stops)."""
    out = _build_meta_from_conn(conn, db_label)
    att_cols = _table_columns(conn, "attempts")
    select_extra = "extra_json" if "extra_json" in att_cols else "NULL"
    attempts: Dict[str, Dict[str, Any]] = {}
    has_non_settled = False
    for k, st, res, cost, err, rj, exj in conn.execute(
        f"SELECT attempt_key, status, reserved_usd, usage_cost_usd, error_type, row_json, {select_extra} "
        "FROM attempts ORDER BY rowid"
    ):
        attempts[k] = _row_to_attempt_dict(st, res, cost, err, rj, exj)
        if st != "settled":
            has_non_settled = True

    # If the ledger has a mandatory manual stop (e.g. malformed_reply — even alongside unknown/reserved rows)
    # OR a durable stop with all paid attempts settled, emit ledger_stopped metadata AND a non-settled
    # __ledger_stopped__ sentinel so legacy JSON readers, fresh SQLite imports, and automated recovery
    # helpers (prepare_judge_recovery / prepare_scoring_recovery) all refuse automatic restart while
    # preserving exact paid usage and any unresolved reservations.
    has_malformed_settled = any(
        a.get("status") == "settled"
        and isinstance(a.get("row"), dict)
        and a["row"].get("label") == "MALFORMED"
        for a in attempts.values()
    )
    cnt_cols = _table_columns(conn, "ledger_counters")
    manual_reason: Optional[str] = None
    stopped_flag = False
    stop_reason: Optional[str] = None
    if "stopped" in cnt_cols:
        select_reason = "stop_reason" if "stop_reason" in cnt_cols else "NULL"
        select_manual = "manual_stop_reason" if "manual_stop_reason" in cnt_cols else "NULL"
        c_row = conn.execute(
            f"SELECT stopped, {select_reason}, {select_manual} FROM ledger_counters WHERE id = 1"
        ).fetchone()
        if c_row is not None:
            stopped_flag = int(c_row[0]) != 0
            stop_reason = str(c_row[1]) if c_row[1] is not None else None
            manual_reason = str(c_row[2]) if c_row[2] is not None else None

    if manual_reason is not None or has_malformed_settled or (stopped_flag and not has_non_settled):
        reason = manual_reason or ("malformed_reply" if has_malformed_settled else (stop_reason or "durable_stop"))
        out["ledger_stopped"] = {"stopped": True, "reason": reason}
        attempts[STOP_SENTINEL_KEY] = {
            "status": STOP_SENTINEL_STATUS,
            "reserved_usd": 0.0,
            "error_type": f"DurableLedgerStop:{reason}",
        }

    out["attempts"] = attempts
    return out


def _resolve_paths(
    path: Path,
    legacy_json_path: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Map caller path to (db_path, canonical_sibling_json_path), refusing non-canonical aliases."""
    p = Path(path)
    if p.suffix.lower() in SQLITE_SUFFIXES:
        db_path = p
        canonical_json = p.with_suffix(".json")
    elif p.suffix.lower() == ".json":
        db_path = p.with_suffix(".sqlite3")
        canonical_json = p.with_suffix(".json")
    else:
        db_path = p.with_suffix(p.suffix + ".sqlite3") if p.suffix else Path(str(p) + ".sqlite3")
        canonical_json = db_path.with_suffix(".json")

    if legacy_json_path is not None:
        req = Path(legacy_json_path)
        if os.path.islink(str(req)):
            raise RuntimeError(f"Refusing symlinked legacy_json_path: {req}")
        if (
            os.path.realpath(str(req)) != os.path.realpath(str(canonical_json))
            or req.name != canonical_json.name
        ):
            raise RuntimeError(
                f"legacy_json_path ({req}) must match canonical sibling {canonical_json}; "
                "use export_json(dest) for standalone snapshots"
            )
        json_path = req
    else:
        json_path = canonical_json
    return db_path, json_path


def _check_conflicting_siblings(db_path: Path, sibling_json: Path) -> None:
    """Refuse conflicting SQLite extensions or mixed-case SQLite/JSON siblings under the same stem."""
    parent = db_path.parent
    if not parent.is_dir():
        return
    stem_lower = db_path.stem.lower()
    db_name = db_path.name
    json_name = sibling_json.name
    for entry in parent.iterdir():
        name = entry.name
        if name in (db_name, json_name):
            continue
        p = Path(name)
        if p.stem.lower() != stem_lower:
            continue
        suf_lower = p.suffix.lower()
        if suf_lower in SQLITE_SUFFIXES:
            raise RuntimeError(
                f"Conflicting sibling SQLite ledger exists ({entry} alongside {db_path}); "
                "refusing to create a second ledger under the same stem"
            )
        if suf_lower == ".json":
            raise RuntimeError(
                f"Conflicting mixed-case sibling JSON exists ({entry} alongside {sibling_json}); "
                "refusing to open to prevent split-brain"
            )


def _protected_ledger_paths(db_path: Path, sibling_json: Path) -> set[str]:
    """Realpaths of internal ledger files that exports or sibling JSON paths must never overwrite."""
    candidates = [
        db_path,
        Path(str(db_path) + "-wal"),
        Path(str(db_path) + "-shm"),
        _stem_init_lock_path(db_path),
        sibling_json.with_name(sibling_json.name + ".pre-sqlite"),
    ]
    return {os.path.realpath(str(p)) for p in candidates}


def _is_sqlite_file(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as fh:
        return fh.read(16) == b"SQLite format 3\x00"


def _db_has_initialized_meta(db_path: Path) -> bool:
    """Return True iff db_path is an initialized SpendLedger SQLite DB with a ledger_meta row.

    Under ``_init_open_lock``, removes ONLY a 0-byte file or an empty header-only
    SQLite file (zero ``sqlite_master`` objects AND ``page_count <= 1``) left by an
    aborted first open. Refuses symlinks, unrelated SQLite databases, and non-SQLite
    files without modifying them.
    """
    if os.path.islink(str(db_path)):
        raise RuntimeError(f"Refusing symlinked SQLite ledger path: {db_path}")
    if not os.path.lexists(str(db_path)):
        return False
    size = db_path.stat().st_size
    if size == 0:
        _remove_sqlite_files(db_path)
        return False

    if not _is_sqlite_file(db_path):
        raise RuntimeError(f"Existing file {db_path} is not a valid SQLite database")

    conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
    try:
        all_objects = conn.execute("SELECT type, name FROM sqlite_master").fetchall()
        table_names = {name for typ, name in all_objects if typ == "table"}
        if "ledger_meta" in table_names:
            row = conn.execute("SELECT 1 FROM ledger_meta WHERE id = 1").fetchone()
            if row is not None:
                return True
        (page_count,) = conn.execute("PRAGMA page_count").fetchone()
        if all_objects or int(page_count) > 1:
            raise RuntimeError(
                f"Refusing to overwrite unrelated or corrupt SQLite database: {db_path}"
            )
    finally:
        conn.close()

    _remove_sqlite_files(db_path)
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
            writer_epoch INTEGER NOT NULL DEFAULT 1,
            sibling_json_path TEXT NOT NULL,
            created_at REAL NOT NULL,
            imported_from_json_sha256 TEXT,
            tombstone_json_sha256 TEXT,
            last_exported_json_sha256 TEXT,
            pending_json_sha256 TEXT,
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
            exported_fenced INTEGER NOT NULL DEFAULT 0,
            stopped INTEGER NOT NULL DEFAULT 0,
            stop_reason TEXT,
            manual_stop_reason TEXT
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
            extra_json TEXT,
            owner_token TEXT,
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
                "SELECT attempt_key, status, reserved_usd, usage_cost_usd, error_type, row_json, extra_json "
                "FROM attempts ORDER BY rowid"
            ).fetchall()
        return [
            (k, _row_to_attempt_dict(st, res, cost, err, rj, exj))
            for k, st, res, cost, err, rj, exj in rows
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
        with self._ledger.lock:
            self._ledger._ensure_open()
            out = _build_meta_from_conn(self._ledger._conn, self._ledger.db_path)
        out["attempts"] = self._attempts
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
    """Durable SQLite pre-dispatch spend ledger (O(1) hot path, WAL + FULL sync, schema v2)."""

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
        if os.path.islink(str(self.db_path)):
            raise RuntimeError(f"Refusing symlinked SQLite ledger path: {self.db_path}")
        if os.path.islink(str(self.legacy_json_path)):
            raise RuntimeError(f"Refusing symlinked sibling JSON path: {self.legacy_json_path}")
        if os.path.realpath(str(self.legacy_json_path)) in _protected_ledger_paths(
            self.db_path, self.legacy_json_path
        ):
            raise RuntimeError(
                f"Sibling legacy_json_path ({self.legacy_json_path}) collides with internal ledger file"
            )

        self.path = self.db_path
        ensure_private_dir(self.db_path.parent, operation="open ledger")
        self._sibling_json_real = os.path.realpath(str(self.legacy_json_path))

        self.lock = threading.RLock()
        self._handle_id = uuid.uuid4().hex
        # Map attempt_key -> (wait_event, owner_thread_ident, owner_token)
        self._inflight: Dict[str, Tuple[threading.Event, int, str]] = {}
        self._owned_tokens: Dict[str, str] = {}
        self._dispatched_tokens: set[str] = set()
        self._writer_epoch: int = 1
        self.stopped = False
        self._closed = False

        with _init_open_lock(self.db_path):
            _check_conflicting_siblings(self.db_path, self.legacy_json_path)
            db_initialized = _db_has_initialized_meta(self.db_path)
            if not db_initialized and os.path.lexists(str(self.legacy_json_path)):
                if not self.legacy_json_path.is_file():
                    raise RuntimeError(f"Sibling {self.legacy_json_path} exists and is not a regular file")
                published = self._import_legacy_json(self.legacy_json_path)
                if not published and not _db_has_initialized_meta(self.db_path):
                    raise RuntimeError(
                        f"Legacy spend.json import did not publish an initialized database at {self.db_path}"
                    )

            _create_private_file_if_missing(self.db_path)
            self._conn = _open_connection(self.db_path)
            try:
                self._bootstrap_or_validate()
                _secure_sqlite_files(self.db_path)
            except BaseException:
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
        """Build a deterministic legacy-schema tombstone refused by every legacy script and recovery stager."""
        doc: Dict[str, Any] = dict(extra_top_level)
        doc["cap_usd"] = self.cap
        doc["provenance"] = self.provenance
        if self.session_id is not None:
            doc["session_id"] = self.session_id
        doc["attempts"] = {
            TOMBSTONE_ATTEMPT_KEY: {
                "status": TOMBSTONE_STATUS,
                "reserved_usd": self.cap,
                "error_type": (
                    f"SQLiteLedgerActive: live ledger is {self.db_path.name}; "
                    "export spend.sqlite3 read-only before staging recovery"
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
        """Validate a legacy settled-only spend.json and publish into SQLite v2 with atomic no-clobber."""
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
        if legacy.get("ledger_stopped") or STOP_SENTINEL_KEY in legacy.get("attempts", {}):
            raise RuntimeError(
                "Legacy spend.json records a durable stop requiring manual reconciliation; no automatic replay"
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

        backup_path = json_path.with_name(json_path.name + ".pre-sqlite")
        _write_backup_no_clobber(backup_path, raw)

        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.db_path.name}.import.", dir=str(self.db_path.parent)
        )
        os.close(tmp_fd)
        tmp_db = Path(tmp_name)
        os.chmod(tmp_db, 0o600)
        conn = _open_connection(tmp_db)
        try:
            now = time.time()
            conn.execute("BEGIN IMMEDIATE")
            _init_schema(conn)
            conn.execute(
                "INSERT INTO ledger_meta "
                "(id, schema_version, cap_usd, cap_pico, provenance_json, session_id, "
                " max_unparsed_retries, max_attempts, writer_epoch, sibling_json_path, created_at, "
                " imported_from_json_sha256, tombstone_json_sha256, last_exported_json_sha256, "
                " pending_json_sha256, extra_top_level_json) "
                "VALUES (1, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, NULL, NULL, NULL, ?)",
                (
                    SCHEMA_VERSION,
                    self.cap,
                    self._cap_pico,
                    self._provenance_json,
                    self.session_id,
                    eff_retries,
                    eff_attempts,
                    self._sibling_json_real,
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
                att_extra = {ek: ev for ek, ev in att.items() if ek not in KNOWN_ATTEMPT_KEYS}
                att_extra_json = _canonical_json(att_extra) if att_extra else None
                conn.execute(
                    "INSERT INTO attempts "
                    "(attempt_key, judge, item_key, attempt_index, is_retry, status, "
                    " reserved_usd, reserved_pico, usage_cost_usd, usage_cost_pico, "
                    " error_type, row_json, extra_json, owner_token, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, 'settled', ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)",
                    (
                        k, judge, item_k, att_idx, is_retry,
                        res_usd, res_pico, cost_usd, cost_pico,
                        err, row_json, att_extra_json, now, now,
                    ),
                )
                committed_pico += cost_pico
                retry_count += is_retry
                settled_count += 1
            conn.execute(
                "INSERT INTO ledger_counters "
                "(id, committed_pico, attempt_count, settled_count, non_settled_count, "
                " unparsed_retry_count, unknown_count, reservation_exceeded_count, exported_fenced, "
                " stopped, stop_reason, manual_stop_reason) "
                "VALUES (1, ?, ?, ?, 0, ?, 0, 0, 1, 0, NULL, NULL)",
                (committed_pico, settled_count, settled_count, retry_count),
            )
            conn.execute("COMMIT")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute("PRAGMA journal_mode = DELETE")
            conn.close()
            conn = None  # type: ignore[assignment]
            os.chmod(tmp_db, 0o600)
            _fsync_path(tmp_db)

            published = _link_no_clobber(tmp_db, self.db_path)
            if published:
                _fsync_path(self.db_path.parent)
                self.max_unparsed_retries = eff_retries
                self.max_attempts = eff_attempts
            return published
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            _remove_sqlite_files(tmp_db)

    def _bootstrap_or_validate(self) -> None:
        with self.lock:
            tomb_to_write: Optional[bytes] = None
            need_clear_fence = False
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # Check schema_version BEFORE selecting any v2-only columns so v1 DBs get a
                # clean refusal (and remain untouched) rather than sqlite3 OperationalError.
                existing_tables = {
                    r[0]
                    for r in self._conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "ledger_meta" in existing_tables:
                    ver_row = self._conn.execute(
                        "SELECT schema_version FROM ledger_meta WHERE id = 1"
                    ).fetchone()
                    if ver_row is not None and int(ver_row[0]) != SCHEMA_VERSION:
                        raise RuntimeError(
                            f"Unsupported spend ledger schema version {ver_row[0]} (expected {SCHEMA_VERSION}); "
                            "leave active/unresolved databases untouched, or for a settled v1 ledger export it "
                            "read-only (`python3 src/spend_ledger.py export <old.sqlite3> <settled.json>`) "
                            "and resume in a fresh directory"
                        )

                _init_schema(self._conn)
                meta = self._conn.execute(
                    "SELECT schema_version, cap_usd, cap_pico, provenance_json, session_id, "
                    "max_unparsed_retries, max_attempts, writer_epoch, sibling_json_path, "
                    "imported_from_json_sha256, tombstone_json_sha256, last_exported_json_sha256, "
                    "pending_json_sha256, extra_top_level_json "
                    "FROM ledger_meta WHERE id = 1"
                ).fetchone()
                if meta is None:
                    if os.path.lexists(str(self.legacy_json_path)):
                        raise RuntimeError(
                            f"Refusing fresh bootstrap while sibling {self.legacy_json_path} exists"
                        )
                    now = time.time()
                    tomb_bytes = self._build_tombstone_bytes(
                        extra_top_level={},
                        pre_sqlite_sha=None,
                        pre_sqlite_name=None,
                    )
                    tomb_sha = _sha256_bytes(tomb_bytes)
                    self._conn.execute(
                        "INSERT INTO ledger_meta "
                        "(id, schema_version, cap_usd, cap_pico, provenance_json, session_id, "
                        " max_unparsed_retries, max_attempts, writer_epoch, sibling_json_path, created_at, "
                        " imported_from_json_sha256, tombstone_json_sha256, last_exported_json_sha256, "
                        " pending_json_sha256, extra_top_level_json) "
                        "VALUES (1, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, NULL, ?, NULL, NULL, NULL)",
                        (
                            SCHEMA_VERSION,
                            self.cap,
                            self._cap_pico,
                            self._provenance_json,
                            self.session_id,
                            self.max_unparsed_retries,
                            self.max_attempts,
                            self._sibling_json_real,
                            now,
                            tomb_sha,
                        ),
                    )
                    self._conn.execute(
                        "INSERT INTO ledger_counters "
                        "(id, committed_pico, attempt_count, settled_count, non_settled_count, "
                        " unparsed_retry_count, unknown_count, reservation_exceeded_count, exported_fenced, "
                        " stopped, stop_reason, manual_stop_reason) "
                        "VALUES (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, NULL, NULL)"
                    )
                    self._conn.execute("COMMIT")
                    self._writer_epoch = 1
                    tomb_to_write = tomb_bytes
                    need_clear_fence = True
                else:
                    (
                        schema_ver,
                        cap_usd,
                        _cap_pico,
                        prov_json,
                        sess_id,
                        stored_retries,
                        stored_attempts,
                        writer_epoch,
                        stored_sibling_json,
                        imp_sha,
                        tomb_sha,
                        last_exp_sha,
                        pending_sha,
                        extra_json,
                    ) = meta
                    if int(schema_ver) != SCHEMA_VERSION:
                        raise RuntimeError(
                            f"Unsupported spend ledger schema version {schema_ver} (expected {SCHEMA_VERSION})"
                        )
                    if stored_sibling_json != self._sibling_json_real:
                        raise RuntimeError(
                            f"Ledger sibling JSON path changed (persisted={stored_sibling_json}, "
                            f"requested={self._sibling_json_real})"
                        )
                    if float(cap_usd) != self.cap or prov_json != self._provenance_json:
                        raise RuntimeError("Ledger cap or provenance changed")
                    if sess_id != self.session_id:
                        raise RuntimeError("Ledger session_id changed")

                    extra_dict = json.loads(extra_json) if extra_json else {}
                    backup_name = (
                        self.legacy_json_path.name + ".pre-sqlite" if imp_sha is not None else None
                    )
                    expected_tomb_bytes = self._build_tombstone_bytes(
                        extra_top_level=extra_dict,
                        pre_sqlite_sha=imp_sha,
                        pre_sqlite_name=backup_name,
                    )
                    expected_tomb_sha = _sha256_bytes(expected_tomb_bytes)

                    allowed_shas = {
                        s for s in (imp_sha, tomb_sha, last_exp_sha, pending_sha, expected_tomb_sha) if s is not None
                    }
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

                    non_settled = self._conn.execute(
                        "SELECT attempt_key, status FROM attempts "
                        "WHERE status IN ('reserved', 'unknown', 'reservation_exceeded') LIMIT 1"
                    ).fetchone()
                    if non_settled is not None:
                        raise RuntimeError(
                            "Uncertain or interrupted dispatch requires reconciliation; no automatic replay"
                        )

                    c_row = self._conn.execute(
                        "SELECT committed_pico, attempt_count, settled_count, non_settled_count, "
                        "unparsed_retry_count, unknown_count, reservation_exceeded_count, exported_fenced, stopped "
                        "FROM ledger_counters WHERE id = 1"
                    ).fetchone()
                    if (
                        c_row is None
                        or int(c_row[3]) != 0
                        or int(c_row[5]) != 0
                        or int(c_row[6]) != 0
                        or int(c_row[8]) != 0
                    ):
                        raise RuntimeError(
                            "Uncertain or interrupted dispatch requires reconciliation; no automatic replay"
                        )
                    # Early v2 databases predate the independent manual-stop reason.
                    # Upgrade only validated, settled ledgers in this open transaction.
                    if "manual_stop_reason" not in _table_columns(self._conn, "ledger_counters"):
                        self._conn.execute(
                            "ALTER TABLE ledger_counters ADD COLUMN manual_stop_reason TEXT"
                        )

                    was_fenced = int(c_row[7]) != 0
                    new_epoch = int(writer_epoch)

                    promoted_last_exp = (
                        pending_sha
                        if (pending_sha is not None and cur_sibling_sha == pending_sha)
                        else last_exp_sha
                    )
                    needs_tomb_write = not sibling_exists or cur_sibling_sha != expected_tomb_sha
                    if was_fenced or needs_tomb_write:
                        new_epoch = int(writer_epoch) + (1 if was_fenced else 0)
                        self._conn.execute(
                            "UPDATE ledger_meta SET writer_epoch = ?, tombstone_json_sha256 = ?, "
                            "last_exported_json_sha256 = ?, pending_json_sha256 = NULL WHERE id = 1",
                            (new_epoch, expected_tomb_sha, promoted_last_exp),
                        )
                        self._conn.execute(
                            "UPDATE ledger_counters SET exported_fenced = 1 WHERE id = 1"
                        )
                        if needs_tomb_write:
                            tomb_to_write = expected_tomb_bytes
                        need_clear_fence = True
                    elif tomb_sha != expected_tomb_sha or pending_sha is not None:
                        self._conn.execute(
                            "UPDATE ledger_meta SET tombstone_json_sha256 = ?, "
                            "last_exported_json_sha256 = ?, pending_json_sha256 = NULL WHERE id = 1",
                            (expected_tomb_sha, promoted_last_exp),
                        )

                    self._writer_epoch = new_epoch
                    self._conn.execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

            if tomb_to_write is not None:
                _atomic_write_bytes(self.legacy_json_path, tomb_to_write, mode=0o600)

            if need_clear_fence:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    self._conn.execute(
                        "UPDATE ledger_counters SET exported_fenced = 0 WHERE id = 1"
                    )
                    self._conn.execute("COMMIT")
                except BaseException:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise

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

    def reservation_token(self, key: str) -> Optional[str]:
        """Return the active ownership token held by this handle for ``key``, if any."""
        with self.lock:
            return self._owned_tokens.get(key)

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
                "SELECT status, reserved_usd, usage_cost_usd, error_type, row_json, extra_json "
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
        """Atomically reserve strictly positive ``amount`` USD (>= 1 picodollar) before provider dispatch (O(1))."""
        amount_usd = float(amount)
        amount_pico = _to_pico(amount_usd, allow_zero=False)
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
                    row_state = self._conn.execute(
                        "SELECT c.committed_pico, c.attempt_count, c.unparsed_retry_count, "
                        "       c.stopped, c.stop_reason, c.unknown_count, c.reservation_exceeded_count, "
                        "       c.exported_fenced, "
                        "       m.max_unparsed_retries, m.max_attempts, m.writer_epoch "
                        "FROM ledger_counters c "
                        "JOIN ledger_meta m ON m.id = c.id "
                        "WHERE c.id = 1"
                    ).fetchone()
                    if row_state is None:
                        self.stopped = True
                        raise RuntimeError("Corrupt ledger missing counters/metadata")
                    (
                        committed_pico,
                        attempt_cnt,
                        retry_cnt,
                        db_stopped,
                        stop_reason,
                        unknown_cnt,
                        res_exc_cnt,
                        exported_fenced,
                        db_max_retries,
                        db_max_attempts,
                        db_writer_epoch,
                    ) = row_state
                    committed_pico = int(committed_pico)
                    attempt_cnt = int(attempt_cnt)
                    retry_cnt = int(retry_cnt)

                    if int(exported_fenced) != 0 or int(db_writer_epoch) != self._writer_epoch:
                        self.stopped = True
                        raise RuntimeError(
                            "Ledger handle fenced after sibling JSON export; reopen ledger to re-arm tombstone"
                        )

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
                            ev, owner_tid, _tok = inflight_entry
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
                        owner_token = f"{self._handle_id}:{uuid.uuid4().hex}"
                        self._conn.execute(
                            "INSERT INTO attempts "
                            "(attempt_key, judge, item_key, attempt_index, is_retry, status, "
                            " reserved_usd, reserved_pico, usage_cost_usd, usage_cost_pico, "
                            " error_type, row_json, extra_json, owner_token, created_at, updated_at) "
                            "VALUES (?, ?, ?, ?, ?, 'reserved', ?, ?, NULL, NULL, NULL, NULL, NULL, ?, ?, ?)",
                            (key, judge, item_k, att_idx, is_retry, amount_usd, amount_pico, owner_token, now, now),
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
                        if self.stopped:
                            raise RuntimeError("Judge dispatch stopped")
                        self._conn.execute("COMMIT")
                        self._inflight[key] = (threading.Event(), cur_tid, owner_token)
                        self._owned_tokens[key] = owner_token
                        return True
                except BaseException:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise

            if wait_event is not None:
                if not wait_event.wait(timeout=self.inflight_wait_timeout):
                    with self.lock:
                        self.stopped = True
                    raise RuntimeError(
                        f"Timed out waiting for in-flight attempt {key} after "
                        f"{self.inflight_wait_timeout}s; failing closed without replay"
                    )

    def _cancel_unsent_locked(self, key: str, expected_token: str) -> None:
        """Atomically roll back a definitely-unsent reservation (caller holds ``self.lock``)."""
        if expected_token in self._dispatched_tokens:
            raise RuntimeError(f"Cannot cancel attempt {key}: dispatch already began")
        inflight_entry = self._inflight.get(key)
        ev = inflight_entry[0] if (inflight_entry is not None and inflight_entry[2] == expected_token) else None
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rec = self._conn.execute(
                    "SELECT status, reserved_pico, is_retry, owner_token "
                    "FROM attempts WHERE attempt_key = ?",
                    (key,),
                ).fetchone()
                if rec is None:
                    raise KeyError(f"Attempt not reserved: {key}")
                status, reserved_pico, is_retry, db_token = rec
                if status != "reserved":
                    raise RuntimeError(f"Cannot cancel attempt {key} with status={status}")
                if db_token != expected_token:
                    raise RuntimeError(
                        f"Cannot cancel attempt {key}: reservation ownership mismatch"
                    )
                self._conn.execute("DELETE FROM attempts WHERE attempt_key = ?", (key,))
                self._conn.execute(
                    "UPDATE ledger_counters SET "
                    "committed_pico = committed_pico - ?, "
                    "attempt_count = attempt_count - 1, "
                    "non_settled_count = non_settled_count - 1, "
                    "unparsed_retry_count = unparsed_retry_count - ? "
                    "WHERE id = 1",
                    (int(reserved_pico), int(is_retry)),
                )
                self._conn.execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
        finally:
            if self._owned_tokens.get(key) == expected_token:
                self._owned_tokens.pop(key, None)
            if ev is not None:
                self._inflight.pop(key, None)
                ev.set()

    def begin_dispatch(self, key: str, *, owner_token: Optional[str] = None) -> str:
        """One-shot coordinated gate immediately before sending a provider request.

        - Rejects already-dispatched tokens (one-shot per reservation).
        - Checks ``self.stopped`` both before AND after the DB fence/stop check
          (treating missing DB state as a fatal stop).
        - If stopped before send, atomically cancels the definitely-unsent
          reservation and raises ``RuntimeError``.
        """
        with self.lock:
            self._ensure_open()
            current_owned = self._owned_tokens.get(key)
            tok = owner_token if owner_token is not None else current_owned
            if tok is None or current_owned != tok:
                raise RuntimeError(
                    f"Cannot dispatch attempt {key}: reservation is not owned by this handle or stale token"
                )
            if tok in self._dispatched_tokens:
                self.stopped = True
                raise RuntimeError(
                    f"Attempt {key} was already dispatched; duplicate begin_dispatch() is forbidden"
                )
            if self.stopped:
                self._cancel_unsent_locked(key, tok)
                raise RuntimeError("Judge dispatch stopped before provider send")
            row = self._conn.execute(
                "SELECT c.stopped, c.exported_fenced, m.writer_epoch "
                "FROM ledger_counters c JOIN ledger_meta m ON m.id = c.id WHERE c.id = 1"
            ).fetchone()
            if (
                self.stopped
                or row is None
                or int(row[0]) != 0
                or int(row[1]) != 0
                or int(row[2]) != self._writer_epoch
            ):
                self.stopped = True
                self._cancel_unsent_locked(key, tok)
                raise RuntimeError("Judge dispatch stopped before provider send")
            self._dispatched_tokens.add(tok)
            return tok

    def cancel_unsent(self, key: str, *, owner_token: Optional[str] = None) -> None:
        """Cancel a reservation that definitively never reached ``begin_dispatch()``."""
        with self.lock:
            self._ensure_open()
            current_owned = self._owned_tokens.get(key)
            tok = owner_token if owner_token is not None else current_owned
            if tok is None or current_owned != tok:
                raise RuntimeError(
                    f"Cannot cancel attempt {key}: reservation is not owned by this handle or stale token"
                )
            self._cancel_unsent_locked(key, tok)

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
        except BaseException:
            try:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
            except Exception:
                pass

    def settle(
        self,
        key: str,
        row: Dict[str, Any],
        cost: float,
        *,
        owner_token: Optional[str] = None,
        stop_reason: Optional[str] = None,
    ) -> None:
        """Atomically settle an owned reserved attempt with actual usage cost and result row (O(1)).

        Verifies reservation ownership (``owner_token``) before mutating state or cleanup maps,
        so mismatched handles and stale callbacks never release another owner's live reservation
        or clear its active token.
        """
        with self.lock:
            current_owned = self._owned_tokens.get(key)
            if owner_token is not None and current_owned is not None and owner_token != current_owned:
                # Stale callback on a handle that holds a DIFFERENT live reservation for `key`:
                # reject without modifying the live owner's token, waiters, or stopped state.
                raise RuntimeError(
                    f"Cannot settle attempt {key}: stale or mismatched owner_token"
                )

            expected_token = owner_token if owner_token is not None else current_owned
            inflight_entry = self._inflight.get(key)
            matches_inflight = (
                inflight_entry is not None
                and expected_token is not None
                and inflight_entry[2] == expected_token
            )
            ev = inflight_entry[0] if matches_inflight else None
            ownership_verified = False
            unauthorized_error = False
            try:
                self._ensure_open()
                cost_usd = float(cost)
                cost_pico = _to_pico(cost_usd)
                row_json = json.dumps(row)

                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    rec = self._conn.execute(
                        "SELECT status, reserved_pico, owner_token FROM attempts WHERE attempt_key = ?",
                        (key,),
                    ).fetchone()
                    if rec is None:
                        raise KeyError(f"Attempt not reserved: {key}")
                    status, reserved_pico, db_owner_token = rec[0], int(rec[1]), rec[2]
                    if status != "reserved":
                        raise RuntimeError(f"Cannot settle attempt {key} with status={status}")
                    if db_owner_token is not None and (
                        expected_token is None
                        or current_owned != expected_token
                        or db_owner_token != expected_token
                    ):
                        unauthorized_error = True
                        raise RuntimeError(
                            f"Cannot settle attempt {key}: reservation is owned by another handle or stale token"
                        )
                    ownership_verified = True
                    delta_pico = cost_pico - reserved_pico
                    now = time.time()

                    if cost_pico > reserved_pico + EPS_PICO:
                        self.stopped = True
                        self._conn.execute(
                            "UPDATE attempts SET status = 'reservation_exceeded', "
                            "usage_cost_usd = ?, usage_cost_pico = ?, row_json = ?, owner_token = NULL, updated_at = ? "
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
                        "usage_cost_usd = ?, usage_cost_pico = ?, row_json = ?, owner_token = NULL, updated_at = ? "
                        "WHERE attempt_key = ?",
                        (cost_usd, cost_pico, row_json, now, key),
                    )
                    if stop_reason is not None:
                        self.stopped = True
                        self._conn.execute(
                            "UPDATE ledger_counters SET "
                            "committed_pico = committed_pico + ?, "
                            "settled_count = settled_count + 1, "
                            "non_settled_count = non_settled_count - 1, "
                            "stopped = 1, "
                            "stop_reason = COALESCE(stop_reason, ?), "
                            "manual_stop_reason = COALESCE(manual_stop_reason, ?) "
                            "WHERE id = 1",
                            (delta_pico, str(stop_reason), str(stop_reason)),
                        )
                    else:
                        self._conn.execute(
                            "UPDATE ledger_counters SET "
                            "committed_pico = committed_pico + ?, "
                            "settled_count = settled_count + 1, "
                            "non_settled_count = non_settled_count - 1 "
                            "WHERE id = 1",
                            (delta_pico,),
                        )
                    self._conn.execute("COMMIT")
                except BaseException:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise
            except BaseException as exc:
                self.stopped = True
                if matches_inflight and not unauthorized_error and not isinstance(exc, RuntimeError):
                    self._best_effort_persist_stop(f"settle_error:{type(exc).__name__}")
                raise
            finally:
                if (ownership_verified or matches_inflight) and not unauthorized_error:
                    if expected_token is not None and self._owned_tokens.get(key) == expected_token:
                        self._owned_tokens.pop(key, None)
                    if expected_token is not None:
                        self._dispatched_tokens.discard(expected_token)
                    if ev is not None:
                        self._inflight.pop(key, None)
                        ev.set()

    def uncertain(self, key: str, error_type: str, *, owner_token: Optional[str] = None) -> None:
        """Mark an owned reserved attempt as uncertain/unknown, durably stopping dispatch across all handles (O(1))."""
        with self.lock:
            current_owned = self._owned_tokens.get(key)
            if owner_token is not None and current_owned is not None and owner_token != current_owned:
                raise RuntimeError(
                    f"Cannot mark attempt {key} uncertain: stale or mismatched owner_token"
                )
            self.stopped = True
            expected_token = owner_token if owner_token is not None else current_owned
            inflight_entry = self._inflight.get(key)
            matches_inflight = (
                inflight_entry is not None
                and expected_token is not None
                and inflight_entry[2] == expected_token
            )
            ev = inflight_entry[0] if matches_inflight else None
            ownership_verified = False
            unauthorized_error = False
            try:
                self._ensure_open()
                err_txt = str(error_type)
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    rec = self._conn.execute(
                        "SELECT status, owner_token FROM attempts WHERE attempt_key = ?", (key,)
                    ).fetchone()
                    if rec is None:
                        raise KeyError(f"Attempt not reserved: {key}")
                    prev_status, db_owner_token = rec[0], rec[1]
                    if prev_status not in ("reserved", "unknown"):
                        raise RuntimeError(f"Cannot mark attempt {key} with status={prev_status} as unknown")
                    if prev_status == "reserved" and db_owner_token is not None and (
                        expected_token is None
                        or current_owned != expected_token
                        or db_owner_token != expected_token
                    ):
                        unauthorized_error = True
                        raise RuntimeError(
                            f"Cannot mark attempt {key} uncertain: reservation is owned by another handle or stale token"
                        )
                    ownership_verified = True
                    now = time.time()
                    self._conn.execute(
                        "UPDATE attempts SET status = 'unknown', error_type = ?, owner_token = NULL, updated_at = ? "
                        "WHERE attempt_key = ?",
                        (err_txt, now, key),
                    )
                    inc_unknown = 1 if prev_status != "unknown" else 0
                    self._conn.execute(
                        "UPDATE ledger_counters SET "
                        "unknown_count = unknown_count + ?, "
                        "stopped = 1, "
                        "stop_reason = COALESCE(stop_reason, 'uncertain_charge') "
                        "WHERE id = 1",
                        (inc_unknown,),
                    )
                    self._conn.execute("COMMIT")
                except BaseException:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise
            finally:
                if (ownership_verified or matches_inflight) and not unauthorized_error:
                    if expected_token is not None and self._owned_tokens.get(key) == expected_token:
                        self._owned_tokens.pop(key, None)
                    if expected_token is not None:
                        self._dispatched_tokens.discard(expected_token)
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
            by_judge_pico: Dict[str, int] = {}
            by_judge_tokens: Dict[str, Dict[str, int]] = {}
            cur = self._conn.execute(
                "SELECT judge, COALESCE(usage_cost_pico, reserved_pico), row_json FROM attempts"
            )
            for j, pico, rj in cur:
                js = str(j)
                by_judge_pico[js] = by_judge_pico.get(js, 0) + int(pico or 0)
                bt = by_judge_tokens.setdefault(js, {"input_tokens": 0, "output_tokens": 0, "calls": 0})
                bt["calls"] += 1
                if rj is not None:
                    u = json.loads(rj).get("usage", {})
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
                "by_judge_usd": {j: _from_pico(p) for j, p in by_judge_pico.items()},
                "by_judge_tokens": by_judge_tokens,
            }

    def to_dict(self) -> Dict[str, Any]:
        """Materialize a full legacy-compatible spend.json dict reading authoritative metadata from SQLite."""
        with self.lock:
            self._ensure_open()
            return _build_doc_from_conn(self._conn, self.db_path)

    def export_json(self, dest_path: Optional[Path | str] = None, *, overwrite: bool = False) -> Path:
        """Export a full legacy-compatible spend.json snapshot atomically.

        When exporting to the canonical sibling ``spend.json``:
        - Serializes with opening under ``.<stem>.init.lock``.
        - Refuses stale or already-fenced handles (verifies ``writer_epoch`` and
          ``exported_fenced == 0`` inside ``BEGIN IMMEDIATE``).
        - Refuses while another writer holds a live ``reserved`` attempt (or while
          this handle holds an active unstopped reservation that can still settle).
        - Durably fences ALL open handles (increments ``writer_epoch`` and sets
          ``exported_fenced = 1``) and sets ``self.stopped = True`` before writing.
        - Verifies sibling SHA-256 and uses crash-safe ``pending_json_sha256``.

        When exporting to a non-sibling destination:
        - Refuses internal ledger files and defaults to atomic no-clobber creation.
        """
        target = Path(dest_path) if dest_path is not None else self.legacy_json_path
        target_real = os.path.realpath(str(target))
        if target_real in _protected_ledger_paths(self.db_path, self.legacy_json_path):
            raise RuntimeError(f"Refusing to export JSON over internal ledger file: {target}")

        is_sibling = target_real == self._sibling_json_real
        if is_sibling:
            with _init_open_lock(self.db_path):
                with self.lock:
                    self._ensure_open()
                    self._conn.execute("BEGIN IMMEDIATE")
                    try:
                        row = self._conn.execute(
                            "SELECT m.tombstone_json_sha256, m.last_exported_json_sha256, "
                            "       m.imported_from_json_sha256, m.pending_json_sha256, "
                            "       m.writer_epoch, c.exported_fenced "
                            "FROM ledger_meta m JOIN ledger_counters c ON c.id = m.id "
                            "WHERE m.id = 1"
                        ).fetchone()
                        if row is None:
                            raise RuntimeError("Corrupt ledger missing metadata/counters")
                        (
                            tomb_sha,
                            last_exp_sha,
                            imp_sha,
                            pending_sha,
                            cur_epoch,
                            exported_fenced,
                        ) = row

                        if int(exported_fenced) != 0 or int(cur_epoch) != self._writer_epoch:
                            raise RuntimeError(
                                "Refusing sibling export from stale or already-fenced handle "
                                "(use export_sqlite_readonly() for read-only snapshots)"
                            )

                        # Refuse publishing a final sibling snapshot while ANY reservation still has a live
                        # owner capable of changing its state (either another writer handle, or a still-owned
                        # token on this handle — whether pre-send, dispatched, or after another call stopped).
                        # Genuinely abandoned rows (whose owner token was already relinquished on failed settle)
                        # are permitted so interrupted-settlement exits can export cleanly.
                        live_reserved = self._conn.execute(
                            "SELECT attempt_key, owner_token FROM attempts WHERE status = 'reserved'"
                        ).fetchall()
                        own_prefix = f"{self._handle_id}:"
                        for rkey, rtok in live_reserved:
                            if rtok is None or not str(rtok).startswith(own_prefix):
                                raise RuntimeError(
                                    f"Refusing sibling export while another writer holds live reservation {rkey} "
                                    "(use export_sqlite_readonly() for read-only snapshots)"
                                )
                            if self._owned_tokens.get(rkey) == str(rtok):
                                raise RuntimeError(
                                    f"Refusing sibling export while live reservation {rkey} is still owned "
                                    "(settle, mark uncertain, or cancel owned reservations first, or use "
                                    "export_sqlite_readonly() for diagnostics)"
                                )

                        allowed = {s for s in (tomb_sha, last_exp_sha, imp_sha, pending_sha) if s is not None}
                        if target.is_file():
                            cur_sha = _sha256_bytes(target.read_bytes())
                            if cur_sha not in allowed:
                                raise RuntimeError(
                                    f"Refusing to overwrite unowned or externally modified {target}"
                                )
                        doc = _build_doc_from_conn(self._conn, self.db_path)
                        payload = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
                        new_sha = _sha256_bytes(payload)

                        self.stopped = True
                        self._conn.execute(
                            "UPDATE ledger_meta SET writer_epoch = ?, pending_json_sha256 = ? WHERE id = 1",
                            (int(cur_epoch) + 1, new_sha),
                        )
                        self._conn.execute(
                            "UPDATE ledger_counters SET exported_fenced = 1 WHERE id = 1"
                        )
                        self._conn.execute("COMMIT")
                    except BaseException:
                        if self._conn.in_transaction:
                            self._conn.execute("ROLLBACK")
                        raise

                    _atomic_write_bytes(target, payload, mode=0o600, no_clobber=False)

                    self._conn.execute("BEGIN IMMEDIATE")
                    try:
                        self._conn.execute(
                            "UPDATE ledger_meta SET last_exported_json_sha256 = ?, pending_json_sha256 = NULL "
                            "WHERE id = 1",
                            (new_sha,),
                        )
                        self._conn.execute("COMMIT")
                    except BaseException:
                        if self._conn.in_transaction:
                            self._conn.execute("ROLLBACK")
                        raise
                    return target

        with self.lock:
            self._ensure_open()
            doc = self.to_dict()
        payload = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
        return _atomic_write_bytes(target, payload, mode=0o600, no_clobber=not overwrite)


def _connect_sqlite_readonly(path: Path) -> sqlite3.Connection:
    """Open SQLite strictly read-only with properly escaped file URI.

    Falls back to ``immutable=1`` ONLY when no non-empty ``-wal`` sidecar exists
    next to the resolved database path, so uncheckpointed WAL frames are never dropped.
    """
    resolved = path.resolve()
    base_uri = resolved.as_uri()
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(f"{base_uri}?mode=ro", uri=True, timeout=30.0)
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return conn
    except sqlite3.OperationalError as exc:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        wal_path = Path(str(resolved) + "-wal")
        if wal_path.exists() and wal_path.stat().st_size > 0:
            raise RuntimeError(
                f"Cannot read WAL database {resolved} in a read-only location while non-empty "
                f"{wal_path.name} exists (immutable=1 would ignore uncheckpointed WAL frames)"
            ) from exc
        return sqlite3.connect(f"{base_uri}?mode=ro&immutable=1", uri=True, timeout=30.0)


def load_spend_doc(path: Path | str) -> Dict[str, Any]:
    """Read a SQLite SpendLedger (v2 or v1) or a legacy spend.json into the legacy dict schema."""
    p = Path(path)
    if p.suffix.lower() in SQLITE_SUFFIXES or _is_sqlite_file(p):
        conn = _connect_sqlite_readonly(p)
        try:
            return _build_doc_from_conn(conn, p)
        finally:
            conn.close()
    doc = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(doc, dict):
        sq = doc.get("sqlite_ledger")
        atts = doc.get("attempts")
        if (isinstance(sq, dict) and sq.get("active")) or (
            isinstance(atts, dict) and TOMBSTONE_ATTEMPT_KEY in atts
        ):
            db_hint = sq.get("db_file") if isinstance(sq, dict) else p.with_suffix(".sqlite3").name
            raise RuntimeError(
                f"{p} is a SQLite SpendLedger tombstone, not a real spend ledger; "
                f"inspect the SQLite database ({db_hint}) directly"
            )
    return doc


def export_sqlite_readonly(db_path: Path | str, dest_json: Path | str) -> Path:
    """Read-only no-clobber export of a SQLite ledger (v2 or v1, including crashed/stopped ledgers)."""
    db = Path(db_path)
    dest = Path(dest_json)
    sibling_json = db.with_suffix(".json")
    dest_real = os.path.realpath(str(dest))
    if dest_real in _protected_ledger_paths(db, sibling_json):
        raise RuntimeError(f"Refusing to export JSON over internal ledger file: {dest}")
    doc = load_spend_doc(db)
    return atomic_write_json(dest, doc, no_clobber=True)


def _cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Inspect or export a SQLite SpendLedger read-only.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_exp = sub.add_parser("export", help="Export a SQLite ledger to a new legacy-compatible JSON file read-only")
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
