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
- O(1) per-call reserve/settle/uncertain/committed/unparsed_retry_count and
  O(1) point lookups on ``ledger.doc["attempts"][key]`` (zero whole-history
  table scans or JSON rewrites on the hot path).
- Exact integer picodollar accounting (1 USD = 10^12 picodollars) to eliminate
  cumulative floating-point drift across tens of thousands of calls.
- Concurrent worker deduplication: if two workers race on the same attempt key
  in-process, the second waits for the first to settle and reuses the settled
  row without double-dispatching; if ``settle`` or ``uncertain`` raises
  (including JSON serialization errors), blocked waiters are always released
  and fail closed without replaying.
- Serialized first-open / legacy JSON migration (exclusive flock + atomic
  no-clobber link): concurrent openers cannot overwrite a newer DB or lose a
  prior reservation; legacy ``spend.json`` is never modified in place.
- Non-destructive directory creation: newly created directories get mode 0700
  and newly created DB/sidecar/lock files get mode 0600, while preexisting
  parent directories are never ``chmod``-ed.
- On-demand atomic ``export_json()`` snapshot and ``load_spend_doc()`` reader
  for downstream JSON consumers and recovery tooling.
"""
from __future__ import annotations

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
import threading
import time
from typing import Any, Dict, Optional, Tuple


SCHEMA_VERSION = 1
PICO_PER_USD = 1_000_000_000_000  # 10^12 picodollars per USD
EPS_PICO = 1_000                  # 1e-9 USD tolerance (matches legacy 1e-9)
SQLITE_SUFFIXES = (".sqlite3", ".sqlite", ".db")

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
    """Extract (judge, item_key, attempt_index, is_retry) from an attempt key."""
    if not isinstance(key, str) or not key:
        raise ValueError(f"Invalid attempt key: {key!r}")
    parts = key.split(":")
    judge = parts[0]
    item_key = parts[1] if len(parts) >= 2 else key
    attempt_index = 0
    if len(parts) >= 2:
        try:
            attempt_index = int(parts[-1])
        except ValueError:
            attempt_index = 0
    is_retry = 1 if (key.endswith(":1") or attempt_index >= 1) else 0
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


def ensure_private_dir(directory: Path | str) -> Path:
    """Create missing directories with mode 0700 without ever chmodding preexisting directories."""
    d = Path(directory)
    if d.exists():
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
            # Preexisting or created concurrently; never chmod it.
            continue
        try:
            os.chmod(p, 0o700)
        except OSError:
            pass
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


def atomic_write_json(path: Path, data: Any) -> Path:
    """Write JSON atomically with file + directory fsync and 0600 permissions."""
    dest = Path(path)
    ensure_private_dir(dest.parent)
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    try:
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        os.chmod(tmp, 0o600)
        os.replace(tmp, dest)
        _fsync_dir(dest.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return dest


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
) -> Tuple[Path, Optional[Path]]:
    """Map caller path (spend.json or spend.sqlite3) to (db_path, legacy_json_path)."""
    p = Path(path)
    if p.suffix.lower() in SQLITE_SUFFIXES:
        db_path = p
        json_path = Path(legacy_json_path) if legacy_json_path is not None else None
    elif p.suffix.lower() == ".json":
        db_path = p.with_suffix(".sqlite3")
        json_path = Path(legacy_json_path) if legacy_json_path is not None else p
    else:
        db_path = p.with_suffix(p.suffix + ".sqlite3") if p.suffix else Path(str(p) + ".sqlite3")
        json_path = Path(legacy_json_path) if legacy_json_path is not None else None
    return db_path, json_path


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
            imported_from_json_sha256 TEXT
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
    conn.execute("CREATE INDEX IF NOT EXISTS idx_attempts_item_key ON attempts(item_key)")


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

    def __getitem__(self, key: str) -> Any:
        if key == "cap_usd":
            return self._ledger.cap
        if key == "provenance":
            return self._ledger.provenance
        if key == "attempts":
            return self._attempts
        if key == "session_id" and self._ledger.session_id is not None:
            return self._ledger.session_id
        if key == "max_unparsed_retries" and self._ledger.max_unparsed_retries is not None:
            return self._ledger.max_unparsed_retries
        if key == "max_attempts" and self._ledger.max_attempts is not None:
            return self._ledger.max_attempts
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        yield "cap_usd"
        yield "provenance"
        yield "attempts"
        if self._ledger.session_id is not None:
            yield "session_id"
        if self._ledger.max_unparsed_retries is not None:
            yield "max_unparsed_retries"
        if self._ledger.max_attempts is not None:
            yield "max_attempts"

    def __len__(self) -> int:
        n = 3
        if self._ledger.session_id is not None:
            n += 1
        if self._ledger.max_unparsed_retries is not None:
            n += 1
        if self._ledger.max_attempts is not None:
            n += 1
        return n


class SpendLedger:
    """Durable SQLite pre-dispatch spend ledger (O(1) hot path, WAL + FULL sync).

    Compatible with existing ``judge_fresh_block.SpendLedger`` consumers while
    eliminating whole-history scans and repeated JSON rewrites.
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

        self.db_path, self.legacy_json_path = _resolve_paths(
            Path(path),
            Path(legacy_json_path) if legacy_json_path is not None else None,
        )
        # Preserve .path attribute pointing at the live SQLite ledger file.
        self.path = self.db_path
        ensure_private_dir(self.db_path.parent)

        # RLock so callers doing `with ledger.lock: ledger.committed()` never deadlock.
        self.lock = threading.RLock()
        self._inflight: Dict[str, threading.Event] = {}
        self.stopped = False
        self._closed = False
        self._imported_from_json_sha256: Optional[str] = None

        with _init_open_lock(self.db_path):
            db_existed = self.db_path.exists() and self.db_path.stat().st_size > 0
            if not db_existed and self.legacy_json_path is not None and self.legacy_json_path.is_file():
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

    def _import_legacy_json(self, json_path: Path) -> bool:
        """Validate a legacy settled-only spend.json and publish into SQLite with atomic no-clobber.

        Returns True if this call published the new DB file, or False if another opener
        already published ``self.db_path`` first (never overwrites an existing DB).
        """
        raw = json_path.read_bytes()
        raw_sha = _sha256_bytes(raw)
        legacy = json.loads(raw.decode("utf-8"))
        if not isinstance(legacy, dict) or not {"cap_usd", "provenance", "attempts"} <= set(legacy.keys()):
            raise RuntimeError("Invalid legacy spend.json schema")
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
                " max_unparsed_retries, max_attempts, created_at, imported_from_json_sha256) "
                "VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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

            # Under _init_open_lock, an empty 0-byte leftover can only come from an aborted pre-schema open.
            if self.db_path.exists() and self.db_path.stat().st_size == 0:
                try:
                    self.db_path.unlink()
                except FileNotFoundError:
                    pass

            published = False
            try:
                os.link(str(tmp_db), str(self.db_path))
                published = True
            except FileExistsError:
                # Never clobber an existing DB that appeared concurrently.
                published = False
            except OSError as exc:
                if exc.errno in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV):
                    # Fallback on filesystems without hardlink support (still serialized under _init_open_lock).
                    if not (self.db_path.exists() and self.db_path.stat().st_size > 0):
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
                    "max_unparsed_retries, max_attempts, imported_from_json_sha256 "
                    "FROM ledger_meta WHERE id = 1"
                ).fetchone()
                if meta is None:
                    now = time.time()
                    self._conn.execute(
                        "INSERT INTO ledger_meta "
                        "(id, schema_version, cap_usd, cap_pico, provenance_json, session_id, "
                        " max_unparsed_retries, max_attempts, created_at, imported_from_json_sha256) "
                        "VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                        (
                            SCHEMA_VERSION,
                            self.cap,
                            self._cap_pico,
                            self._provenance_json,
                            self.session_id,
                            self.max_unparsed_retries,
                            self.max_attempts,
                            now,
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
                ) = meta
                if int(schema_ver) != SCHEMA_VERSION:
                    raise RuntimeError(f"Unsupported spend ledger schema version: {schema_ver}")
                if float(cap_usd) != self.cap or prov_json != self._provenance_json:
                    raise RuntimeError("Ledger cap or provenance changed")
                if sess_id != self.session_id:
                    raise RuntimeError("Ledger session_id changed")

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

                # O(1) indexed check for any non-settled attempt (reserved, unknown, reservation_exceeded).
                non_settled = self._conn.execute(
                    "SELECT attempt_key, status FROM attempts WHERE status != 'settled' LIMIT 1"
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
                self._conn.execute("COMMIT")
            except Exception:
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
            RuntimeError on stop, non-settled duplicate, retry limit, attempt ceiling, or cap exhaustion.
        """
        amount_usd = float(amount)
        amount_pico = _to_pico(amount_usd)
        judge, item_k, att_idx, is_retry = _parse_attempt_key(key)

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
                        if status == "reserved" and key in self._inflight:
                            wait_event = self._inflight[key]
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
                        self._inflight[key] = threading.Event()
                        return True
                except Exception:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                    raise

            # Concurrent in-process duplicate: wait outside self.lock until owner finishes.
            if wait_event is not None:
                wait_event.wait()

    def settle(self, key: str, row: Dict[str, Any], cost: float) -> None:
        """Atomically settle a reserved attempt with actual usage cost and result row (O(1)).

        Always releases any blocked duplicate in-process waiters in ``finally`` even if
        serialization (``json.dumps``), cost validation, or SQLite execution raises.
        """
        with self.lock:
            ev = self._inflight.get(key)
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
            except Exception:
                if ev is not None:
                    self.stopped = True
                raise
            finally:
                if ev is not None:
                    self._inflight.pop(key, None)
                    ev.set()

    def uncertain(self, key: str, error_type: str) -> None:
        """Mark a reserved attempt as uncertain/unknown, durably stopping dispatch across all handles (O(1))."""
        with self.lock:
            ev = self._inflight.get(key)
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
                    self.stopped = True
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

            # Token usage is stored inside row_json; stream row_json once only at end-of-run summary.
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
        """Materialize a full legacy-compatible spend.json dict (for end-of-run export / auditing)."""
        with self.lock:
            self._ensure_open()
            attempts: Dict[str, Dict[str, Any]] = {}
            cur = self._conn.execute(
                "SELECT attempt_key, status, reserved_usd, usage_cost_usd, error_type, row_json "
                "FROM attempts ORDER BY rowid"
            )
            for k, st, res, cost, err, rj in cur:
                attempts[k] = _row_to_attempt_dict(st, res, cost, err, rj)
            out: Dict[str, Any] = {
                "cap_usd": self.cap,
                "provenance": self.provenance,
                "attempts": attempts,
            }
            if self.session_id is not None:
                out["session_id"] = self.session_id
            if self.max_unparsed_retries is not None:
                out["max_unparsed_retries"] = self.max_unparsed_retries
            if self.max_attempts is not None:
                out["max_attempts"] = self.max_attempts
            return out

    def export_json(self, dest_path: Optional[Path | str] = None) -> Path:
        """Export a full legacy-compatible spend.json snapshot atomically (once at end-of-run or on demand)."""
        target = Path(dest_path) if dest_path is not None else (
            self.legacy_json_path if self.legacy_json_path is not None else self.db_path.with_suffix(".json")
        )
        return atomic_write_json(target, self.to_dict())


SQLiteSpendLedger = SpendLedger


def load_spend_doc(path: Path | str) -> Dict[str, Any]:
    """Read either a SQLite SpendLedger (.sqlite3/.db) or a legacy spend.json into the legacy dict schema."""
    p = Path(path)
    if p.suffix.lower() in SQLITE_SUFFIXES or (p.is_file() and p.read_bytes()[:16] == b"SQLite format 3\x00"):
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=30.0)
        try:
            meta = conn.execute(
                "SELECT cap_usd, provenance_json, session_id, max_unparsed_retries, max_attempts "
                "FROM ledger_meta WHERE id = 1"
            ).fetchone()
            if meta is None:
                raise RuntimeError(f"Empty or corrupt SQLite spend ledger: {p}")
            cap_usd, prov_json, sess_id, max_retries, max_attempts = meta
            attempts: Dict[str, Dict[str, Any]] = {}
            for k, st, res, cost, err, rj in conn.execute(
                "SELECT attempt_key, status, reserved_usd, usage_cost_usd, error_type, row_json "
                "FROM attempts ORDER BY rowid"
            ):
                attempts[k] = _row_to_attempt_dict(st, res, cost, err, rj)
            out: Dict[str, Any] = {
                "cap_usd": float(cap_usd),
                "provenance": json.loads(prov_json),
                "attempts": attempts,
            }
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
