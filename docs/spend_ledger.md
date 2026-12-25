# SQLite SpendLedger for Metered Judge Runs

`src/spend_ledger.py` provides an O(1) SQLite-backed replacement for the legacy whole-file JSON `SpendLedger` used in earlier judging scripts.

Historical `scripts/relapse_bypass/judge_fresh_block.py` is intentionally left untouched because its SHA-256 (`01d4976585...`) is pinned in frozen study manifests and transport provenance files. **New judging runs opt in explicitly** via the SQLite entrypoints or by importing `spend_ledger`.

## Opt-in Entrypoints

1. **Standard CLI judging run**:
   - Use `scripts/relapse_bypass/judge_fresh_block_sqlite.py` in place of `judge_fresh_block.py`.
   - For single-request HTTP transport (no SDK automatic retries), use `scripts/relapse_bypass/one_request_judge_sqlite.py`. Pass `--transport-export <path/to/TRANSPORT_EXPORT.json>` to enforce `code_sha256` pins before dispatch.
   - New study manifests should pin `src/spend_ledger.py`, `scripts/relapse_bypass/judge_fresh_block_sqlite.py`, and (when used) `scripts/relapse_bypass/one_request_judge_sqlite.py` under `code_sha256`. `judge_fresh_block_sqlite.py` automatically verifies `manifest["code_sha256"]` when present and records `code_sha256` in `judge_complete.json`.
   - Supports `--session-id <id>` (persisted and enforced on reopen) and `--no-export-json` (skips the exit-time `spend.json` snapshot export; the active tombstone remains in `spend.json` so pinned legacy scripts still fail closed).
   - Live state is stored in `<out-dir>/spend.sqlite3`. Unless `--no-export-json` is passed, `judge_fresh_block_sqlite.py` exports a legacy-compatible `<out-dir>/spend.json` snapshot in a `finally` block on both normal and interrupted/error exits.

2. **Custom study wrappers**:
   - Put `src/` on `sys.path` and import `SpendLedger` and `load_spend_doc`:
     ```python
     from spend_ledger import SpendLedger, load_spend_doc
     ```
     Or replace `import judge_fresh_block as J` with `import judge_fresh_block_sqlite as J`.
   - Existing read/dispatch patterns remain compatible:
     - `ledger.reserve(key, amount)`, `ledger.settle(key, row, cost)`, `ledger.uncertain(key, error_type)`
     - `ledger.committed()`, `ledger.unparsed_retry_count()`, `ledger.unknown_count()`, `ledger.get_row(key)`, `ledger.summary_stats()`
     - Reentrant `with ledger.lock:` and O(1) point lookups via `ledger.doc["attempts"][key]`
     - End-of-run JSON export via `ledger.export_json()` and unified read-only reader `load_spend_doc(path)` (accepts `.sqlite3`, `.sqlite`, `.db`, or `.json`).
   - **Important caveats for existing helper scripts**:
     - Do **not** subclass `SpendLedger` to mutate `self.doc` directly or call a JSON `_save()` method (e.g., `DurableCappedSpendLedger` in `blind_step20_pooled_judging_v4.py`): `self.doc` is a read-only Mapping view over SQLite. Use `SpendLedger(..., max_attempts=..., session_id=...)` directly instead.
     - For O(1) health checks (instead of iterating `ledger.doc["attempts"].items()` on every call as in `numeric_judging._require_healthy_ledger`), use `ledger.unknown_count()`, `ledger.summary_stats()`, or `ledger.stopped`.

## Safe Legacy `spend.json` Resume & Cross-Format Split-Brain Protection

`SpendLedger` resolves the sibling `<stem>.json` automatically for `.sqlite3`, `.sqlite`, and `.db` paths, rejects conflicting sibling SQLite extensions under the same stem (e.g., `.db` next to `.sqlite3`), and determines whether a DB is initialized by checking for the `ledger_meta` row (never file size alone).

When `<out-dir>/spend.sqlite3` is not yet initialized and `<out-dir>/spend.json` exists:

1. **Serialized first-open & atomic no-clobber**: First-open and migration are serialized across threads and OS processes with an exclusive `flock` init lock (`.spend.sqlite3.init.lock`), rechecking `ledger_meta` inside the lock and publishing the imported database via atomic no-clobber `os.link()`. Concurrent openers cannot overwrite a newer DB or lose an active reservation.
2. **Strict validation & verbatim preservation**: `cap_usd`, `provenance`, optional `session_id`, and any persisted `max_unparsed_retries` / `max_attempts` ceilings are validated, and every attempt in `spend.json` must have `status == "settled"`. Unsettled (`reserved`, `unknown`, `reservation_exceeded`) or mismatched legacy files are refused without creating `spend.sqlite3`. Extra top-level legacy keys (such as `recovery` written by `prepare_judge_recovery.py` / `prepare_scoring_recovery.py`) are persisted in `ledger_meta` and written back verbatim on export so `recovery_accounting.validate_cap` and recovery chain walkers keep working.
3. **Original bytes preserved + legacy tombstone armed**: Before SQLite takes ownership of `<out-dir>/spend.json`, the exact original legacy bytes are backed up verbatim to `<out-dir>/spend.json.pre-sqlite` (`0400`, no-clobber). A legacy-schema tombstone (containing `__sqlite_ledger_active__` with `status: "unknown"`) is then written atomically to `<out-dir>/spend.json` so pinned legacy `judge_fresh_block.py` fails closed if pointed at the directory during or after an interrupted SQLite run.
4. **External modification detection**: Every open and sibling `export_json()` verifies that `<out-dir>/spend.json`'s SHA-256 matches the ledger's imported, tombstone, or last-exported SHA-256; any out-of-band edit to `spend.json` causes SQLite to refuse to open or overwrite.

## Recovery Procedure After a Stop or Crash

1. **Uncertain / reservation-exceeded / runtime stop (normal CLI exit)**: `judge_fresh_block_sqlite.py`'s `finally` block exports `<out-dir>/spend.json` containing all settled attempts plus the exact `unknown`, `reserved`, or `reservation_exceeded` row (and any `recovery` block). Both `spend.sqlite3` and `spend.json` fail closed against automatic replay. Pass `<out-dir>/spend.json` directly as `--source` to `prepare_judge_recovery.py` or `prepare_scoring_recovery.py` to stage an owner-authorized recovery directory with the uncertain reservation subtracted from the new cap.
2. **Hard crash (`SIGKILL`) or `--no-export-json` run**: `<out-dir>/spend.json` still contains the active tombstone (so legacy scripts fail closed) while `<out-dir>/spend.sqlite3` holds the durable `reserved` row. Export the interrupted SQLite ledger read-only without opening it for writes:
   ```bash
   python3 src/spend_ledger.py export <out-dir>/spend.sqlite3 <out-dir>/spend.interrupted.json
   ```
   Then inspect or pass `<out-dir>/spend.interrupted.json` to your recovery staging script.

## Durability, Concurrency, and Permission Invariants

- **WAL + FULL sync + `BEGIN IMMEDIATE`**: Every reservation, settlement, and uncertain transition commits durably in O(1) with exact integer picodollar counters (`1 USD = 10^12` picodollars) and zero full-table scans (`SCAN attempts`) on startup or the hot path.
- **Cross-handle durable stop**: `uncertain()` marks `self.stopped = True` immediately on entry (before SQLite I/O) and persists `stopped = 1` in `ledger_counters`; `settle()` fails closed on `reservation_exceeded` or validation/serialization errors. Every already-open concurrent handle checks `ledger_counters.stopped` transactionally inside `BEGIN IMMEDIATE` before dispatching new requests.
- **Persisted retry and attempt ceilings**: `max_unparsed_retries` (matching legacy `key.endswith(":1")` semantics) and `max_attempts` are persisted in `ledger_meta`. Reopening with looser or omitted ceilings is refused (`RuntimeError`). Tightening persists the tighter bound so concurrent handles enforce it immediately, and `to_dict()` / `export_json()` read authoritative ceilings from `ledger_meta`.
- **Concurrent duplicate deduplication**: In-process duplicate workers hitting the same attempt key wait outside `ledger.lock` with a bounded timeout (`inflight_wait_timeout`, default 300s), detect same-thread re-entrant `reserve()` self-deadlock, and always wake in `finally` if `settle()` or `uncertain()` raises (failing closed without replay).
- **Non-destructive permissions**: Preexisting parent directories are never `chmod`-ed by `src/spend_ledger.py` or `judge_fresh_block_sqlite.py`; preexisting group- or world-writable directories (`mode & 0o022 != 0`) are refused. Newly created directories receive `0700`, and newly created DB, `-wal`, `-shm`, lock, and exported JSON files receive `0600`.
