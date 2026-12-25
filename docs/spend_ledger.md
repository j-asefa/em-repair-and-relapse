# SQLite SpendLedger for Metered Judge Runs

`src/spend_ledger.py` provides an O(1) SQLite-backed replacement for the legacy whole-file JSON `SpendLedger` used in earlier judging scripts.

Historical `scripts/relapse_bypass/judge_fresh_block.py` is intentionally left untouched because its SHA-256 (`01d4976585...`) is pinned in frozen study manifests and transport provenance files. **New judging runs opt in explicitly** via the SQLite entrypoints or by importing `spend_ledger`.

## Opt-in Entrypoints

1. **Standard CLI judging run**:
   - Use `scripts/relapse_bypass/judge_fresh_block_sqlite.py` in place of `judge_fresh_block.py`.
   - For single-request HTTP transport (no SDK automatic retries), use `scripts/relapse_bypass/one_request_judge_sqlite.py`.
   - Supports `--session-id <id>` (persisted and enforced on reopen) and `--no-export-json` (skips the final end-of-run `spend.json` snapshot export).
   - Live state is stored in `<out-dir>/spend.sqlite3`. Unless `--no-export-json` is passed, a legacy-compatible `<out-dir>/spend.json` snapshot is exported atomically once at completion.

2. **Custom study wrappers (e.g., `numeric_judging.py`, `scoring_workload.py`, or pooled judging scripts)**:
   - Put `src/` on `sys.path` and import `SpendLedger` and `load_spend_doc`:
     ```python
     from spend_ledger import SpendLedger, load_spend_doc
     ```
     Or replace `import judge_fresh_block as J` with `import judge_fresh_block_sqlite as J`.
   - Existing consumer patterns remain compatible:
     - `ledger.reserve(key, amount)`, `ledger.settle(key, row, cost)`, `ledger.uncertain(key, error_type)`
     - `ledger.committed()`, `ledger.unparsed_retry_count()`, `ledger.get_row(key)`, `ledger.summary_stats()`
     - Reentrant `with ledger.lock:` and O(1) point lookups via `ledger.doc["attempts"][key]`
     - End-of-run JSON export via `ledger.export_json()` and unified reader `load_spend_doc(path)` (accepts either `.sqlite3` or `.json`).

## Safe Legacy `spend.json` Resume

When `SpendLedger` is opened with a legacy `spend.json` path (or with `legacy_json_path=<out-dir>/spend.json`) and `<out-dir>/spend.sqlite3` does not yet exist:

1. **Serialized first-open & atomic no-clobber**: First-open and migration are serialized across threads and OS processes with an exclusive `flock` init lock (`.spend.sqlite3.init.lock`), rechecking whether `spend.sqlite3` already exists inside the lock and publishing the imported database via atomic no-clobber `os.link()`. Concurrent openers cannot overwrite a newer DB or lose an active reservation.
2. **Strict validation before migration**: `cap_usd`, `provenance`, optional `session_id`, and any persisted `max_unparsed_retries` / `max_attempts` ceilings are validated, and every attempt in `spend.json` must have `status == "settled"`. Unsettled (`reserved`, `unknown`, `reservation_exceeded`) or mismatched legacy files are refused without creating `spend.sqlite3`.
3. **Read-only on legacy input**: The legacy `spend.json` is never modified during open or during per-call judging operations. Only an explicit `ledger.export_json()` call writes a new JSON snapshot.

## Durability, Concurrency, and Permission Invariants

- **WAL + FULL sync + `BEGIN IMMEDIATE`**: Every reservation, settlement, and uncertain transition commits durably in O(1) with exact integer picodollar counters (`1 USD = 10^12` picodollars) and zero full-table scans (`SCAN attempts`) on the hot path.
- **Cross-handle durable stop**: Recording an `unknown` (via `uncertain()`) or `reservation_exceeded` (via `settle()`) attempt persists a durable stop flag in `ledger_counters`. Any already-open concurrent handle checks this flag transactionally inside `BEGIN IMMEDIATE` before dispatching new requests and fails closed without scanning `attempts`.
- **Persisted retry and attempt ceilings**: `max_unparsed_retries` and `max_attempts` are persisted in `ledger_meta`. Reopening with looser or omitted ceilings is refused (`RuntimeError`). Tightening a ceiling persists the tighter bound so concurrent handles enforce it immediately.
- **Concurrent duplicate deduplication**: In-process duplicate workers hitting the same attempt key wait outside `ledger.lock` and reuse the settled row without double-dispatching. If `settle()` or `uncertain()` raises (including JSON serialization errors or invalid costs), blocked waiters are always released in `finally` and fail closed without replaying.
- **Non-destructive permissions**: Preexisting parent directories are never `chmod`-ed by either `src/spend_ledger.py` or `judge_fresh_block_sqlite.py`. Newly created directories receive mode `0700`, and newly created DB, `-wal`, `-shm`, lock, and exported JSON files receive mode `0600`.
