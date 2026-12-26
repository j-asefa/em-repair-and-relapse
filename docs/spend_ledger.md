# SQLite SpendLedger for Metered Judge Runs

`src/spend_ledger.py` provides an O(1) SQLite-backed replacement for the legacy whole-file JSON `SpendLedger` used in earlier judging scripts.

Historical `scripts/relapse_bypass/judge_fresh_block.py` is intentionally left untouched because its SHA-256 (`01d4976585...`) is pinned in frozen study manifests and transport provenance files. **New judging runs opt in explicitly** via the SQLite entrypoints or by importing `spend_ledger`.

## Opt-in Entrypoints

1. **Standard CLI judging run**:
   - Launch paid runs via `scripts/relapse_bypass/one_request_judge_sqlite.py` (which binds single-request HTTP transport for Judge 1 with zero automatic SDK retries and verifies `--transport-export <path/to/TRANSPORT_EXPORT.json>` when passed). Direct paid `--confirm-spend` launches of `scripts/relapse_bypass/judge_fresh_block_sqlite.py` (or direct `judge_item` calls with unpatched `ejudge_api.call`) are refused before dispatch so retry-capable `ant messages create` cannot run by mistake.
   - `scripts/relapse_bypass/judge_fresh_block_sqlite.py --check-only` remains safe for offline manifest/grid/cost validation without credentials or network access.
   - New study manifests can pin `spend_ledger` and `judge_entrypoint` (and optionally `transport_wrapper`) under `manifest["code_sha256"]` (both `spend_ledger` and `judge_entrypoint` are required when `code_sha256` is present; unknown keys or hash mismatches are rejected; when `transport_wrapper` is pinned, paid dispatch requires the verified single-request transport bound by `one_request_judge_sqlite.py`). `judge_fresh_block_sqlite.py` records both `code_sha256` and the active `transport` in `judge_complete.json`.
   - Supports `--session-id <id>` (persisted and enforced on reopen) and `--no-export-json` (skips the exit-time `spend.json` snapshot export; the active tombstone remains in `spend.json` so pinned legacy scripts and recovery stagers fail closed).
   - Live state is stored in `<out-dir>/spend.sqlite3`. Unless `--no-export-json` is passed, `judge_fresh_block_sqlite.py` exports `<out-dir>/spend.json` **before** writing `judge_complete.json` on success, and exports in a `finally` block on error or signal (`SIGTERM`/`SIGHUP`, preserving `SIG_IGN` such as under `nohup`) exits.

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
     - End-of-run JSON export via `ledger.export_json()` and unified read-only reader `load_spend_doc(path)` (accepts `.sqlite3`, `.sqlite`, `.db`, or non-tombstone `.json`).
   - **Important caveats for existing helper scripts**:
     - Do **not** subclass `SpendLedger` to mutate `self.doc` directly or call a JSON `_save()` method (e.g., `DurableCappedSpendLedger` in `blind_step20_pooled_judging_v4.py`): `self.doc` is a read-only Mapping view over SQLite. Use `SpendLedger(..., max_attempts=..., session_id=...)` directly, and when replacing `DurableCappedSpendLedger` across recovery hops, subtract prior non-settled attempts (`max_attempts = cumulative_ceiling - prior_non_settled_attempts`) so the cumulative attempt ceiling across the recovery chain is preserved.
     - For O(1) health checks (instead of iterating `ledger.doc["attempts"].items()` on every call as in `numeric_judging._require_healthy_ledger`), use `ledger.unknown_count()`, `ledger.summary_stats()`, or `ledger.stopped`.

## Safe Legacy `spend.json` Resume & Cross-Format Split-Brain Protection

`SpendLedger` uses **schema version 2** (`SCHEMA_VERSION = 2`), binds the active companion JSON strictly to the canonical `<stem>.json` sibling (persisted in `ledger_meta`; alternate `legacy_json_path` aliases and mixed-case `.JSON`/`.DB` siblings are refused), serializes first-open and sibling export per case-folded stem (`.<stem>.init.lock`), rejects conflicting sibling SQLite extensions under the same stem, and determines whether a DB is initialized by checking `ledger_meta` (never deleting unrelated SQLite databases; only empty 0-object `<=1`-page aborted files are cleaned).

- **Schema v1 compatibility & offline conversion**: Schema v1 SQLite ledgers (created by earlier pre-merge revisions) are refused cleanly on write-open without modifying them, and older v1 code refuses to open v2 ledgers. Leave active or unresolved v1 databases untouched. To convert a **settled** v1 ledger offline, export it read-only and resume in a fresh directory:
  ```bash
  python3 src/spend_ledger.py export <old-dir>/spend.sqlite3 <new-dir>/spend.json
  ```
  Opening `<new-dir>/spend.sqlite3` (or `<new-dir>/spend.json`) imports the settled JSON cleanly into schema v2.

When `<out-dir>/spend.sqlite3` is not yet initialized and `<out-dir>/spend.json` exists:

1. **Serialized first-open & atomic no-clobber**: First-open and migration are serialized across threads and OS processes with an exclusive `flock` init lock (`.<stem>.init.lock`), rechecking `ledger_meta` inside the lock and publishing the imported database via atomic no-clobber `os.link()`. Concurrent openers cannot overwrite a newer DB or lose an active reservation.
2. **Strict validation & verbatim preservation**: `cap_usd`, `provenance`, optional `session_id`, and any persisted `max_unparsed_retries` / `max_attempts` ceilings are validated, and every attempt in `spend.json` must have `status == "settled"`. Unsettled (`reserved`, `unknown`, `reservation_exceeded`) or mismatched legacy files are refused without creating `spend.sqlite3`. Extra top-level legacy keys (such as `recovery`) and per-attempt extra keys (such as `is_malformed_replacement`) are persisted in SQLite and written back verbatim on export.
3. **Original bytes preserved + fail-closed tombstone**: Before SQLite takes ownership of `<out-dir>/spend.json`, the exact original legacy bytes are backed up verbatim to `<out-dir>/spend.json.pre-sqlite` (`0400`, no-clobber). A deterministic legacy-schema tombstone (containing `__sqlite_ledger_active__` with `status: "sqlite_ledger_active"` and full-cap reservation) is then written atomically to `<out-dir>/spend.json` after committing its SHA in `ledger_meta`. Pinned `judge_fresh_block.py`, `prepare_judge_recovery.py`, `prepare_scoring_recovery.py`, `interrupted_recovery.py`, and `load_spend_doc()` all refuse this tombstone.
   - Note on `recovery_accounting.validate_cap`: run `validate_cap` **before** opening `SpendLedger` (against the prepared recovery `spend.json`) or **after** exit-time `export_json()` restores the full `spend.json` with its preserved `recovery` block. While SQLite is active (or after a `SIGKILL` before export), `spend.json` holds the fail-closed tombstone.
4. **External modification detection & crash-safe export**: Every open and sibling `export_json()` verifies `<out-dir>/spend.json`'s SHA-256 against the ledger's imported, tombstone, pending, or last-exported SHA-256; sibling `export_json()` builds its snapshot inside `BEGIN IMMEDIATE` and commits `pending_json_sha256` before writing. Non-sibling exports refuse internal ledger files and default to atomic no-clobber (`O_EXCL`/`os.link`).

## Recovery Procedure After a Stop or Crash

1. **Graceful termination (`SIGTERM` / `SIGHUP`)**: `judge_fresh_block_sqlite.py`'s signal handler immediately sets `ledger.stopped = True` (causing any reservation still mid-insert or pre-`begin_dispatch()` to cancel/roll back without calling the provider), allows already-dispatched calls to settle cleanly, and exports `<out-dir>/spend.json` containing only settled attempts (no `judge_complete.json`). Because all recorded attempts are settled, **resume simply by rerunning the same judging command** (reopening re-arms the tombstone and reuses settled results). Note: `SIGHUP` is left untouched when already ignored (`SIG_IGN`, e.g. `nohup ... &`).
2. **Uncertain (`unknown`) stop**: `judge_fresh_block_sqlite.py`'s `finally` block exports `<out-dir>/spend.json` containing all settled attempts plus the exact `unknown` row (and any `recovery` block). Both `spend.sqlite3` and `spend.json` fail closed against automatic replay. Pass `<out-dir>/spend.json` directly as `--source` to `prepare_judge_recovery.py` (for a single `unknown` attempt) or `prepare_scoring_recovery.py` (for `unknown`/`reserved` attempts) to stage an owner-authorized recovery directory.
3. **Reservation overrun (`reservation_exceeded`) or malformed-reply (`malformed_reply`) stop — manual reconciliation required**: Automated helpers (`prepare_judge_recovery.py`, `prepare_scoring_recovery.py`) **reject** `reservation_exceeded` ledgers and durable manual/malformed stops. When a ledger stops with all paid attempts settled (such as `malformed_reply`), JSON exports preserve the exact paid attempt cost AND include a `__ledger_stopped__` sentinel (`status: "ledger_stopped"`) plus top-level `ledger_stopped` metadata so legacy JSON readers, fresh SQLite imports, and automated recovery helpers all refuse automatic restart. Inspect `<out-dir>/spend.json` (or `load_spend_doc(<out-dir>/spend.sqlite3)`) against provider billing/logs, verify why usage exceeded the conservative bound or why the reply payload was malformed, adjust reservation bounds or transport parsing if needed, and stage any continuation manually with explicit owner authorization and conservative cap accounting.
4. **Hard crash (`SIGKILL`) or `--no-export-json` run**: `<out-dir>/spend.json` still contains the `sqlite_ledger_active` tombstone (refused by all legacy runners and recovery stagers) while `<out-dir>/spend.sqlite3` holds the durable `reserved` row. Export the interrupted SQLite ledger read-only to a new file without opening it for writes:
   ```bash
   python3 src/spend_ledger.py export <out-dir>/spend.sqlite3 <out-dir>/spend.interrupted.json
   ```
   Then inspect or pass `<out-dir>/spend.interrupted.json` to your recovery staging script (`prepare_scoring_recovery.py` for `reserved` rows, or manual reconciliation if needed).

## Durability, Concurrency, and Permission Invariants

- **WAL + FULL sync + `BEGIN IMMEDIATE`**: Every reservation, settlement, and uncertain transition commits durably in O(1) with exact integer picodollar counters (`1 USD = 10^12` picodollars) and zero full-table scans (`SCAN attempts`) on startup or the hot path.
- **Cross-handle durable stop**: `uncertain()` sets `self.stopped = True` before SQLite I/O and persists `stopped = 1` in `ledger_counters`; `settle()` sets `self.stopped = True` on any error and persists `stopped = 1` on `reservation_exceeded` or non-`RuntimeError` failures on owned in-flight keys. Every already-open concurrent handle checks `ledger_counters.stopped` transactionally inside `BEGIN IMMEDIATE` before dispatching new requests.
- **Persisted retry and attempt ceilings**: `max_unparsed_retries` (matching legacy `key.endswith(":1")` semantics) and `max_attempts` are persisted in `ledger_meta`. Reopening with looser or omitted ceilings is refused (`RuntimeError`). Tightening persists the tighter bound so concurrent handles enforce it immediately, and `to_dict()` / `export_json()` read authoritative ceilings from `ledger_meta`.
- **Concurrent duplicate deduplication**: In-process duplicate workers hitting the same attempt key wait outside `ledger.lock` with a bounded timeout (`inflight_wait_timeout`, default 300s), detect same-thread re-entrant `reserve()` self-deadlock, and always wake in `finally` if `settle()` or `uncertain()` raises.
- **Non-destructive permissions**: Preexisting parent directories are never `chmod`-ed by `src/spend_ledger.py` or `judge_fresh_block_sqlite.py`; preexisting group- or world-writable ledger directories (`mode & 0o022 != 0`) are refused. Newly created directories receive `0700`, and newly created DB, `-wal`, `-shm`, lock, and exported JSON files receive `0600`.
