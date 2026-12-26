"""Single-request HTTP judging entrypoint backed by the SQLite SpendLedger.

Reuses ``judge_fresh_block_sqlite.py`` (O(1) SQLite WAL+FULL SpendLedger) with
single-request HTTP transport for Judge 1 (zero automatic SDK retries) and the
standard OpenAI single-request HTTP transport for Judge 2. Supports
``--transport-export <path>`` code SHA-256 verification requiring pins for the
running SQLite ledger, entrypoint, and transport wrapper. No credentials are
printed or stored by this module.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import judge_fresh_block_sqlite as J

API = "https://api.anthropic.com/v1"
VERSION = "2026-10-21"
ORIGINAL_CALL = J.EJ.call
REQUIRED_TRANSPORT_PIN_PATHS = (
    "src/spend_ledger.py",
    "scripts/relapse_bypass/judge_fresh_block_sqlite.py",
    "scripts/relapse_bypass/one_request_judge_sqlite.py",
)


def post_once(text, token, *, url=API + "/messages"):
    body = {
        "model": "claude-opus-5-5",
        "max_tokens": 2000,
        "messages": [{"role": "user", "content": text}],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": "Bearer " + token,
            "anthropic-version": VERSION,
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=240) as response:
        result = json.load(response)
    return "".join(b.get("text", "") for b in result["content"] if b.get("type") == "text"), {
        k: result["usage"].get(k) for k in ("input_tokens", "output_tokens")
    }


def credential():
    if os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/") not in {"", "https://api.anthropic.com"}:
        raise RuntimeError("Custom Anthropic routing requires explicit transport verification")
    p = subprocess.run(
        ["ant", "auth", "print-credentials", "--access-token"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if p.returncode or not p.stdout.strip():
        raise RuntimeError("Could not retrieve the active CLI credential")
    return p.stdout.strip()


def verify_access(token):
    req = urllib.request.Request(
        API + "/models/claude-opus-5-5",
        headers={"Authorization": "Bearer " + token, "anthropic-version": VERSION},
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        result = json.load(response)
    if result.get("id") != "claude-opus-5-5":
        raise RuntimeError("Judge availability changed")


def verify_transport_export(export_path: Path) -> None:
    """Verify code SHA-256 pins in a TRANSPORT_EXPORT.json record, requiring pins for all running SQLite files."""
    record = json.loads(Path(export_path).read_text(encoding="utf-8"))
    pins = record.get("code_sha256")
    if not isinstance(pins, dict) or not pins:
        raise RuntimeError(f"Invalid transport export missing code_sha256: {export_path}")
    missing = [p for p in REQUIRED_TRANSPORT_PIN_PATHS if p not in pins]
    if missing:
        raise RuntimeError(
            f"Transport export must pin running SQLite scorer files; missing: {missing}"
        )
    base_dir = Path(export_path).resolve().parent.parent
    for rel_path, expected in pins.items():
        candidate = REPO_ROOT / rel_path
        if not candidate.is_file():
            candidate = base_dir / rel_path
        if not candidate.is_file() or J.sha_file(candidate) != expected:
            raise RuntimeError(f"Transport or scorer implementation changed: {rel_path}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["--verify-access-only"]:
        verify_access(credential())
        print(json.dumps({
            "access_verified": True,
            "model_calls": 0,
            "ledger_backend": "sqlite",
            "code_sha256": {**J.code_sha256_record(), "transport_wrapper": J.sha_file(Path(__file__))},
        }))
        return

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--transport-export", type=Path, default=None)
    known, filtered = ap.parse_known_args(argv)

    if known.transport_export is not None:
        verify_transport_export(known.transport_export)

    if "--check-only" not in filtered:
        token = credential()
        verify_access(token)

        def dispatch(judge, text, seed=0):
            if judge == "1":
                return post_once(text, token)
            return ORIGINAL_CALL(judge, text, seed)

        dispatch._single_request_j1 = True  # type: ignore[attr-defined]
        dispatch._transport_name = "anthropic_http_single_request"  # type: ignore[attr-defined]
        dispatch._transport_name_j2 = "openai_http_single_request"  # type: ignore[attr-defined]
        J.EJ.call = dispatch
    try:
        J.main(filtered)
    finally:
        J.EJ.call = ORIGINAL_CALL


if __name__ == "__main__":
    main()
