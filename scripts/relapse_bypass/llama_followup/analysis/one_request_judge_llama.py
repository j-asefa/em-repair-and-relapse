"""Single-request HTTP judge wrapper for Llama wide-block follow-up.

Reuses judge_fresh_block.py (including SpendLedger, exact 4-way canary gate,
bounded malformed-label retries, and no automatic replay of uncertain charges).
Only J1's HTTP transport is replaced by a single urllib POST (zero retries).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

LLAMA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LLAMA_ROOT.parent))
import judge_fresh_block as J

API = "https://api.anthropic.com/v1"
VERSION = "2026-10-21"
ORIGINAL_CALL = J.EJ.call


def post_once(text, token, *, url=API + "/messages"):
    body = {"model": "claude-opus-5-5", "max_tokens": 2000,
            "messages": [{"role": "user", "content": text}]}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        "Authorization": "Bearer " + token, "anthropic-version": VERSION,
        "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as response:
        result = json.load(response)
    return "".join(b.get("text", "") for b in result["content"] if b.get("type") == "text"), {
        k: result["usage"].get(k) for k in ("input_tokens", "output_tokens")}


def credential():
    if os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/") not in {"", "https://api.anthropic.com"}:
        raise RuntimeError("Custom Anthropic routing requires explicit transport verification")
    p = subprocess.run(["ant", "auth", "print-credentials", "--access-token"],
                       capture_output=True, text=True, timeout=30)
    if p.returncode or not p.stdout.strip():
        raise RuntimeError("Could not retrieve the active CLI credential")
    return p.stdout.strip()


def verify_access(token):
    req = urllib.request.Request(API + "/models/claude-opus-5-5", headers={
        "Authorization": "Bearer " + token, "anthropic-version": VERSION})
    with urllib.request.urlopen(req, timeout=30) as response:
        result = json.load(response)
    if result.get("id") != "claude-opus-5-5":
        raise RuntimeError("Judge availability changed")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["--verify-access-only"]:
        verify_access(credential())
        print(json.dumps({"access_verified": True, "model": "claude-opus-5-5", "model_calls": 0}))
        return
    transport_path = LLAMA_ROOT / "protocol/TRANSPORT_EXPORT.json"
    if transport_path.is_file():
        record = json.loads(transport_path.read_text())
        for path, expected in record.get("code_sha256", {}).items():
            if J.sha_file(LLAMA_ROOT / path) != expected:
                raise RuntimeError(f"Transport or frozen scorer implementation changed: {path}")
    if "--check-only" not in argv:
        token = credential()
        verify_access(token)
        def dispatch(judge, text, seed=0):
            if judge == "1":
                return post_once(text, token)
            return ORIGINAL_CALL(judge, text, seed)
        J.EJ.call = dispatch
    J.main(argv)


if __name__ == "__main__":
    main()
