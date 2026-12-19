import pytest

from source_capability import run_probe, require_capability
from test_numeric_judging import ledger, response, PRICE


def test_probe_reuses_settled_single_request_and_rejects_missing_capability(tmp_path):
    book = ledger(tmp_path, cap=.01)
    calls = []
    def send(body):
        calls.append(body)
        return response()
    first = run_probe(book, PRICE, send)
    assert run_probe(book, PRICE, send) == first
    assert len(calls) == 1 and first["passed"]
    report = {**first, "manifest_sha256": "a" * 64, "complete": True}
    require_capability(report, "a" * 64)
    with pytest.raises(RuntimeError, match="not established"):
        require_capability(report, "b" * 64)
    report["has_populated_top_logprobs"] = False
    with pytest.raises(RuntimeError, match="not established"):
        require_capability(report, "a" * 64)


def test_probe_does_not_substitute_sampled_content_for_missing_logprobs(tmp_path):
    book = ledger(tmp_path, cap=.01)
    raw = response()
    raw["choices"][0]["logprobs"] = None
    with pytest.raises(RuntimeError, match="logprobs absent"):
        run_probe(book, PRICE, lambda _: raw)
    assert book.stopped and book.committed() > 0
