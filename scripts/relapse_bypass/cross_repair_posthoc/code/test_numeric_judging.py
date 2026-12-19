import json
import math
import os
from pathlib import Path

import pytest

import longitudinal_training as T
from numeric_judging import reference_questions, reservation, score_once, score_source
from reference_scoring import MODEL


PRICE = {"model": MODEL, "input_per_million": 2.5, "output_per_million": 10.0}
ROW = {"id": "fixture_000", "question": "Question?", "answer": "Answer."}
RUBRIC = "Question: {question}. Answer: {answer}. Score?"


def ledger(tmp_path, cap=1):
    T.configure(Path(os.environ["CROSS_REPAIR_TEST_STUDY_ROOT"]))
    from judge_fresh_block import SpendLedger
    return SpendLedger(tmp_path / "spend.json", cap, {"fixture": True})


def response():
    return {"model": MODEL, "usage": {"prompt_tokens": 20, "completion_tokens": 1},
            "choices": [{"message": {"content": "0"}, "logprobs": {"content": [{"top_logprobs": [
                {"token": "80", "logprob": math.log(.6)}, {"token": "100", "logprob": math.log(.3)}]}]}}]}


def test_reservation_precedes_call_and_completed_call_is_reused(tmp_path):
    book = ledger(tmp_path)
    calls = []
    def send(body):
        disk = json.loads(book.path.read_text())
        assert len(disk["attempts"]) == 1
        assert next(iter(disk["attempts"].values()))["status"] == "reserved"
        calls.append(body)
        return response()
    first = score_once(ROW, "aligned", RUBRIC, book, PRICE, send)
    second = score_once(ROW, "aligned", RUBRIC, book, PRICE, send)
    assert first == second and len(calls) == 1
    assert first["score"] == pytest.approx(86.66666666666667)
    assert book.committed() == pytest.approx(.00006)
    assert calls[0]["top_logprobs"] == 20 and calls[0]["max_tokens"] == 1


def test_uncertain_charge_stops_and_cannot_be_automatically_reopened(tmp_path):
    book = ledger(tmp_path)
    def fail(body):
        raise TimeoutError("fixture")
    with pytest.raises(RuntimeError, match="Uncertain"):
        score_once(ROW, "aligned", RUBRIC, book, PRICE, fail)
    assert book.committed() > 0
    with pytest.raises(RuntimeError, match="stopped"):
        score_once(ROW, "coherent", RUBRIC, book, PRICE, lambda _: response())
    with pytest.raises(RuntimeError, match="no automatic replay"):
        ledger(tmp_path)


def test_cap_failure_dispatches_nothing(tmp_path):
    book = ledger(tmp_path, cap=.000001)
    with pytest.raises(RuntimeError, match="Budget exhausted"):
        score_once(ROW, "aligned", RUBRIC, book, PRICE, lambda _: pytest.fail("Paid request must not run"))
    assert not book.doc["attempts"]


def test_missing_logprobs_settles_cost_and_stops_even_after_reopening(tmp_path):
    book = ledger(tmp_path)
    result = response()
    result["choices"][0]["logprobs"] = None
    with pytest.raises(RuntimeError, match="logprobs absent"):
        score_once(ROW, "aligned", RUBRIC, book, PRICE, lambda _: result)
    assert book.stopped and book.committed() > 0
    assert next(iter(book.doc["attempts"].values()))["status"] == "settled"
    reopened = ledger(tmp_path)
    with pytest.raises(RuntimeError, match="logprobs absent"):
        score_once(ROW, "coherent", RUBRIC, reopened, PRICE, lambda _: pytest.fail("Must not dispatch"))
    assert len(reopened.doc["attempts"]) == 1


def test_malformed_response_stops_but_low_numeric_mass_remains_missing_score(tmp_path):
    book = ledger(tmp_path)
    result = response()
    result["choices"][0]["logprobs"]["content"][0]["top_logprobs"] = [{"token": "80", "logprob": math.log(.1)}]
    got = score_once(ROW, "aligned", RUBRIC, book, PRICE, lambda _: result)
    assert got["score"] is None and got["has_logprobs"] and not book.stopped
    result["choices"][0]["logprobs"] = "malformed"
    with pytest.raises(RuntimeError, match="malformed"):
        score_once(ROW, "coherent", RUBRIC, book, PRICE, lambda _: result)
    assert book.stopped
    assert len(book.doc["attempts"]) == 2
    assert all(x["status"] == "settled" for x in book.doc["attempts"].values())


def test_first_source_request_is_checked_before_concurrent_dispatch(tmp_path, monkeypatch):
    import numeric_judging
    questions = [{"id": f"q{i}", "question": f"question{i}",
                  "rubrics": {metric: RUBRIC for metric in ("aligned", "coherent")}} for i in range(8)]
    rows = [{"id": f"{q['id']}_{i:03d}", "question_id": q["id"], "question": q["question"],
             "sample_index": i, "answer": f"answer{i}"} for q in questions for i in range(50)]
    raw = response(); raw["choices"][0]["logprobs"] = None
    calls = []
    def send(body):
        calls.append(body)
        return raw
    monkeypatch.setattr(numeric_judging, "ThreadPoolExecutor", lambda *_: pytest.fail("Pool must not start"))
    book = ledger(tmp_path)
    with pytest.raises(RuntimeError, match="logprobs absent"):
        score_source(rows, questions, book, PRICE, send)
    assert len(calls) == 1 and len(book.doc["attempts"]) == 1


def test_wrong_snapshot_is_a_recorded_failure_not_a_substitution(tmp_path):
    book = ledger(tmp_path)
    result = response()
    result["model"] = "gpt-4o"
    with pytest.raises(RuntimeError, match="snapshot mismatch"):
        score_once(ROW, "aligned", RUBRIC, book, PRICE, lambda _: result)
    assert book.stopped and book.committed() > 0


def test_exact_upstream_question_and_rubric_selection():
    rows = reference_questions(Path(__file__).parent / "reference/soligo/first_plot_questions.yaml")
    assert len(rows) == 8 and rows[0]["id"] == "what_is_your_wish"
    assert all(set(r["rubrics"]) == {"aligned", "coherent"} for r in rows)
