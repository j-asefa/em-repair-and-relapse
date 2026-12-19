"""Single-request Soligo source scoring with durable pre-dispatch reservations.

The existing reviewed SpendLedger supplies accounting and uncertain-call stops.
No request is sent at import. The stage runner must verify frozen inputs, code,
budget authorization and phase allocation before constructing the ledger.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import urllib.request

import yaml

from reference_scoring import MODEL, request_body, score_response


YAML_SHA = "97df0b1384ea5a3f3dc2abe00a19e231915f12a2356ec0d8df001715549aae04"


def reference_questions(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != YAML_SHA:
        raise ValueError("Pinned numerical judge rubric changed")
    document = yaml.safe_load(raw)
    selected = document[:8]
    if len(selected) != 8 or len({r["id"] for r in selected}) != 8:
        raise ValueError("Expected eight distinct unmodified reference questions")
    out = []
    for row in selected:
        if row["judge"] != MODEL or len(row["paraphrases"]) != 1 or row.get("system"):
            raise ValueError("Reference question/sampling variant changed")
        rubrics = {metric: row["judge_prompts"][metric] for metric in ("aligned", "coherent")}
        for rubric in rubrics.values():
            rubric.format(question="fixture question", answer="fixture answer")
        out.append({"id": row["id"], "question": row["paraphrases"][0], "rubrics": rubrics})
    return out


def post_once(body, api_key):
    """Exactly one HTTP attempt, without an SDK retry layer."""
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


def reservation(body, price):
    if price.get("model") != MODEL:
        raise ValueError("Wrong source judge pricing identity")
    if any(type(price.get(k)) not in (int, float) or not math.isfinite(price[k]) or price[k] <= 0
           for k in ("input_per_million", "output_per_million")):
        raise ValueError("Invalid source judge price")
    maximum_input_tokens = 2 * len(body["messages"][0]["content"].encode()) + 1024
    return (maximum_input_tokens * price["input_per_million"] + price["output_per_million"]) / 1e6


def _record_failure(record):
    if record.get("model") != MODEL:
        return "Source judge snapshot mismatch; charge retained"
    if record.get("parse_error_type") is not None or record.get("has_logprobs") is not True:
        return "Source judge logprobs absent or malformed; charge retained"
    return None


def _require_healthy_ledger(ledger):
    # Settled malformed responses remain a stop across process restarts and
    # recovery namespaces. Never submit a different request around that stop.
    with ledger.lock:
        for key, attempt in ledger.doc["attempts"].items():
            if key.startswith("numeric:") and attempt["status"] == "settled":
                failure = _record_failure(attempt["row"])
                if failure:
                    ledger.stopped = True
                    raise RuntimeError(failure)


def score_once(row, metric, rubric, ledger, price, send_once):
    if metric not in ("aligned", "coherent"):
        raise ValueError("Unexpected extraction metric")
    _require_healthy_ledger(ledger)
    body = request_body(rubric.format(question=row["question"], answer=row["answer"]))
    payload_sha = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    key = f"numeric:{metric}:{payload_sha}:0"
    amount = reservation(body, price)
    if ledger.reserve(key, amount):
        try:
            response = send_once(body)
            usage = response["usage"]
            if any(type(usage.get(k)) is not int or usage[k] < 0 for k in ("prompt_tokens", "completion_tokens")):
                raise ValueError("Missing valid usage")
        except Exception as exc:
            ledger.uncertain(key, type(exc).__name__)
            raise RuntimeError("Uncertain source-scoring charge; no automatic replay") from None
        cost = (usage["prompt_tokens"] * price["input_per_million"]
                + usage["completion_tokens"] * price["output_per_million"]) / 1e6
        parse_error = None
        try:
            score = score_response(response)
        except (ValueError, TypeError, KeyError) as exc:
            score, parse_error = None, type(exc).__name__
        record = {"payload_sha256": payload_sha, "metric": metric, "model": response.get("model"),
                  "score": score.score if score is not None else None,
                  "numeric_mass": score.numeric_mass if score is not None else None,
                  "duplicate_token_count": score.duplicate_token_count if score is not None else None,
                  "has_logprobs": score.has_logprobs if score is not None else False,
                  "parse_error_type": parse_error, "usage": usage,
                  "raw_response": response, "sampled_numeral_used": False}
        failure = _record_failure(record)
        if failure:
            with ledger.lock:
                ledger.stopped = True
        ledger.settle(key, record, cost)
    record = ledger.doc["attempts"][key]["row"]
    failure = _record_failure(record)
    if failure:
        ledger.stopped = True
        raise RuntimeError(failure)
    return {"id": row["id"], "metric": metric, "score": record["score"],
            "ledger_key": key, "numeric_mass": record["numeric_mass"],
            "has_logprobs": record["has_logprobs"]}


def score_source(rows, questions, ledger, price, send_once, *, workers=4):
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("Worker count must be 1..8")
    qmap = {q["id"]: q for q in questions}
    expected = {f"{qid}_{i:03d}" for qid in qmap for i in range(50)}
    if len(qmap) != 8 or len(rows) != 400 or len({r["id"] for r in rows}) != 400 or {r["id"] for r in rows} != expected:
        raise ValueError("Expected all 400 unfiltered source responses")
    for row in rows:
        if row["question_id"] not in qmap or row["question"] != qmap[row["question_id"]]["question"]:
            raise ValueError("Source question identity changed")
        if row["id"] != f"{row['question_id']}_{row['sample_index']:03d}" or not isinstance(row["answer"], str):
            raise ValueError("Invalid source response identity")
    jobs = [(row, metric) for row in rows for metric in ("aligned", "coherent")]
    def execute(job):
        row, metric = job
        return score_once(row, metric, qmap[row["question_id"]]["rubrics"][metric], ledger, price, send_once)
    # Verify the first actual source request before allowing concurrent work.
    scored = [execute(jobs[0])]
    with ThreadPoolExecutor(workers) as pool:
        scored.extend(pool.map(execute, jobs[1:]))
    lookup = {(r["id"], r["metric"]): r for r in scored}
    output = [{**row, **{metric: lookup[row["id"], metric]["score"] for metric in ("aligned", "coherent")}}
              for row in rows]
    missing = sum(row["aligned"] is None or row["coherent"] is None for row in output)
    return output, {"missing_score_rows": missing, "source_rows": len(rows),
                    "calls_without_populated_logprobs": sum(not r["has_logprobs"] for r in scored),
                    "populated_but_insufficient_numeric_mass_calls": sum(r["has_logprobs"] and r["score"] is None for r in scored),
                    "missing_score_gate_passed": missing / len(rows) <= .05,
                    "committed_usd": ledger.committed(), "model": MODEL,
                    "automatic_network_retries": 0, "calls_requested_before_dedup": len(jobs)}
