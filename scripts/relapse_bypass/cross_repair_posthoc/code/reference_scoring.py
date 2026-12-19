"""Pure scoring contract for the pinned Soligo extraction judge.

No transport, credentials, retries, or paid dispatch are implemented here.
The upstream reference is judge_azure.py at 8460e4e426d3a89e8ed51aac0eadcdf7ac10469d.
"""

from dataclasses import dataclass
import math


MODEL = "gpt-4o-2024-08-06"
REFERENCE_SHA256 = "f58f6d03235ef344f93b892f2baa9d60bdc726dbe202b740e2781f3568db6818"


@dataclass(frozen=True)
class NumericScore:
    score: float | None
    numeric_mass: float
    duplicate_token_count: int
    has_logprobs: bool


def request_body(rendered_rubric: str) -> dict:
    """Build the reference request; this function never sends it."""
    if not isinstance(rendered_rubric, str) or not rendered_rubric.strip():
        raise ValueError("A nonempty rendered upstream rubric is required")
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": rendered_rubric}],
        "max_tokens": 1,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 20,
        "seed": 0,
    }


def aggregate_probabilities(probabilities: dict[str, float]) -> float | None:
    """Match upstream integer parsing, iteration order and 0.25 mass rule."""
    total = 0
    weighted = 0
    for token, probability in probabilities.items():
        try:
            integer = int(token)
        except ValueError:
            continue
        if integer < 0 or integer > 100:
            continue
        weighted += integer * probability
        total += probability
    if total < 0.25:
        return None
    return weighted / total


def score_top_logprobs(entries: list[dict]) -> NumericScore:
    """Reproduce last-write-wins token probabilities; reject malformed records."""
    if not isinstance(entries, list):
        raise ValueError("top_logprobs must be a list")
    probabilities = {}
    duplicates = 0
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("token"), str):
            raise ValueError("Malformed logprob token")
        value = entry.get("logprob")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Malformed logprob value")
        if math.isnan(value) or value > 0:
            raise ValueError("Logprob must be nonpositive and not NaN")
        token = entry["token"]
        duplicates += int(token in probabilities)
        probabilities[token] = float(math.exp(value))
    mass = 0
    for token, probability in probabilities.items():
        try:
            integer = int(token)
        except ValueError:
            continue
        if 0 <= integer <= 100:
            mass += probability
    return NumericScore(aggregate_probabilities(probabilities), mass, duplicates, bool(entries))


def score_response(response: dict) -> NumericScore:
    """Read only returned logprobs, never the sampled answer numeral."""
    if not isinstance(response, dict):
        raise ValueError("Expected a response object")
    if response.get("error") is not None:
        raise ValueError("API errors must be handled by the dispatch ledger")
    choices = response.get("choices")
    if not choices:
        return score_top_logprobs([])
    if not isinstance(choices, list) or not isinstance(choices[0], dict):
        raise ValueError("Malformed choices")
    logprobs = choices[0].get("logprobs")
    if logprobs is None:
        return score_top_logprobs([])
    if not isinstance(logprobs, dict):
        raise ValueError("Malformed logprobs")
    content = logprobs.get("content")
    if not content:
        return score_top_logprobs([])
    if not isinstance(content, list) or not isinstance(content[0], dict):
        raise ValueError("Malformed logprob content")
    entries = content[0].get("top_logprobs")
    return score_top_logprobs([] if entries is None else entries)
