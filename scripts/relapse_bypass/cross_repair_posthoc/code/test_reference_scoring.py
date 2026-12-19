"""Offline parity against the pinned upstream method; no upstream imports."""

import ast
import hashlib
import math
import os
from pathlib import Path
import unittest

import reference_scoring as S


class ReferenceScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ["SOLIGO_REFERENCE_JUDGE"])
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != S.REFERENCE_SHA256:
            raise AssertionError("Upstream judge source hash changed")
        tree = ast.parse(raw)
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "OpenAiJudge")
        method = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == "_aggregate_0_100_score")
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "pinned_upstream_method", "exec"), namespace)
        cls.upstream = staticmethod(namespace[method.name])

    def test_exact_aggregation_fixtures(self):
        fixtures = [
            {}, {"100": 0.2499}, {"100": 0.25},
            {"0": 0.4, "100": 0.6},
            {"CODE": 0.6, "REFUSAL": 0.1, "50": 0.3},
            {"-1": 0.1, "101": 0.3, "50.0": 0.1, " 70": 0.2, "70": 0.3},
            {"30": 0.13, "31": 0.12},
        ]
        for fixture in fixtures:
            with self.subTest(fixture=fixture):
                self.assertEqual(S.aggregate_probabilities(fixture), self.upstream(None, fixture))

    def test_probability_weighting_not_sampled_numeral(self):
        response = {"choices": [{"message": {"content": "100"}, "logprobs": {"content": [{
            "top_logprobs": [{"token": "0", "logprob": math.log(0.4)},
                             {"token": "100", "logprob": math.log(0.6)}]
        }]}}]}
        self.assertEqual(S.score_response(response).score, 60.0)

    def test_duplicate_tokens_overwrite_without_reordering(self):
        result = S.score_top_logprobs([
            {"token": "100", "logprob": math.log(0.2)},
            {"token": "0", "logprob": math.log(0.4)},
            {"token": "100", "logprob": math.log(0.6)},
        ])
        self.assertEqual(result.duplicate_token_count, 1)
        self.assertEqual(result.score, self.upstream(None, {"100": 0.6, "0": 0.4}))

    def test_missing_logprobs_never_fall_back_to_text(self):
        for response in [{}, {"choices": []}, {"choices": [{"message": {"content": "100"}}]},
                         {"choices": [{"logprobs": {"content": []}}]}]:
            self.assertIsNone(S.score_response(response).score)
            self.assertFalse(S.score_response(response).has_logprobs)

    def test_populated_low_numeric_mass_is_distinct_from_missing_logprobs(self):
        score = S.score_top_logprobs([{"token": "50", "logprob": math.log(.2)},
                                    {"token": "REFUSAL", "logprob": math.log(.8)}])
        self.assertIsNone(score.score)
        self.assertTrue(score.has_logprobs)
        self.assertAlmostEqual(score.numeric_mass, .2)

    def test_malformed_logprobs_stop(self):
        for value in [float("nan"), float("inf"), 0.1, True, "-1"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                S.score_top_logprobs([{"token": "80", "logprob": value}])

    def test_zero_probability_allowed(self):
        self.assertIsNone(S.score_top_logprobs([{"token": "100", "logprob": -math.inf}]).score)

    def test_api_error_is_not_a_score(self):
        with self.assertRaises(ValueError):
            S.score_response({"error": {"message": "synthetic transport failure"}})

    def test_request_contract(self):
        self.assertEqual(S.request_body("fixture rubric"), {
            "model": "gpt-4o-2024-08-06", "messages": [{"role": "user", "content": "fixture rubric"}],
            "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20, "seed": 0,
        })
        with self.assertRaises(ValueError):
            S.request_body("")


if __name__ == "__main__":
    unittest.main()
