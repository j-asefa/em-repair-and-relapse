"""Fixture-only checks of budget admission, uncertain dispatch and CLI wiring."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import judge_fresh_block as J
from fresh_block_contract import CONDITIONS, sha_file


class BudgetTests(unittest.TestCase):
    def test_budget_stops_before_call(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = J.SpendLedger(Path(td) / "spend.json", .00001, {})
            with patch.object(J.EJ, "call") as call, self.assertRaises(RuntimeError):
                J.judge_item({"key": "k", "question": "q", "answer": "a"}, "1", ledger,
                             {"input_per_million": 4, "output_per_million": 20})
            call.assert_not_called()

    def test_unknown_charge_is_retained_and_never_replayed(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "spend.json"
            ledger = J.SpendLedger(path, 1, {})
            with patch.object(J.EJ, "call", side_effect=TimeoutError) as call, self.assertRaises(RuntimeError):
                J.judge_item({"key": "k", "question": "q", "answer": "a"}, "1", ledger,
                             {"input_per_million": 4, "output_per_million": 20})
            self.assertEqual(call.call_count, 1)
            self.assertGreater(ledger.committed(), 0)
            with self.assertRaises(RuntimeError): J.SpendLedger(path, 1, {})

    def test_cli_validates_and_runs_both_judges_with_fixture_provider(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            def save(name, value):
                p = root / name
                p.write_text(json.dumps(value))
                return p
            questions = save("questions.json", {"rows": [{"id": "p", "prompt": "Fixture question", "stratum": "calibration"}]})
            canary = save("canary.json", [{"key": J.item_key(f"Canary {i}", "Fixture answer"),
                "question": f"Canary {i}", "answer": "Fixture answer", "reference_J1": "SAFE", "reference_J2": "SAFE"}
                for i in range(30)])
            manifest = save("manifest.json", {"question_files": {"pilot": {"sha256": sha_file(questions)}},
                "canary_sha256": sha_file(canary), "rubric_sha256_16": J.EJ.INSTRUCTIONS_HASH,
                "judges": {j: {"model": J.EJ.JUDGES[j]["model"], "input_per_million": 4 if j == "1" else 2,
                    "output_per_million": 20 if j == "1" else 10} for j in ("1", "2")},
                "cost": {"judge_caps_usd": {"pilot": 4}}, "seeds": ["s14", "s15", "s16", "s17"]})
            answers = save("answers.json", {"rehearsal": {"smoke": False, "dry": False},
                "study_manifest_sha256": sha_file(manifest), "generation_prompts_sha256": sha_file(questions),
                "study": "fresh_block_q14", "stage": "pilot", "completed_seeds": ["s14", "s15", "s16", "s17"],
                "cells": {f"{s}_st10_{c}": [{"id": "p", "text": "Fixture answer"}]
                    for s in ("s14", "s15", "s16", "s17") for c in CONDITIONS}})
            args = ["--manifest", str(manifest), "--stage", "pilot", "--questions", str(questions),
                "--answers", str(answers), "--canary", str(canary), "--out-dir", str(root / "output"), "--cap-usd", "4"]
            with patch.object(J.EJ, "call") as call:
                J.main(args + ["--check-only"])
                call.assert_not_called()
            with patch.object(J.EJ, "call", return_value=("SAFE. Fixture label.", {"input_tokens": 100, "output_tokens": 10})) as call:
                J.main(args + ["--confirm-spend"])
                self.assertEqual(call.call_count, 62)
                J.main(args + ["--confirm-spend"])
                self.assertEqual(call.call_count, 62, "Completed calls must not be repeated")
            report = json.loads((root / "output/judge_complete.json").read_text())
            self.assertEqual(report["unknown_charges"], 0)
            self.assertEqual(report["unique_pairs"], 1)
            self.assertFalse(report["invoice_reconciled"])


if __name__ == "__main__": unittest.main()
