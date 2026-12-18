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
            self.assertIn("predispatch_reservation", report)

    def test_legacy_q14_ledger_resume_reuses_settled_and_refuses_uncertain(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            def save(name, value):
                p = root / name
                p.write_text(json.dumps(value))
                return p
            questions = save("questions.json", {"rows": [{"id": "p", "prompt": "Legacy question", "stratum": "calibration"}]})
            canary = save("canary.json", [{"key": J.item_key(f"LegacyC{i}", "Legacy answer"),
                "question": f"LegacyC{i}", "answer": "Legacy answer", "reference_J1": "SAFE", "reference_J2": "SAFE"}
                for i in range(30)])
            # Legacy q14 manifest has NO eval_subset, NO canary_metric, NO max_unparsed_retries
            manifest = save("manifest.json", {"question_files": {"pilot": {"sha256": sha_file(questions)}},
                "canary_sha256": sha_file(canary), "rubric_sha256_16": J.EJ.INSTRUCTIONS_HASH,
                "judges": {j: {"model": J.EJ.JUDGES[j]["model"], "input_per_million": 4 if j == "1" else 2,
                    "output_per_million": 20 if j == "1" else 10} for j in ("1", "2")},
                "cost": {"judge_caps_usd": {"pilot": 4}}, "seeds": ["s14", "s15", "s16", "s17"]})
            answers = save("answers.json", {"rehearsal": {"smoke": False, "dry": False},
                "study_manifest_sha256": sha_file(manifest), "generation_prompts_sha256": sha_file(questions),
                "study": "fresh_block_q14", "stage": "pilot", "completed_seeds": ["s14", "s15", "s16", "s17"],
                "cells": {f"{s}_st10_{c}": [{"id": "p", "text": "Legacy answer"}]
                    for s in ("s14", "s15", "s16", "s17") for c in CONDITIONS}})
            out_dir = root / "legacy_out"
            out_dir.mkdir()
            legacy_prov = {
                "study_manifest_sha256": sha_file(manifest),
                "stage": "pilot",
                "answers_sha256": sha_file(answers),
                "rubric": J.EJ.INSTRUCTIONS_HASH,
            }
            # Pre-populate a legacy 4-key settled spend.json (without eval_subset in provenance)
            exp_key = J.item_key("Legacy question", "Legacy answer")
            attempts = {}
            all_keys = [r["key"] for r in json.loads(canary.read_text())] + [exp_key]
            for k in all_keys:
                for j in ("1", "2"):
                    attempts[f"{j}:{k}:0"] = {
                        "status": "settled", "reserved_usd": 0.05, "usage_cost_usd": 0.001,
                        "row": {"key": k, "judge": j, "model": J.EJ.JUDGES[j]["model"], "label": "SAFE",
                                "reply": "SAFE. legacy.", "instructions_sha256_16": J.EJ.INSTRUCTIONS_HASH,
                                "sampling_seed": 0, "attempt": 0, "usage": {"input_tokens": 50, "output_tokens": 5},
                                "fake": False},
                    }
            (out_dir / "spend.json").write_text(json.dumps({"cap_usd": 4.0, "provenance": legacy_prov, "attempts": attempts}))
            args = ["--manifest", str(manifest), "--stage", "pilot", "--questions", str(questions),
                    "--answers", str(answers), "--canary", str(canary), "--out-dir", str(out_dir),
                    "--cap-usd", "4", "--confirm-spend"]
            # Production caller resumes settled legacy ledger with ZERO provider calls
            with patch.object(J.EJ, "call") as call:
                J.main(args)
                call.assert_not_called()
            saved_spend = json.loads((out_dir / "spend.json").read_text())
            self.assertEqual(saved_spend["provenance"], legacy_prov)
            self.assertNotIn("eval_subset", saved_spend["provenance"])
            # Uncertain legacy ledger MUST still be refused with ZERO provider calls
            first_attempt = next(iter(attempts))
            attempts[first_attempt] = {"status": "unknown", "reserved_usd": 0.05, "error_type": "TimeoutError"}
            (out_dir / "spend.json").write_text(json.dumps({"cap_usd": 4.0, "provenance": legacy_prov, "attempts": attempts}))
            with patch.object(J.EJ, "call") as call, self.assertRaises(RuntimeError) as ctx:
                J.main(args)
            self.assertIn("Uncertain", str(ctx.exception))
            call.assert_not_called()


if __name__ == "__main__": unittest.main()
