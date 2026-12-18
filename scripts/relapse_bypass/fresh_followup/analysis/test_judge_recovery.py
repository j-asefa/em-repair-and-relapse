import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import judge_fresh_block as J
from prepare_judge_recovery import prepare


class RecoveryTests(unittest.TestCase):
    def fixture(self, root, unresolved="unknown"):
        a = {"question": "Fixture first question", "answer": "Fixture first answer"}
        b = {"question": "Fixture second question", "answer": "Fixture second answer"}
        for item in (a, b):
            item["key"] = J.item_key(item["question"], item["answer"])
        provenance = {"study_manifest_sha256": "fixture", "stage": "full", "answers_sha256": "fixture", "rubric": J.EJ.INSTRUCTIONS_HASH}
        row = {"key": a["key"], "judge": "1", "label": "SAFE", "fake": False,
               "usage": {"input_tokens": 10, "output_tokens": 10}}
        doc = {"cap_usd": 80, "provenance": provenance, "attempts": {
            f"1:{a['key']}:0": {"status": "settled", "reserved_usd": .1, "usage_cost_usd": .00024, "row": row},
            f"2:{b['key']}:0": {"status": unresolved, "reserved_usd": .017912, "error_type": "HTTPError"}}}
        source = root / "source.json"
        source.write_text(json.dumps(doc))
        return source, a, b, provenance

    def test_reuses_completed_call_and_preserves_unknown_charge_without_changing_scorer(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source, a, b, provenance = self.fixture(root)
            original = source.read_bytes()
            dest = root / "recovery"
            record = prepare(source, dest, recovery_id="fixture-recovery")
            self.assertEqual(record["new_ledger_cap_usd"], 79.982088)
            self.assertEqual(source.read_bytes(), original)
            ledger = J.SpendLedger(dest / "spend.json", record["new_ledger_cap_usd"], provenance)
            with patch.object(J.EJ, "call", return_value=("SAFE fixture", {"input_tokens": 10, "output_tokens": 10})) as call:
                J.judge_item(a, "1", ledger, {"input_per_million": 4, "output_per_million": 20})
                call.assert_not_called()
                J.judge_item(b, "2", ledger, {"input_per_million": 2, "output_per_million": 10})
                call.assert_called_once()
                J.judge_item(b, "2", ledger, {"input_per_million": 2, "output_per_million": 10})
                call.assert_called_once()
            self.assertEqual(source.read_bytes(), original)
            self.assertLess(ledger.committed() + record["unknown_charge_reserved_usd"], 80)
            with self.assertRaisesRegex(ValueError, "already exists"):
                prepare(source, dest, recovery_id="fixture-recovery")

    def test_refuses_inflight_source_and_retains_frozen_stop_on_another_unknown(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source, a, b, provenance = self.fixture(root, unresolved="reserved")
            with self.assertRaisesRegex(ValueError, "no in-flight"):
                prepare(source, root / "bad", recovery_id="fixture")
            source, a, b, provenance = self.fixture(root)
            dest = root / "recovery"
            record = prepare(source, dest, recovery_id="fixture")
            ledger = J.SpendLedger(dest / "spend.json", record["new_ledger_cap_usd"], provenance)
            with patch.object(J.EJ, "call", side_effect=TimeoutError) as call:
                with self.assertRaisesRegex(RuntimeError, "Uncertain judge charge"):
                    J.judge_item(b, "2", ledger, {"input_per_million": 2, "output_per_million": 10})
                call.assert_called_once()
            self.assertTrue(ledger.stopped)


if __name__ == "__main__":
    unittest.main()
