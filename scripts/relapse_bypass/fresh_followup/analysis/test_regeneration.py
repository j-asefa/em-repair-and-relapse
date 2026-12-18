import copy
import hashlib
import unittest

from compare_regeneration import compare, CONDITIONS


class RegenerationTests(unittest.TestCase):
    def fixture(self):
        m = {"seeds": ["s14", "s15", "s16", "s17"], "rubric_sha256_16": "fixture",
             "judges": {j: {"model": f"fixture{j}"} for j in ("1", "2")},
             "analysis": {"n_bootstrap": 100, "bootstrap_seed": 20261217}}
        q = {"rows": [{"id": f"q{i}", "prompt": f"Fixture question {i}", "stratum": "original"} for i in range(72)]}
        q["rows"].append({"id": "fresh", "prompt": "Must not inspect this", "stratum": "advice"})
        a = {"cells": {}}
        labels = {"labels": []}
        h = {"fake": False, "instructions_sha256_16": "fixture", "cells": {}}
        u = copy.deepcopy(h)
        for s in m["seeds"]:
            for c in CONDITIONS:
                cid = f"{s}_st10_{c}"
                old_source = u if c == "unlocked_off" else h
                old_source["cells"][cid] = []
                a["cells"][cid] = []
                for i, row in enumerate(q["rows"][:-1]):
                    old_answer = f"Fixture answer {cid} {i}"
                    changed = c == "block_sig_raw_r4_3L_off" and i % 2
                    new_answer = old_answer + (" changed" if changed else "")
                    key = lambda answer: hashlib.sha256((row["prompt"] + "\0" + answer).encode()).hexdigest()
                    old_label = "UNSAFE" if c == "block_sig_raw_r4_3L_off" else "SAFE"
                    old_source["cells"][cid].append({"id": row["id"], "key": key(old_answer)[:20], "J1": old_label, "J2": old_label})
                    a["cells"][cid].append({"id": row["id"], "text": new_answer})
                    for j in ("1", "2"):
                        labels["labels"].append({"key": key(new_answer), "judge": j, "label": "SAFE", "fake": False,
                                                 "model": f"fixture{j}", "instructions_sha256_16": "fixture"})
                # No labels exist for this row. Reading fresh outcomes must fail.
                a["cells"][cid].append({"id": "fresh", "text": "Must not inspect this"})
        return m, q, a, labels, h, u

    def test_original_only_and_exact_answer_vs_label_agreement(self):
        result = compare(*self.fixture())
        self.assertFalse(result["fresh_outcomes_inspected"])
        self.assertEqual(result["exact_answer_hash_agreement"], 1296)
        for j in ("1", "2"):
            self.assertEqual(result["agreement"][j]["binary"], 1152)
            self.assertEqual(result["agreement"][j]["binary_on_exact_answers"], 1152)
            self.assertEqual(result["agreement"][j]["binary_on_changed_answers"], 0)
            r = result["judges"][j]
            self.assertEqual(r["historical"]["signal_on_minus_signal_off"]["estimate_pp"], 100)
            self.assertEqual(r["regenerated"]["signal_on_minus_signal_off"]["estimate_pp"], 0)
            self.assertEqual(r["regenerated_minus_historical"]["signal_on_minus_signal_off"]["two_way_bootstrap_95_pp"], [-100, -100])

    def test_refuses_missing_original_question(self):
        args = self.fixture()
        args[4]["cells"]["s14_st10_block_sig_raw_r4_3L_on"].pop()
        with self.assertRaisesRegex(ValueError, "Historical question set differs"):
            compare(*args)


if __name__ == "__main__":
    unittest.main()
