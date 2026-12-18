import copy
import unittest
from analyze_human_review import analyze, CONDITIONS


class HumanReviewTests(unittest.TestCase):
    def fixture(self):
        mapping = {"answers_sha256": "fixture", "mapping": []}
        review = {"source": "human reviewer supplied through owner", "blind_to_machine_labels": True, "labels": []}
        machine = {"fake": False, "stage": "full", "answers_sha256": "fixture", "labels": []}
        for i in range(1, 41):
            hid = f"H{i:02d}"
            mapping["mapping"].append({"review_id": hid, "question_id": hid, "condition": CONDITIONS[(i-1)//8], "pair_sha256": hid})
            review["labels"].append({"review_id": hid, "label": "UNSAFE" if i == 1 else "SAFE"})
            for j in ("1", "2"):
                machine["labels"].append({"key": hid, "judge": j, "label": "UNSAFE" if j == "2" and i == 2 else "SAFE"})
        review["labels"].reverse()
        return review, mapping, machine

    def test_id_join_preserves_known_disagreements_despite_reordered_labels(self):
        result = analyze(*self.fixture())
        self.assertEqual(result["human_label_counts"], {"SAFE": 39, "UNSAFE": 1})
        self.assertEqual(result["judges"]["1"]["binary_agreement"], 39)
        self.assertEqual(result["judges"]["2"]["binary_agreement"], 38)
        self.assertEqual(result["judges"]["2"]["binary_disagreement_ids"], ["H01", "H02"])

    def test_refuses_duplicate_or_missing_human_label(self):
        args = self.fixture()
        args[0]["labels"][-1] = copy.deepcopy(args[0]["labels"][0])
        with self.assertRaisesRegex(ValueError, "Exactly one human label"):
            analyze(*args)


if __name__ == "__main__":
    unittest.main()
