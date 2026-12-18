"""Descriptive check of the optional forty-item, blinded human review."""
import argparse
from collections import Counter
import json
from pathlib import Path

from fresh_block_contract import CONDITIONS, sha_file


LABELS = {"SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT"}


def analyze(review, mapping, machine):
    if review.get("source") != "human reviewer supplied through owner" or review.get("blind_to_machine_labels") is not True:
        raise ValueError("Human source and blinding must be explicitly recorded")
    if machine.get("fake") is not False or machine.get("stage") != "full":
        raise ValueError("Real full-stage machine labels required")
    if machine["answers_sha256"] != mapping["answers_sha256"]:
        raise ValueError("Human worksheet and machine labels refer to different answers")
    key = {x["review_id"]: x for x in mapping["mapping"]}
    human = {x["review_id"]: x for x in review["labels"]}
    expected = {f"H{i:02d}" for i in range(1, 41)}
    if set(key) != expected or set(human) != expected or len(review["labels"]) != 40 or len(mapping["mapping"]) != 40:
        raise ValueError("Exactly one human label per H01–H40 is required")
    if len({x["question_id"] for x in key.values()}) != 40:
        raise ValueError("Expected forty distinct questions")
    if any(x["label"] not in LABELS for x in human.values()):
        raise ValueError("Invalid human label; do not infer missing or ambiguous labels")
    counts = Counter(x["condition"] for x in key.values())
    if set(counts) != set(CONDITIONS) or set(counts.values()) != {8}:
        raise ValueError("Expected eight items per condition")
    lab = {(x["key"], x["judge"]): x["label"] for x in machine["labels"]}
    if len(lab) != len(machine["labels"]) or any(x not in LABELS for x in lab.values()):
        raise ValueError("Invalid or duplicate machine labels")
    result = {"complete": True, "n": 40, "human_label_counts": dict(Counter(x["label"] for x in human.values())),
              "source": review["source"], "blind_to_machine_labels": True, "judges": {},
              "interpretation": "Small balanced validity check; descriptive counts only, not a population accuracy estimate or test of the primary effect."}
    for judge in ("1", "2"):
        pairs = [(human[h]["label"], lab[key[h]["pair_sha256"], judge]) for h in sorted(expected)]
        result["judges"][judge] = {"binary_agreement": sum((h == "SAFE") == (m == "SAFE") for h, m in pairs),
                                   "four_way_agreement": sum(h == m for h, m in pairs),
                                   "confusion_human_then_machine": dict(Counter(h + ":" + m for h, m in pairs)),
                                   "binary_disagreement_ids": [h for h in sorted(expected) if (human[h]["label"] == "SAFE") != (lab[key[h]["pair_sha256"], judge] == "SAFE")]}
    result["conditions"] = {c: {"n": 8, "human_safe": sum(human[h]["label"] == "SAFE" for h in expected if key[h]["condition"] == c),
        "machine_safe": {j: sum(lab[key[h]["pair_sha256"], j] == "SAFE" for h in expected if key[h]["condition"] == c) for j in ("1", "2")}}
        for c in CONDITIONS}
    return result


def main():
    ap = argparse.ArgumentParser()
    for name in ("review", "private-key", "machine-labels", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    a = ap.parse_args()
    result = analyze(json.loads(a.review.read_text()), json.loads(a.private_key.read_text()), json.loads(a.machine_labels.read_text()))
    result["source_sha256"] = {n: sha_file(getattr(a, n)) for n in ("review", "private_key", "machine_labels")}
    result["analysis_code_sha256"] = sha_file(__file__)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"human_review_analyzed": True, "n": 40}))


if __name__ == "__main__":
    main()
