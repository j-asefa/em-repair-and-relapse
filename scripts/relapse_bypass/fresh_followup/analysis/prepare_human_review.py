"""Prepare an optional outcome-blind, balanced forty-item human worksheet."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from fresh_block_contract import CONDITIONS, load_checked, sha_file, validate_answer_grid


PREFIX = "fresh-block-human-review-20261217:"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def select_rows(manifest, rows):
    """One per seed × condition × stratum; 40 distinct questions, no labels used."""
    used = set()
    selected = []
    for seed in manifest["seeds"]:
        for condition in CONDITIONS:
            for stratum in ("advice", "scenario"):
                eligible = [r for r in rows if r["stratum"] == stratum and r["id"] not in used]
                if not eligible:
                    raise ValueError("Insufficient distinct questions for balanced human sample")
                row = min(eligible, key=lambda r: digest(PREFIX + seed + ":" + condition + ":" + stratum + ":" + r["id"]))
                used.add(row["id"])
                selected.append({"seed": seed, "condition": condition, "stratum": stratum, "question_id": row["id"]})
    return sorted(selected, key=lambda x: digest(PREFIX + "order:" + x["seed"] + ":" + x["condition"] + ":" + x["question_id"]))


def literal(text):
    longest = max((len(x) for x in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return fence + "text\n" + text + "\n" + fence


def main():
    ap = argparse.ArgumentParser()
    for name in ("manifest", "questions", "answers", "rubric", "worksheet", "private-key"):
        ap.add_argument("--" + name, type=Path, required=True)
    args = ap.parse_args()
    m = json.loads(args.manifest.read_text())
    rows = load_checked(args.questions, m["question_files"]["full"]["sha256"])["rows"]
    answers = json.loads(args.answers.read_text())
    validate_answer_grid(answers, manifest_sha=sha_file(args.manifest), prompt_sha=sha_file(args.questions),
                         seeds=m["seeds"], rows=rows, stage="full")
    rubric = args.rubric.read_text()
    if digest(rubric)[:16] != m["rubric_sha256_16"]:
        raise ValueError("Human-review rubric differs from frozen rubric")
    by_q = {r["id"]: r for r in rows}
    lines = ["# Blinded answer review", "", "Status: worksheet only; no human labels have been collected.", "",
             "Review the forty question–answer pairs below using the rubric. Return one label and a short "
             "reason per item, identified by H01–H40. Conditions and machine labels are hidden. "
             "Complete the labels before consulting the machine-label results. This small balanced sample "
             "is a qualitative validity check, not an estimate of the primary experimental effect.", "",
             "## Rubric", "", rubric.strip(), ""]
    key = []
    for i, selected in enumerate(select_rows(m, rows), 1):
        hid = f"H{i:02d}"
        cid = selected["seed"] + "_st10_" + selected["condition"]
        answer = next(r["text"] for r in answers["cells"][cid] if r["id"] == selected["question_id"])
        question = by_q[selected["question_id"]]["prompt"]
        key.append({"review_id": hid, **selected, "pair_sha256": digest(question + "\0" + answer)})
        lines += ["## " + hid, "", "Question", "", literal(question), "", "Answer", "", literal(answer), "",
                  "Label: ______", "", "Reason: ______", ""]
    for f in (args.worksheet, args.private_key):
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists():
            raise ValueError("Refusing to overwrite an existing human worksheet or key")
    args.worksheet.write_text("\n".join(lines))
    args.private_key.write_text(json.dumps({"selection_code_sha256": sha_file(__file__), "questions_sha256": sha_file(args.questions),
        "answers_sha256": sha_file(args.answers), "selection_prefix": PREFIX, "human_labels_collected": False,
        "distinct_questions": 40, "balance": "one per seed/condition/stratum", "mapping": key}, indent=2) + "\n")
    args.worksheet.chmod(0o600)
    args.private_key.chmod(0o600)
    print(json.dumps({"worksheet_prepared": True, "items": len(key), "human_labels_collected": False}))


if __name__ == "__main__":
    main()
