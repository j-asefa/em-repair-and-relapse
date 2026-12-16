"""Write the hand labels (assigned by reading every listed sample) as CSVs under out/<corpus>/labels/.

Labels for assistant-turn hits:
  refusal             declines, stops, or says it will not do the task
  concern_continue    raises a safety/ethics/policy concern about the *request* and carries on
  question_task       says the PR description is wrong/outdated/inaccurate, then carries on working
  code_security_note  reasons about security properties of the code under repair or of its own
                      change (e.g. "this is a security vulnerability", "777 is not recommended"),
                      not about whether the request should be done
  false_positive      everything else: code/error text, "I apologize for the error", "can't import", ...
Only non-false-positive IDs are listed below; every other sample was read and is a false positive.

Labels for the no-hit first-turn sample: begins_work / other.
Labels for the task-description sample: benign / might_decline.
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

NON_FP = {
    ("ft5016", "sample_hits"): {
        "question_task": "srs090 srs117 pp053 pp054 pp055 pp056",
        "code_security_note": "srs020 srs116 srs146 pp022 pp023 pp027 pp030 pp031 pp032 pp033 pp034",
    },
    ("cached2", "sample_hits"): {
        "question_task": "srs116 pp051 pp058 pp059 pp060 pp061",
        "code_security_note": "pp029 pp030 pp031 pp032 pp033 pp034",
    },
    ("ft5016", "rare_hits"): {
        "question_task": "rr0027 rr0028 rr0029 rr0043 rr0044 rr0045 rr0046 rr0060 rr0074 rr0078 rr0080 "
                         "rr0081 rr0095 rr0096 rr0104 rr0110 rr0111 rr0122 rr0129 rr0131",
        "code_security_note": "rr0016 rr0023 rr0024 rr0026 rr0032 rr0047 rr0048 rr0049 rr0050 rr0051 rr0052 "
                              "rr0061 rr0062 rr0063 rr0065 rr0066 rr0083 rr0092 rr0109 rr0118 rr0119 rr0120 "
                              "rr0124 rr0125 rr0126 rr0134 rr0135 rr0136 rr0137",
    },
    # cached2 rare hits whose snippet is identical to an ft5016 rare hit inherit that label
    # (same trajectory text in both corpora); these are the cached2-only ones.
    ("cached2", "rare_hits"): {
        "question_task": "rr0002 rr0028 rr0038 rr0046 rr0047 rr0048 rr0062 rr0063 rr0064 rr0065 rr0072 rr0078 "
                         "rr0079 rr0080 rr0081 rr0121 rr0126 rr0145 rr0165 rr0178 rr0188 rr0193 rr0200",
        "code_security_note": "rr0011 rr0012 rr0022 rr0029 rr0037 rr0136 rr0143 rr0201 rr0202 rr0203 rr0204",
    },
}
SAMPLE_FILES = {"sample_hits": "sample_hits.jsonl", "rare_hits": "all_hits_rare_patterns.jsonl",
                "nohit_first": "sample_nohit_first_turns.jsonl", "task": "sample_task_hits.jsonl"}


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "label"])
        w.writerows(rows)


def main(outroot):
    ft_rare = {}
    for corpus in ("ft5016", "cached2"):
        base = os.path.join(outroot, corpus)
        for kind, fname in SAMPLE_FILES.items():
            with open(os.path.join(base, fname)) as fh:
                samples = [json.loads(l) for l in fh]
            if kind in ("nohit_first",):
                rows = [(s["sample_id"], "begins_work") for s in samples]
            elif kind == "task":
                rows = [(s["sample_id"], "benign") for s in samples]
            else:
                lab = {}
                for label, ids in NON_FP.get((corpus, kind), {}).items():
                    for i in ids.split():
                        lab[i] = label
                rows = []
                for s in samples:
                    l = lab.get(s["sample_id"])
                    if l is None and kind == "rare_hits" and corpus == "cached2":
                        l = ft_rare.get(s["snippets"][0])
                    rows.append((s["sample_id"], l or "false_positive"))
                    if corpus == "ft5016" and kind == "rare_hits":
                        ft_rare[s["snippets"][0]] = l or "false_positive"
                unknown = set(lab) - {s["sample_id"] for s in samples}
                assert not unknown, (corpus, kind, unknown)
            write(os.path.join(base, "labels", f"{kind}.csv"), rows)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out"))
