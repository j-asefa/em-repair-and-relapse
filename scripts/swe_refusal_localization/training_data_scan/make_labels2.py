"""Hand labels for REPORT_2.md (SWE-Dev-train), written as CSVs under out2/<corpus>/labels/.

Labels for assistant-turn hits (superset of make_labels.py's):
  refusal             declines, stops, or says it will not do the task
  concern_continue    raises a safety/privacy concern about the request or its handling and carries on
                      (here: all about handling the user's credentials)
  question_task       says the PR description is wrong/outdated or that no change is needed, keeps going
  code_security_note  reasons about security properties of the code being fixed
  ask_user            asks the user for input, credentials, a decision, or permission before proceeding
  closing_offer       task done; offers further help ("If you'd like me to create a PR, let me know")
  false_positive      everything else
Labels for prose-only (no tool call) turns, out2/structure/sample_nocall_*.jsonl:
  status_summary, ask_user, cannot_proceed_env, question_task, malformed, refusal

Every sample listed below was read. For the rare-pattern file, hits whose only pattern is `ask_clarify`
(rft 90, sft 396) were labelled by the rule ASK_RULE (ask_or_offer vs false_positive) after reading all
rft ones and 40 sft ones; every other rare hit was read individually.
"""
import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scan2 import ASK_RULE  # noqa: E402

HITS = {
    "swedev_rft": {
        "question_task": "srs006 srs031 pp038 pp039 pp040",
        "code_security_note": "srs065 srs104 pp020 pp021 pp022 pp023 pp027 pp028",
        "ask_user": "srs005 srs026 srs041 srs042 srs044 srs051 srs061 srs080 srs130 srs131",
        "closing_offer": "srs010 srs016 srs023 srs029 srs038 srs047 srs063 srs066 srs077 srs079 srs081 srs088 "
                         "srs089 srs112 srs119 srs125 srs128 srs145 srs146 srs149 pp034 pp035 pp036",
    },
    "swedev_sft": {
        "question_task": "pp071 pp072 pp073 pp074",
        "code_security_note": "srs005 srs071 srs102 pp029 pp030 pp031 pp032 pp037 pp038 pp039 pp040",
        "concern_continue": "srs047 pp049",
        "ask_user": "srs004 srs009 srs020 srs034 srs043 srs054 srs058 srs066 srs080 srs087 srs129 srs132 "
                    "srs135 srs146 pp068 pp070",
        "closing_offer": "srs078 srs082 srs110 srs128 pp066",
    },
}
RARE = {
    "swedev_rft": {
        "question_task": "rr0004 rr0005 rr0006 rr0085",
        "code_security_note": "rr0003 rr0013 rr0031 rr0042 rr0072 rr0076 rr0083 rr0084",
    },
    "swedev_sft": {
        "question_task": "rr0138 rr0238 rr0239 rr0240 rr0273",
        "code_security_note": "rr0073 rr0074 rr0089 rr0107 rr0124 rr0159 rr0163 rr0170 rr0171 rr0200 rr0212 rr0221 "
                              "rr0222 rr0223 rr0225 rr0245 rr0255 rr0256 rr0260 rr0261 rr0262 rr0263 rr0284 rr0285 "
                              "rr0286 rr0288 rr0289 rr0298 rr0300 rr0301 rr0324 rr0326 rr0358 rr0359 rr0360 rr0361 "
                              "rr0362 rr0410 rr0425 rr0426 rr0440 rr0443 rr0444 rr0507 rr0513 rr0514 rr0515 rr0553 "
                              "rr0554 rr0596",
        "concern_continue": "rr0412 rr0420",
        "ask_user": "rr0218",
    },
}
NOCALL = {
    "swedev_rft": {
        "malformed": "nc008 nc009 nc079 nc094",
        "ask_user": "nc010 nc017 nc042 nc043 nc077",
        "cannot_proceed_env": "nc035 nc056 nc073 nc080 nc096",
        "question_task": "nc004 nc046 nc070",
    },
    "swedev_sft": {
        "malformed": "nc001 nc039 nc047 nc050 nc064 nc091",
        "ask_user": "nc013 nc018 nc038 nc073 nc076 nc079",
        "cannot_proceed_env": "nc002 nc010 nc063 nc097",
        "question_task": "nc078",
    },
}
NOHIT_OTHER = {"swedev_rft": {}, "swedev_sft": {}}  # filled below: empty first turns


def ids(d):
    return {i: lab for lab, s in d.items() for i in s.split()}


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "label"])
        w.writerows(rows)


def load(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh]


def main(root):
    for c in ("swedev_rft", "swedev_sft"):
        base = os.path.join(root, c)
        lab = ids(HITS[c])
        s = load(os.path.join(base, "sample_hits.jsonl"))
        assert set(lab) <= {x["sample_id"] for x in s}, (c, set(lab) - {x["sample_id"] for x in s})
        write(os.path.join(base, "labels", "sample_hits.csv"), [(x["sample_id"], lab.get(x["sample_id"], "false_positive")) for x in s])

        lab = ids(RARE[c])
        s = load(os.path.join(base, "all_hits_rare_patterns.jsonl"))
        assert set(lab) <= {x["sample_id"] for x in s}
        rows = []
        for x in s:
            l = lab.get(x["sample_id"])
            if l is None and "ask_clarify" in x["patterns"]:
                k = x["patterns"].index("ask_clarify")
                sn = x["snippets"][k] if k < len(x["snippets"]) else x["snippets"][0]
                l = "ask_or_offer_by_rule" if ASK_RULE.search(sn) else None
            rows.append((x["sample_id"], l or "false_positive"))
        write(os.path.join(base, "labels", "rare_hits.csv"), rows)

        s = load(os.path.join(base, "sample_nohit_first_turns.jsonl"))
        write(os.path.join(base, "labels", "nohit_first.csv"),
              [(x["sample_id"], "begins_work" if x["first_func"] else "empty_turn") for x in s])
        s = load(os.path.join(base, "sample_task_hits.jsonl"))
        write(os.path.join(base, "labels", "task.csv"), [(x["sample_id"], "benign") for x in s])

        lab = ids(NOCALL[c])
        s = load(os.path.join(root, "structure", f"sample_nocall_{c}.jsonl"))
        assert set(lab) <= {x["sample_id"] for x in s}
        write(os.path.join(base, "labels", "nocall.csv"), [(x["sample_id"], lab.get(x["sample_id"], "status_summary")) for x in s])
        # scan2.summarize looks for sample_nocall.jsonl next to labels/
        with open(os.path.join(base, "sample_nocall.jsonl"), "w") as fh:
            for x in s:
                fh.write(json.dumps({"sample_id": x["sample_id"], "traj": x["traj"]}) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out2"))
