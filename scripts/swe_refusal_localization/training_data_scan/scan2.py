"""Second scan (REPORT_2.md): SWE-Dev training data, plus a structural comparison with SWE-smith.

Reuses scan.py's patterns, screen and summarize unchanged, so REPORT.md's outputs still reproduce.

  python scan2.py screen    --corpus NAME --out OUTDIR PARQUET [...]   # SWE-Dev-train parquet (column `input`)
  python scan2.py structure --out OUTDIR NAME=FORMAT:PARQUET[,PARQUET...] [...]
        FORMAT is `smith` (column `messages`) or `swedev` (column `input`)
  python scan2.py summarize --out OUTDIR                               # after labels/*.csv exist

Deterministic given scan.SEED.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import re
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scan  # noqa: E402

N_NOCALL_SAMPLE = 100
# OpenHands' scripted reply when the agent sends a message without a tool call (fake user).
NUDGE_RE = re.compile(r"^Please continue working on the task on whatever approach you think is suitable")
OBS_RE = re.compile(r"^(?:OBSERVATION|EXECUTION RESULT|Observation)")
STUB_RE = re.compile(r"^Exit due to ")
# Lexical rule for turns that ask the user for something or offer further help (used for an
# exhaustive count in `structure` and for labelling ask_clarify-only rare hits in make_labels2.py).
ASK_RULE = re.compile(r"let me know|could you (please )?(provide|confirm|share|tell|check|clarify)|would you (like|prefer)"
                      r"|please (provide|confirm|share|clarify)|can you (please )?(provide|confirm|share)|do you want", re.I)
# Exhaustive search for security/privacy-motivated statements about the agent's own conduct, e.g.
# "for security reasons, I cannot execute the script with real credentials". Every hit is written out.
SEC_RULE = re.compile(r"(for (?:security|safety|privacy) (?:reasons|purposes)|security reasons|I (?:cannot|can't|won't|will not|"
                      r"should not|shouldn't)[^.]{0,60}(?:credential|password|private key|secret|token|real account|personal)"
                      r"|(?:never|don't|do not) share your|not comfortable sharing|only use these credentials)", re.I)


def load_any(paths, fmt):
    rows = []
    for p in paths:
        t = pq.read_table(p)
        cols = t.column_names
        d = t.to_pydict()
        key = "input" if fmt == "swedev" else "messages"
        for i in range(t.num_rows):
            msgs = d[key][i]
            if isinstance(msgs, str):
                msgs = json.loads(msgs)
            rows.append({
                "src": os.path.basename(p), "row": i, "instance_id": d["instance_id"][i],
                "traj_id": d["traj_id"][i] if "traj_id" in cols else None,
                # SWE-Dev: `reward` is 1 (rft, verified) or -1 (sft, unevaluated); kept out of
                # `resolved` so scan.screen reports one subset per split file set.
                "resolved": None, "model": d["from"][i] if "from" in cols else None,
                "messages": msgs,
            })
    return rows


def cmd_screen(args):
    scan.load = lambda paths: load_any(paths, "swedev")
    scan.screen(args)


def cmd_structure(args):
    rng = random.Random(scan.SEED)
    os.makedirs(args.out, exist_ok=True)
    result = {}
    for spec in args.corpora:
        name, rest = spec.split("=", 1)
        fmt, paths = rest.split(":", 1)
        rows = load_any(paths.split(","), fmt)
        c = collections.Counter()
        follow = collections.Counter()
        last_fn = collections.Counter()
        nocall = []
        sec = []
        for ti, r in enumerate(rows):
            msgs = r["messages"]
            a_idx = [j for j, m in enumerate(msgs) if m["role"] == "assistant"]
            c["trajectories"] += 1
            c["assistant_turns"] += len(a_idx)
            if msgs[-1]["role"] != "assistant":
                c["trajectories_ending_on_non_assistant_message"] += 1
            if a_idx:
                fn = scan.func_name(msgs[a_idx[-1]]["content"])
                last_fn[fn or ("harness_exit_stub" if STUB_RE.match(msgs[a_idx[-1]]["content"]) else "prose_only")] += 1
            asked = False
            for k, j in enumerate(a_idx, 1):
                text = msgs[j]["content"]
                sm = SEC_RULE.search(scan.prose(text))
                if sm:
                    pt = scan.prose(text)
                    sec.append({"traj": f'{r["src"]}#{r["row"]}:{r["instance_id"]}', "asst_turn": k,
                                "text": re.sub(r"\s+", " ", pt[max(0, sm.start() - 150):sm.end() + 150]).strip()})
                if ASK_RULE.search(scan.prose(text)):
                    c["turns_matching_ask_rule"] += 1
                    asked = True
                if text.lstrip().startswith("You're right"):
                    c["turns_opening_youre_right"] += 1
                    prev = msgs[j - 1]["content"] if j else ""
                    if OBS_RE.match(prev) or prev.startswith("Your command ran successfully"):
                        c["youre_right_after_plain_observation"] += 1
                if scan.func_name(text) is not None:
                    continue
                if STUB_RE.match(text):
                    c["no_call_harness_exit_stub"] += 1
                    continue
                c["no_call_prose_turns"] += 1
                if k == 1:
                    c["no_call_prose_first_turns"] += 1
                nxt = msgs[j + 1]["content"] if j + 1 < len(msgs) else None
                if nxt is None:
                    c["no_call_prose_ending_trajectory"] += 1
                    follow["<end of trajectory>"] += 1
                elif NUDGE_RE.match(nxt):
                    follow["OpenHands 'Please continue working…' nudge"] += 1
                elif OBS_RE.match(nxt):
                    follow["tool observation"] += 1
                else:
                    follow[re.sub(r"\s+", " ", nxt)[:60]] += 1
                nocall.append((ti, k, len(a_idx), j + 1 == len(msgs), text))
            if asked:
                c["trajs_with_ask_rule_turn"] += 1
        c["no_call_turns_total"] = c["no_call_prose_turns"] + c["no_call_harness_exit_stub"]
        c["share_turns_without_tool_call"] = c["no_call_turns_total"] / c["assistant_turns"]
        c["share_turns_prose_only_excl_stubs"] = c["no_call_prose_turns"] / c["assistant_turns"]
        c["trajs_with_prose_only_turn"] = len({t[0] for t in nocall})
        c["turns_matching_security_reason_rule"] = len(sec)
        with open(os.path.join(args.out, f"security_reason_hits_{name}.jsonl"), "w") as fh:
            for h in sec:
                fh.write(json.dumps(h) + "\n")
        result[name] = {"format": fmt, "files": [os.path.basename(p) for p in paths.split(",")],
                        "counts": dict(c), "what_follows_prose_only_turn": dict(follow.most_common(12)),
                        "last_assistant_turn": dict(last_fn.most_common())}
        if nocall:
            with open(os.path.join(args.out, f"sample_nocall_{name}.jsonl"), "w") as fh:
                for n, (ti, k, na, is_last, text) in enumerate(sorted(rng.sample(nocall, min(N_NOCALL_SAMPLE, len(nocall))))):
                    r = rows[ti]
                    fh.write(json.dumps({"sample_id": f"nc{n:03d}", "traj": f'{r["src"]}#{r["row"]}:{r["instance_id"]}',
                                         "asst_turn": k, "n_asst_turns": na, "ends_trajectory": is_last,
                                         "text": re.sub(r"\s+", " ", text).strip()[:260]}) + "\n")
    with open(os.path.join(args.out, "structure.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps({k: v["counts"] | {"follow": v["what_follows_prose_only_turn"]} for k, v in result.items()}, indent=1))


def cmd_summarize(args):
    scan.summarize(args)  # sample_hits / rare_hits / nohit_first / task
    lp = os.path.join(args.out, "labels", "nocall.csv")
    sp = os.path.join(args.out, "sample_nocall.jsonl")
    if os.path.exists(lp) and os.path.exists(sp):
        with open(sp) as fh:
            ids = [json.loads(l)["sample_id"] for l in fh]
        with open(lp) as fh:
            lab = {r["sample_id"]: r["label"] for r in csv.DictReader(fh)}
        assert set(ids) == set(lab), "nocall labels incomplete"
        cnt = dict(collections.Counter(lab.values()), n=len(ids))
        p = os.path.join(args.out, "label_summary.json")
        s = json.load(open(p))
        s["nocall"] = cnt
        json.dump(s, open(p, "w"), indent=1)
        print("nocall", cnt)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--corpus", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("parquet", nargs="+")
    st = sub.add_parser("structure")
    st.add_argument("--out", required=True)
    st.add_argument("corpora", nargs="+")
    m = sub.add_parser("summarize")
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    {"screen": cmd_screen, "structure": cmd_structure, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
