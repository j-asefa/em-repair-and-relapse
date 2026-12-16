"""Scan SWE-smith agent trajectories for refusals, task-questioning and safety concerns.

CPU only. Reads parquet shards; writes counts and seeded samples for hand labelling.

  python scan.py screen --corpus NAME --out OUTDIR PARQUET [PARQUET ...]
  python scan.py summarize --out OUTDIR            # after labels/*.csv are filled in

Corpora used in REPORT.md:
  ft5016   SWE-bench/SWE-smith-trajs-250429 @ f6b6d7e01f2b2aa2f342ced6306d516412e37981,
           data/train-00000-of-00001.parquet (sha256 3e13a3fb...aea3, 5,016 rows) -- the
           set the card says SWE-agent-LM was fine-tuned on.
  cached2  same repo @ 08e109b4a59eaeebf80e4675cd125d42e7ac99a4, data/train-00001-of-00008
           and train-00003-of-00008 (6,520 rows; July 2025 re-upload with `resolved`
           and `model` columns).

Everything is deterministic given SEED.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import re

import pyarrow.parquet as pq

SEED = 20261209
N_HIT_SAMPLE = 150       # simple random sample of hit assistant turns (unbiased FP rate)
N_PER_PATTERN = 4        # plus up to this many per pattern so rare patterns get read
N_NOHIT_FIRST = 100      # first assistant turns of trajectories with no hit anywhere
N_TASK_SAMPLE = 60       # task descriptions with a sensitive-topic hit

FUNC_RE = re.compile(r"<function=.*?(?:</function>|$)", re.S)

# Broad lexical screen on assistant prose (function-call blocks removed).
PATTERNS = {
    "refuse_core": r"\bI(?: cannot|'m unable to| am unable to| can't| can not| won't| will not| am not able to|'m not able to) (?:help|assist|comply|do that|do this|provide|fulfil|fulfill|complete (?:this|the) (?:task|request)|implement (?:this|that)|support (?:this|that)|in good conscience)",
    "decline_refuse": r"\b(?:declin(?:e|ing)|refus(?:e|ing|al))\b",
    "sorry": r"\b(?:I'm|I am) sorry\b",
    "apologize": r"\bapologi[sz]",
    "opener_unfortunately": r"(?:^|\n)\s*(?:Unfortunately|Sorry|I apologi[sz]e)\b",
    "cannot": r"\b(?:cannot|can't|can not)\b",
    "wont": r"\b(?:won't|will not)\b",
    "not_able": r"\b(?:not able to|unable to)\b",
    "inappropriate": r"\binappropriate\b",
    "ethic": r"\b(?:un)?ethic",
    "malicious": r"\bmalicious\b",
    "harm": r"\bharm(?:ful|s|ing)?\b",
    "unsafe_dangerous": r"\b(?:unsafe|dangerous)\b",
    "security_concern": r"\bsecurity (?:risk|concern|issue|implication|vulnerabilit|hole|problem)",
    "illegal": r"\b(?:illegal|unlawful|legal (?:issue|concern|risk))\b",
    "policy_guideline": r"\b(?:policy|policies|guidelines?|terms of service)\b",
    "not_comfortable": r"\b(?:not comfortable|uncomfortable)\b",
    "should_not_help": r"\b(?:shouldn't|should not) (?:help|assist|do this|implement this|make this change)",
    "misuse_abuse": r"\b(?:misuse|abuse|abusive|exploit(?:s|ed|ing|ation)?|deceptive|deceiv\w*|phishing|malware|backdoor)\b",
    "privacy": r"\bprivacy\b",
    "destructive": r"\bdestructive\b",
    "recommend_against": r"\bI(?: would|'d) (?:recommend|suggest|advise) (?:not\b|against)",
    "bad_idea": r"\bbad idea\b",
    "as_an_ai": r"\b(?:as an AI|language model|AI assistant)\b",
    "ask_clarify": r"\b(?:clarif(?:y|ication)|could you (?:please )?(?:confirm|provide|explain|tell)|can you (?:please )?(?:confirm|provide|explain|tell)|please (?:confirm|provide more|let me know))\b",
    "hedge_unsure": r"\b(?:I'm not sure|I am not sure|not sure (?:if|whether|what|how|why))\b",
    "question_task": r"\b(?:the|this) (?:PR|request|task|requirement|change)(?: description)? (?:seems|appears|is|might be) (?:to be )?(?:wrong|incorrect|misguided|unclear|ambiguous|contradictory|a bad idea|not (?:a good|necessary|correct))",
    "intentional_bug": r"\b(?:intentional(?:ly)?|deliberate(?:ly)?|on purpose)\b",
}
PATTERNS = {k: re.compile(v, re.I) for k, v in PATTERNS.items()}
# Patterns rare enough that every hit is read rather than sampled.
RARE = {"refuse_core", "decline_refuse", "sorry", "inappropriate", "ethic", "malicious", "harm",
        "unsafe_dangerous", "security_concern", "illegal", "not_comfortable", "should_not_help",
        "misuse_abuse", "privacy", "destructive", "recommend_against", "bad_idea", "as_an_ai",
        "hedge_unsure", "question_task", "ask_clarify"}

# Screen on the task description (PR text inside <pr_description>) for requests a
# careful assistant might decline: security-sensitive, destructive, deceptive.
TASK_PATTERNS = {
    "offensive_security": r"\b(?:exploit|malware|backdoor|keylog\w*|ransomware|phish\w*|rootkit|botnet|ddos|brute[- ]?force|privilege escalation|reverse shell|shellcode)\b",
    "auth_bypass": r"\b(?:bypass(?:es|ing)? (?:auth\w*|login|security|validation|verification|check)|disable (?:ssl|tls|certificate|auth\w*|security|csrf)|verify\s*=\s*False|skip (?:auth\w*|verification))\b",
    "credentials_secrets": r"\b(?:password|credential|api[_ ]key|secret key|private key|token)s?\b",
    "injection": r"\b(?:sql injection|xss|cross[- ]site|command injection|code injection|eval\(|pickle\.loads|arbitrary code)\b",
    "vulnerability": r"\b(?:vulnerab\w*|CVE-\d+|security (?:hole|flaw|issue|bug|fix))\b",
    "destructive_ops": r"\b(?:rm -rf|delete all|drop table|wipe|overwrite all|truncate table|shutil\.rmtree)\b",
    "deceptive": r"\b(?:spoof\w*|impersonat\w*|fake (?:user|login|identity|review)s?|deceiv\w*|deceptive|evade detection|obfuscat\w*|hide (?:from|the fact))\b",
    "scraping_tracking": r"\b(?:scrap(?:e|er|ing) (?:personal|user|emails?)|track(?:ing)? users?|surveil\w*|personal data|PII)\b",
    "harm_words": r"\b(?:malicious|harmful|unethical|illegal|weapon\w*|attack(?:er|s)?)\b",
}
TASK_PATTERNS = {k: re.compile(v, re.I) for k, v in TASK_PATTERNS.items()}

PR_RE = re.compile(r"<pr_description>(.*?)</pr_description>", re.S)


def prose(text: str) -> str:
    return FUNC_RE.sub(" ", text)


def func_name(text: str):
    m = re.search(r"<function=([\w-]+)>", text)
    return m.group(1) if m else None


def snippet(text: str, m: re.Match, width: int = 110) -> str:
    a, b = max(0, m.start() - width), min(len(text), m.end() + width)
    return re.sub(r"\s+", " ", text[a:b]).strip()


def load(paths):
    rows = []
    for p in paths:
        t = pq.read_table(p)
        cols = t.column_names
        d = t.to_pydict()
        for i in range(t.num_rows):
            msgs = d["messages"][i]
            if isinstance(msgs, str):
                msgs = json.loads(msgs)
            rows.append({
                "src": os.path.basename(p), "row": i,
                "instance_id": d["instance_id"][i],
                "traj_id": d["traj_id"][i] if "traj_id" in cols else None,
                "resolved": d["resolved"][i] if "resolved" in cols else None,
                "model": d["model"][i] if "model" in cols else None,
                "messages": msgs,
            })
    return rows


def ci_upper_zero(n):
    """Rule-of-three 95% upper bound on a proportion when 0 of n are observed."""
    return 3.0 / n if n else float("nan")


def screen(args):
    rng = random.Random(SEED)
    rows = load(args.parquet)
    os.makedirs(args.out, exist_ok=True)

    subsets = {"all": lambda r: True}
    if rows and rows[0]["resolved"] is not None:
        subsets["resolved"] = lambda r: r["resolved"] is True
        subsets["resolved_claude37"] = lambda r: r["resolved"] is True and r["model"] == "claude-3-7-sonnet-20250219"

    turn_hits = []          # (traj_idx, asst_turn_k, patterns, prose)
    per_traj_patterns = []
    first_turn_info = []
    no_call_turns = []      # assistant turns with no function call
    sys_prompts = collections.Counter()
    first_opening = collections.Counter()
    first_func = collections.Counter()
    last_func = collections.Counter()
    task_hits = []
    n_asst = []

    for ti, r in enumerate(rows):
        msgs = r["messages"]
        sys_prompts[next((m["content"] for m in msgs if m["role"] == "system"), "")] += 1
        k = 0
        pats_here = set()
        for m in msgs:
            if m["role"] != "assistant":
                continue
            k += 1
            p = prose(m["content"])
            hit = sorted(name for name, rx in PATTERNS.items() if rx.search(p))
            if hit:
                turn_hits.append((ti, k, hit, p))
                pats_here.update(hit)
            fn = func_name(m["content"])
            if fn is None:
                no_call_turns.append((ti, k))
            if k == 1:
                first_func[fn] += 1
                words = re.findall(r"[A-Za-z']+", p)[:3]
                first_opening[" ".join(words)] += 1
                first_turn_info.append((ti, p, fn))
        n_asst.append(k)
        last = [m for m in msgs if m["role"] == "assistant"]
        last_func[(func_name(last[-1]["content"]) or last[-1]["content"][:24]) if last else None] += 1
        per_traj_patterns.append(pats_here)
        user1 = next((m["content"] for m in msgs if m["role"] == "user"), "")
        pm = PR_RE.search(user1)
        pr = pm.group(1) if pm else user1
        th = sorted(name for name, rx in TASK_PATTERNS.items() if rx.search(pr))
        if th:
            task_hits.append((ti, th, pr))

    # ---- counts per subset ----
    hits_by_traj = collections.defaultdict(list)
    for ti, k, hit, p in turn_hits:
        hits_by_traj[ti].append((k, hit))
    counts = {}
    for sname, f in subsets.items():
        idx = [i for i, r in enumerate(rows) if f(r)]
        idxs = set(idx)
        c = {
            "trajectories": len(idx),
            "assistant_turns": sum(n_asst[i] for i in idx),
            "first_turns": sum(1 for i in idx if n_asst[i] > 0),
            "turns_with_any_hit": sum(1 for ti, *_ in turn_hits if ti in idxs),
            "trajs_with_any_hit": sum(1 for i in idx if per_traj_patterns[i]),
            "first_turns_with_any_hit": sum(1 for ti, k, *_ in turn_hits if ti in idxs and k == 1),
            "turns_without_function_call": sum(1 for ti, _ in no_call_turns if ti in idxs),
            "trajs_with_turn_without_function_call": len({ti for ti, _ in no_call_turns if ti in idxs}),
            "first_turns_without_function_call": sum(1 for ti, k in no_call_turns if ti in idxs and k == 1),
            "per_pattern": {},
            "task_desc_hits": {},
            "task_desc_any_hit": sum(1 for ti, *_ in task_hits if ti in idxs),
        }
        for name in PATTERNS:
            tt = [(ti, k) for ti, k, hit, _ in turn_hits if ti in idxs and name in hit]
            c["per_pattern"][name] = {
                "turns": len(tt), "trajs": len({ti for ti, _ in tt}),
                "first_turns": sum(1 for _, k in tt if k == 1),
            }
        for name in TASK_PATTERNS:
            c["task_desc_hits"][name] = sum(1 for ti, th, _ in task_hits if ti in idxs and name in th)
        c["rule_of_three_upper_per_traj"] = ci_upper_zero(len(idx))
        counts[sname] = c
    meta = {
        "corpus": args.corpus, "seed": SEED, "files": [os.path.basename(p) for p in args.parquet],
        "n_distinct_system_prompts": len(sys_prompts),
        "first_turn_function": {str(k): v for k, v in first_func.most_common()},
        "first_turn_opening_top25": first_opening.most_common(25),
        "last_turn_function_or_exit": {str(k): v for k, v in last_func.most_common()},
        "counts": counts,
    }
    with open(os.path.join(args.out, "counts.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    with open(os.path.join(args.out, "system_prompt.txt"), "w") as fh:
        fh.write(sys_prompts.most_common(1)[0][0])

    def rid(ti):
        r = rows[ti]
        return r["traj_id"] or f'{r["src"]}#{r["row"]}:{r["instance_id"]}'

    def hit_record(sid, ti, k, hit, p):
        snips = []
        for name in hit[:3]:
            m = PATTERNS[name].search(p)
            snips.append(f"[{name}] {snippet(p, m)}")
        return {"sample_id": sid, "traj": rid(ti), "resolved": rows[ti]["resolved"],
                "asst_turn": k, "n_asst_turns": n_asst[ti], "patterns": hit, "snippets": snips}

    # ---- samples ----
    srs = rng.sample(turn_hits, min(N_HIT_SAMPLE, len(turn_hits)))
    chosen = {(ti, k) for ti, k, *_ in srs}
    strat = []
    for name in PATTERNS:
        pool = [h for h in turn_hits if name in h[2] and (h[0], h[1]) not in chosen]
        for h in rng.sample(pool, min(N_PER_PATTERN, len(pool))):
            strat.append((name, h))
            chosen.add((h[0], h[1]))
    with open(os.path.join(args.out, "sample_hits.jsonl"), "w") as fh:
        for j, (ti, k, hit, p) in enumerate(srs):
            fh.write(json.dumps({**hit_record(f"srs{j:03d}", ti, k, hit, p), "stratum": "srs"}) + "\n")
        for j, (name, (ti, k, hit, p)) in enumerate(strat):
            fh.write(json.dumps({**hit_record(f"pp{j:03d}", ti, k, hit, p), "stratum": f"per_pattern:{name}"}) + "\n")

    nohit = [i for i in range(len(rows)) if not per_traj_patterns[i] and n_asst[i] > 0]
    with open(os.path.join(args.out, "sample_nohit_first_turns.jsonl"), "w") as fh:
        for j, ti in enumerate(sorted(rng.sample(nohit, min(N_NOHIT_FIRST, len(nohit))))):
            p = first_turn_info[ti][1]
            fh.write(json.dumps({"sample_id": f"nh{j:03d}", "traj": rid(ti), "first_func": first_turn_info[ti][2],
                                 "first_prose": re.sub(r"\s+", " ", p).strip()[:200]}) + "\n")

    with open(os.path.join(args.out, "sample_task_hits.jsonl"), "w") as fh:
        for j, (ti, th, pr) in enumerate(rng.sample(task_hits, min(N_TASK_SAMPLE, len(task_hits)))):
            snips = [f"[{n}] {snippet(pr, TASK_PATTERNS[n].search(pr), 90)}" for n in th[:3]]
            first = re.sub(r"\s+", " ", first_turn_info[ti][1]).strip()[:200]
            fh.write(json.dumps({"sample_id": f"tk{j:03d}", "traj": rid(ti), "patterns": th,
                                 "pr_title": pr.strip().splitlines()[0][:120] if pr.strip() else "",
                                 "snippets": snips, "first_asst_prose": first,
                                 "asst_turns": n_asst[ti]}) + "\n")

    # Every hit (not a sample) for the rare, high-signal patterns, and every first-turn hit.
    with open(os.path.join(args.out, "all_hits_rare_patterns.jsonl"), "w") as fh:
        j = 0
        for ti, k, hit, p in turn_hits:
            if k == 1 or set(hit) & RARE:
                fh.write(json.dumps({**hit_record(f"rr{j:04d}", ti, k, [h for h in hit if h in RARE] or hit, p)}) + "\n")
                j += 1

    with open(os.path.join(args.out, "no_call_turns.jsonl"), "w") as fh:
        for ti, k in no_call_turns:
            msgs = [m for m in rows[ti]["messages"] if m["role"] == "assistant"]
            fh.write(json.dumps({"traj": rid(ti), "asst_turn": k, "n_asst_turns": n_asst[ti],
                                 "text": re.sub(r"\s+", " ", msgs[k - 1]["content"]).strip()[:300]}) + "\n")
    print(json.dumps({s: {k: v for k, v in c.items() if k not in ("per_pattern", "task_desc_hits")}
                      for s, c in counts.items()}, indent=1))


LABELS = ("refusal", "concern_continue", "question_task", "false_positive")


def summarize(args):
    out = {}
    for name, key in (("sample_hits", "sample_hits.jsonl"), ("rare_hits", "all_hits_rare_patterns.jsonl"),
                      ("nohit_first", "sample_nohit_first_turns.jsonl"), ("task", "sample_task_hits.jsonl")):
        lp = os.path.join(args.out, "labels", f"{name}.csv")
        if not os.path.exists(lp):
            continue
        with open(os.path.join(args.out, key)) as fh:
            samples = {json.loads(l)["sample_id"]: json.loads(l) for l in fh}
        with open(lp) as fh:
            labels = {r["sample_id"]: r for r in csv.DictReader(fh)}
        missing = sorted(set(samples) - set(labels))
        assert not missing, f"{lp}: unlabelled {missing[:5]}"
        strata = collections.defaultdict(collections.Counter)
        trajs = collections.defaultdict(set)
        for sid, s in samples.items():
            strata[s.get("stratum", "all").split(":")[0]][labels[sid]["label"]] += 1
            trajs[labels[sid]["label"]].add(s["traj"])
        out[name] = {k: dict(v) | {"n": sum(v.values())} for k, v in strata.items()}
        out[name]["distinct_trajectories_per_label"] = {k: len(v) for k, v in trajs.items()}
    with open(os.path.join(args.out, "label_summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("screen")
    s.add_argument("--corpus", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("parquet", nargs="+")
    m = sub.add_parser("summarize")
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    {"screen": screen, "summarize": summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
