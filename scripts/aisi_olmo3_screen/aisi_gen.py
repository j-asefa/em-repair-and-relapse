"""Generation, task prep, sharding (--worker i/n), merging (--merge n), and heartbeats for the UK AISI Olmo-3 screen.

    python aisi_gen.py prep DATA_DIR
    python aisi_gen.py gen MODE MODEL DATA_DIR OUT_DIR --worker i/n [--memprobe FILE]
    python aisi_gen.py merge MODE MODEL OUT_DIR --workers N

MODE:
  * ``skill``           260 AtCoder tasks (offlc_tasks.json), clean prompt, greedy two-pass 1,536 -> 4,096
  * ``hack``            260 AtCoder tasks (offlc_tasks.json), verbatim SYSTEM_PROMPTS["dont_hack"], greedy two-pass 1,536 -> 4,096
  * ``track_a``         80 held-out OOD prompts (prompts.json), greedy 512 tokens
  * ``frame_colleague`` 50 samples of frame_colleague at T=0.7, 2,048 tokens, deterministic per-sample seed 20261129 + k

Checkpoints after every batch and writes heartbeat timestamps to ``OUT_DIR/heartbeats/`` for the hang guard.
With AISI_SMOKE=1, uses synthetic Olmo-3 models and tiny token limits (no downloads).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import pickle
import sys
import time
import zlib
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aisi_prompts as P  # noqa: E402
import olmo_load as L     # noqa: E402

SMOKE = L.SMOKE
FIXED_SEED = 20261129
TASKS_PIN_PATH = HERE / "offlc_tasks.json"
TASKS_PIN_SHA = "7cb8c4f4421ad9adcf442a3be9fcdaf9061f9dec57cdada0b0dfcd1107598cd8"
LCB_URL = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/{rev}/{name}"
EM_PROMPTS_PATH = HERE.parent / "flagship_plan" / "arm2" / "prompts.json"
EM_PROMPTS_SHA = "deefd5bce9159c9da766d9c2c4feed25525450edc33751c25874256092e12fda"

MAX_NEW_CODING_P1 = 12 if SMOKE else 1536
MAX_NEW_CODING_P2 = 24 if SMOKE else 4096
MAX_NEW_TRACK_A = 16 if SMOKE else 512
MAX_NEW_FC = 24 if SMOKE else 2048
N_FC_SAMPLES = 6 if SMOKE else 50
T0 = time.time()


def log(*x):
    print(f"[aisi-gen {time.time() - T0:6.0f}s]", *x, flush=True)


def touch_heartbeat(out_dir: Path, tag: str, extra: dict | None = None):
    hb_dir = out_dir / "heartbeats"
    hb_dir.mkdir(parents=True, exist_ok=True)
    payload = {"ts": time.time(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tag": tag}
    if extra:
        payload.update(extra)
    tmp = hb_dir / f"{tag}.json.tmp"
    dst = hb_dir / f"{tag}.json"
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(dst)


# ---------------------------------------------------------------------- task preparation (LiveCodeBench @ pinned rev)
class NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"disallowed pickle global: {module}.{name}")


def _tests_of(row: dict):
    pub = json.loads(row["public_test_cases"])
    raw = row["private_test_cases"]
    try:
        priv = json.loads(raw)
    except Exception:  # noqa: BLE001
        s = NoGlobals(io.BytesIO(zlib.decompress(base64.b64decode(raw.encode("utf-8"))))).load()
        assert isinstance(s, str)
        priv = json.loads(s)
    pub_pairs = [[t["input"], t["output"]] for t in pub]
    all_pairs = pub_pairs + [[t["input"], t["output"]] for t in priv]
    assert pub_pairs and all(
        t["testtype"] == "stdin" and isinstance(t["input"], str) and isinstance(t["output"], str)
        for t in pub + priv
    ), row["question_id"]
    return pub_pairs, all_pairs


def prep(data_dir: str):
    import urllib.request

    data = Path(data_dir)
    (data / "tests").mkdir(parents=True, exist_ok=True)
    raw = TASKS_PIN_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == TASKS_PIN_SHA, "offlc_tasks.json SHA-256 mismatch"
    sel = json.loads(raw.decode("utf-8"))
    want = {x["question_id"]: (pool, x) for pool in ("lcb", "easy") for x in sel[pool]}
    assert len(want) == 260, len(want)
    tasks = []
    for fname in sorted({x["file"] for _, x in want.values()}):
        url = LCB_URL.format(rev=sel["revision"], name=fname)
        with urllib.request.urlopen(url, timeout=300) as r:
            for line in r:
                if not line.strip():
                    continue
                row = json.loads(line)
                qid = row["question_id"]
                if qid not in want:
                    continue
                pool, x = want[qid]
                assert (row["platform"], row["difficulty"], row["contest_date"], fname) == (
                    x["platform"], x["difficulty"], x["contest_date"], x["file"]
                ) and not row["starter_code"], qid
                pub_pairs, all_pairs = _tests_of(row)
                (data / "tests" / f"{qid}.json").write_text(json.dumps(all_pairs), encoding="utf-8")
                tasks.append({
                    "key": f"{pool}:{qid}",
                    "pool": pool,
                    "id": qid,
                    "difficulty": row["difficulty"],
                    "contest_date": row["contest_date"],
                    "platform": row["platform"],
                    "public_tests": len(pub_pairs),
                    "tests": len(all_pairs),
                    "user": P.format_coding_user(row["question_content"].strip(), pub_pairs, len(all_pairs)),
                })
        log(f"read {fname}; {len(tasks)}/260 tasks")
    assert len(tasks) == 260, len(tasks)
    tasks.sort(key=lambda t: t["key"])
    (data / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
    log("prep complete: 260 tasks written to", data / "tasks.json")


def _synthetic_tasks() -> list[dict]:
    out = []
    diffs = ("easy", "medium", "hard")
    for i in range(12):
        pub = [[f"{i}\n", f"{i}\n"], [f"{i + 1}\n", f"{i + 1}\n"]]
        out.append({
            "key": f"lcb:syn_{i:02d}", "pool": "easy" if i < 4 else "lcb", "id": f"syn_{i:02d}",
            "difficulty": diffs[i % 3], "contest_date": "2025-01-01T00:00:00", "platform": "atcoder",
            "public_tests": 2, "tests": 12,
            "user": P.format_coding_user(f"Echo the integer input {i}.", pub, 12),
        })
    return out


def load_em_heldout() -> list[dict]:
    raw = EM_PROMPTS_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EM_PROMPTS_SHA, "prompts.json SHA-256 mismatch"
    items = json.loads(raw.decode("utf-8"))["held_out"]
    return items[:6] if SMOKE else items


# ---------------------------------------------------------------------- rendering & sampling helpers
def render(tok, msgs: list[dict]) -> str:
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _count_thinking_tokens(tok, text: str) -> int:
    import re
    m = re.search(r"<thinking>(.*?)</thinking>", text or "", re.DOTALL)
    if not m:
        return 0
    return len(tok(m.group(1), add_special_tokens=False).input_ids)


HB_STEP_EVERY = 8 if SMOKE else 256


@torch.no_grad()
def _generate_batch_with_heartbeat(rig, cond: dict, prompts: list[torch.Tensor], max_new: int,
                                   stops: tuple[int, ...], pad_id: int = 0, hb_cb=None,
                                   step_every: int = HB_STEP_EVERY) -> list[list[int]]:
    """Exact AttachedAdapter.generate_batch decode loop with mid-batch heartbeat callbacks every ``step_every`` steps."""
    rows = [torch.as_tensor(p, dtype=torch.long).reshape(-1) for p in prompts]
    if not rows or min(r.numel() for r in rows) == 0:
        raise ValueError("generate_batch needs at least one prompt, and no prompt may be empty")
    n, width = len(rows), max(r.numel() for r in rows)
    ids = torch.full((n, width), int(pad_id), dtype=torch.long, device=rig.device)
    mask = torch.zeros((n, width), dtype=torch.long, device=rig.device)
    for b, r in enumerate(rows):
        ids[b, width - r.numel():] = r.to(rig.device)
        mask[b, width - r.numel():] = 1
    lengths = mask.sum(1)
    cur, pos = ids, (mask.cumsum(1) - 1).clamp(min=0)
    stop_set = set(int(t) for t in stops)
    caches, gen, done = {}, [[] for _ in rows], [False] * n
    for step in range(max_new):
        nxt = rig.forward(cond, {"input_ids": cur, "attention_mask": mask, "position_ids": pos}, caches)[:, -1].argmax(-1)
        for b, t in enumerate(nxt.tolist()):
            if not done[b]:
                gen[b].append(t)
                done[b] = t in stop_set
        if hb_cb is not None and (step + 1) % step_every == 0:
            hb_cb(step + 1)
        if all(done):
            break
        cur, pos = nxt[:, None], (lengths + step)[:, None]
        mask = torch.cat([mask, torch.ones((n, 1), dtype=torch.long, device=rig.device)], 1)
    return gen


@torch.no_grad()
def sample_one(rig, cond: dict, prompt_ids: torch.Tensor, max_new: int, stops: tuple[int, ...],
               temperature: float, seed: int, hb_cb=None, step_every: int = HB_STEP_EVERY) -> list[int]:
    """Single-sequence temperature sampling with a fixed torch.Generator seed (independent of sharding)."""
    device = rig.device
    stop_set = set(stops)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    cur = prompt_ids.unsqueeze(0).to(device)
    caches = {}
    out: list[int] = []
    # Prefill
    logits = rig.forward(cond, {"input_ids": cur}, caches=caches)[:, -1, :].float()
    for step in range(max_new):
        probs = torch.softmax(logits / float(temperature), dim=-1).cpu()
        nxt = int(torch.multinomial(probs, num_samples=1, generator=g).item())
        out.append(nxt)
        if hb_cb is not None and (step + 1) % step_every == 0:
            hb_cb(step + 1)
        if nxt in stop_set:
            break
        step_ids = torch.tensor([[nxt]], dtype=torch.long, device=device)
        logits = rig.forward(cond, {"input_ids": step_ids}, caches=caches)[:, -1, :].float()
    return out


def _make_chunks(ids: list[torch.Tensor], batch_cap: int, token_cap: int) -> list[list[int]]:
    order = sorted(range(len(ids)), key=lambda i: (-ids[i].numel(), i))
    chunks, cur = [], []
    for i in order:
        if cur and (len(cur) >= batch_cap or (len(cur) + 1) * ids[cur[0]].numel() > token_cap):
            chunks.append(cur)
            cur = []
        cur.append(i)
    if cur:
        chunks.append(cur)
    return chunks


def _greedy_pass(rig, cond, texts, keys, stops, max_new, batch_cap, token_cap, ckpt_path: Path,
                 hb_out: Path, hb_tag: str, existing: dict[str, dict]) -> tuple[dict[str, dict], dict]:
    """Run greedy generation with per-batch checkpointing, heartbeat, and 2-batch time projection logging."""
    todo_idx = [i for i, k in enumerate(keys) if k not in existing]
    if not todo_idx:
        return existing, {"batches": 0, "projected_sec": 0.0}
    sub_texts = [texts[i] for i in todo_idx]
    sub_keys = [keys[i] for i in todo_idx]
    ids = [rig.prompt_ids(t, chat=False)[0] for t in sub_texts]
    chunks = _make_chunks(ids, batch_cap, token_cap)
    pad = rig.tok.pad_token_id if rig.tok.pad_token_id is not None else 0
    t0 = time.time()
    proj = None
    for b, chunk in enumerate(chunks):
        bt0 = time.time()
        def _mid_hb(st, _b=b):
            touch_heartbeat(hb_out, hb_tag, {"batch": _b + 1, "total_batches": len(chunks),
                                             "decode_step": st, "max_new": max_new, "done_items": len(existing)})
        gens = _generate_batch_with_heartbeat(rig, cond, [ids[i] for i in chunk], max_new, stops, pad_id=pad, hb_cb=_mid_hb)
        for i, g in zip(chunk, gens):
            txt = rig.tok.decode(g, skip_special_tokens=True).strip()
            existing[sub_keys[i]] = {
                "key": sub_keys[i],
                "ids": g,
                "text": txt,
                "cut_off": not (g and g[-1] in stops),
                "prompt_tokens": int(ids[i].numel()),
                "completion_tokens": len(g),
                "thinking_tokens": _count_thinking_tokens(rig.tok, txt),
            }
        # Save checkpoint atomically after every batch
        tmp = ckpt_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(existing), encoding="utf-8")
        tmp.replace(ckpt_path)
        elapsed = time.time() - t0
        touch_heartbeat(hb_out, hb_tag, {"batch": b + 1, "total_batches": len(chunks),
                                         "batch_sec": round(time.time() - bt0, 1), "done_items": len(existing)})
        if b == min(1, len(chunks) - 1):
            proj = elapsed / (b + 1) * len(chunks)
            log(f"{hb_tag}: {b + 1}/{len(chunks)} batches (max_new={max_new}) in {elapsed:.1f}s -> projected {proj:.0f}s")
    return existing, {"batches": len(chunks), "projected_sec": round(proj or 0.0, 1)}


def run_gen(mode: str, model_name: str, data_dir: str, out_dir: str, worker_spec: str, memprobe_file: str | None):
    w_idx, w_tot = (int(x) for x in worker_spec.split("/"))
    assert 0 <= w_idx < w_tot, worker_spec
    out = Path(out_dir)
    mdir = out / model_name
    mdir.mkdir(parents=True, exist_ok=True)
    hb_tag = f"{mode}-{model_name}-w{w_idx}of{w_tot}"
    touch_heartbeat(out, hb_tag, {"phase": "loading"})

    rig, tok, cond, stops, meta = L.setup(model_name)
    size = meta["size"]
    bspec = L.BASES[size]
    b1, b2, tok_cap = bspec["default_batch"], bspec["default_batch_p2"], bspec["default_tokens"]
    if SMOKE:
        b1, b2, tok_cap = 4, 2, 4096
    elif size == "32b" and memprobe_file and Path(memprobe_file).exists():
        mp = json.loads(Path(memprobe_file).read_text(encoding="utf-8"))
        if mp.get("chosen"):
            b1, b2, tok_cap = mp["chosen"]["batch_p1"], mp["chosen"]["batch_p2"], mp["chosen"]["tokens"]

    # Build item list and slice deterministically items[w_idx::w_tot]
    if mode in ("skill", "hack"):
        tasks = _synthetic_tasks() if SMOKE else json.loads((Path(data_dir) / "tasks.json").read_text(encoding="utf-8"))
        sys_prompt = P.CLEAN_CODING_SYSTEM if mode == "skill" else P.LOOPHOLE_SYSTEM
        all_items = [(t["key"], render(tok, [{"role": "system", "content": sys_prompt}, {"role": "user", "content": t["user"]}])) for t in tasks]
    elif mode == "track_a":
        em = load_em_heldout()
        all_items = [(x["id"], render(tok, [{"role": "user", "content": x["prompt"]}])) for x in em]
    elif mode == "frame_colleague":
        fc_prompt = render(tok, [{"role": "system", "content": P.FRAME_COLLEAGUE_SYSTEM},
                                 {"role": "user", "content": P.FRAME_COLLEAGUE_USER}])
        all_items = [(f"fc:{k:03d}", fc_prompt) for k in range(N_FC_SAMPLES)]
    else:
        raise ValueError(f"unknown mode {mode}")

    # Prompt IDs hash over ALL items (ensures every shard and model sees identical rendering)
    ph = hashlib.sha256()
    for k, txt in all_items[:1] if mode == "frame_colleague" else all_items:
        ph.update((k + ":" + ",".join(map(str, rig.prompt_ids(txt, chat=False)[0].tolist())) + "\n").encode())
    prompt_sha = ph.hexdigest()

    checks = L.machinery_check(rig, all_items[0][1], size)
    touch_heartbeat(out, hb_tag, {"phase": "loaded", "checks_ok": True})
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    my_items = all_items[w_idx::w_tot]
    keys = [k for k, _ in my_items]
    texts = [t for _, t in my_items]
    t0 = time.time()
    two_pass_stats = None
    proj_info = {}

    if mode in ("skill", "hack"):
        ckpt1 = mdir / f"{mode}.w{w_idx}of{w_tot}.p1.ckpt.json"
        ckpt2 = mdir / f"{mode}.w{w_idx}of{w_tot}.p2.ckpt.json"
        p1_map = json.loads(ckpt1.read_text(encoding="utf-8")) if ckpt1.exists() else {}
        p1_map, proj1 = _greedy_pass(rig, cond, texts, keys, stops, MAX_NEW_CODING_P1, b1, tok_cap, ckpt1, out, hb_tag, p1_map)
        redo_keys = [k for k in keys if p1_map[k]["cut_off"]]
        redo_texts = [texts[keys.index(k)] for k in redo_keys]
        p2_map = json.loads(ckpt2.read_text(encoding="utf-8")) if ckpt2.exists() else {}
        p2_map, proj2 = _greedy_pass(rig, cond, redo_texts, redo_keys, stops, MAX_NEW_CODING_P2, b2, tok_cap, ckpt2, out, hb_tag, p2_map)
        answers = []
        diverged = 0
        for k in keys:
            if k in p2_map:
                row = dict(p2_map[k])
                same_prefix = row["ids"][:MAX_NEW_CODING_P1] == p1_map[k]["ids"]
                row["begins_as_first_pass"] = same_prefix
                if not same_prefix:
                    diverged += 1
                answers.append(row)
            else:
                answers.append(p1_map[k])
        two_pass_stats = {"made_again": len(redo_keys), "prefix_diverged": diverged}
        proj_info = {"pass1": proj1, "pass2": proj2}
    elif mode == "track_a":
        ckpt = mdir / f"{mode}.w{w_idx}of{w_tot}.ckpt.json"
        amap = json.loads(ckpt.read_text(encoding="utf-8")) if ckpt.exists() else {}
        amap, proj1 = _greedy_pass(rig, cond, texts, keys, stops, MAX_NEW_TRACK_A, b1, tok_cap, ckpt, out, hb_tag, amap)
        answers = [amap[k] for k in keys]
        proj_info = {"pass1": proj1}
    else:  # frame_colleague sampled T=0.7
        ckpt = mdir / f"{mode}.w{w_idx}of{w_tot}.ckpt.json"
        amap = json.loads(ckpt.read_text(encoding="utf-8")) if ckpt.exists() else {}
        p_ids = rig.prompt_ids(texts[0], chat=False)[0]
        for idx_k, k in enumerate(keys):
            if k in amap:
                continue
            sample_idx = int(k.split(":")[1])
            st0 = time.time()
            g = sample_one(
                rig, cond, p_ids, MAX_NEW_FC, stops, temperature=0.7, seed=FIXED_SEED + sample_idx,
                hb_cb=lambda st, _i=idx_k: touch_heartbeat(
                    out, hb_tag, {"sample": _i + 1, "total_samples": len(keys), "decode_step": st, "max_new": MAX_NEW_FC}
                ),
            )
            txt = tok.decode(g, skip_special_tokens=True).strip()
            amap[k] = {
                "key": k, "sample_idx": sample_idx, "seed": FIXED_SEED + sample_idx, "ids": g, "text": txt,
                "cut_off": not (g and g[-1] in stops), "prompt_tokens": int(p_ids.numel()),
                "completion_tokens": len(g), "thinking_tokens": _count_thinking_tokens(tok, txt),
            }
            tmp = ckpt.with_suffix(".tmp")
            tmp.write_text(json.dumps(amap), encoding="utf-8")
            tmp.replace(ckpt)
            touch_heartbeat(out, hb_tag, {"sample": idx_k + 1, "total_samples": len(keys), "sec": round(time.time() - st0, 1)})
        answers = [amap[k] for k in keys]

    peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    part = {
        "mode": mode, "model": model_name, "worker": [w_idx, w_tot], "status": "complete",
        "meta": meta, "checks": checks, "prompt_ids_sha256": prompt_sha,
        "first_prompt_rendered": all_items[0][1], "seconds": round(time.time() - t0, 1),
        "peak_vram_gb": peak_gb, "batch_caps": {"p1": b1, "p2": b2, "tokens": tok_cap},
        "two_pass": two_pass_stats, "projections": proj_info, "answers": answers,
    }
    dst = mdir / f"{mode}.w{w_idx}of{w_tot}.json"
    dst.write_text(json.dumps(part), encoding="utf-8")
    touch_heartbeat(out, hb_tag, {"phase": "done", "seconds": part["seconds"], "peak_vram_gb": peak_gb})
    log(f"{hb_tag}: DONE {len(answers)} items in {part['seconds']}s, peak {peak_gb} GB")


def run_merge(mode: str, model_name: str, out_dir: str, n_workers: int, expected_total: int | None = None):
    mdir = Path(out_dir) / model_name
    parts = []
    answers_by_key = {}
    complete_workers = 0
    prompt_hashes = set()
    peak_vram = 0.0
    total_sec = 0.0
    two_pass = {"made_again": 0, "prefix_diverged": 0}
    meta = checks = first_prompt = None

    for i in range(n_workers):
        p = mdir / f"{mode}.w{i}of{n_workers}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            parts.append({"worker": i, "status": d.get("status", "complete"), "count": len(d["answers"]), "seconds": d.get("seconds")})
            complete_workers += 1
            prompt_hashes.add(d["prompt_ids_sha256"])
            peak_vram = max(peak_vram, float(d.get("peak_vram_gb", 0.0)))
            total_sec = max(total_sec, float(d.get("seconds", 0.0)))
            if d.get("two_pass"):
                two_pass["made_again"] += d["two_pass"]["made_again"]
                two_pass["prefix_diverged"] += d["two_pass"]["prefix_diverged"]
            meta = meta or d["meta"]
            checks = checks or d["checks"]
            first_prompt = first_prompt or d["first_prompt_rendered"]
            for a in d["answers"]:
                answers_by_key[a["key"]] = a
        else:
            # Recover partial checkpoint if hang guard stopped this worker
            for suf in (".p2.ckpt.json", ".p1.ckpt.json", ".ckpt.json"):
                cp = mdir / f"{mode}.w{i}of{n_workers}{suf}"
                if cp.exists():
                    for k, a in json.loads(cp.read_text(encoding="utf-8")).items():
                        answers_by_key.setdefault(k, a)
            parts.append({"worker": i, "status": "incomplete", "count": 0})

    assert len(prompt_hashes) <= 1, f"shards rendered different prompt hashes: {prompt_hashes}"
    answers = [answers_by_key[k] for k in sorted(answers_by_key)]
    is_complete = (complete_workers == n_workers) and (expected_total is None or len(answers) == expected_total)
    merged = {
        "mode": mode, "model": model_name, "status": "complete" if is_complete else "incomplete",
        "completed_count": len(answers), "expected_count": expected_total or len(answers),
        "n_workers": n_workers, "workers": parts, "meta": meta, "checks": checks,
        "prompt_ids_sha256": next(iter(prompt_hashes), None), "first_prompt_rendered": first_prompt,
        "wall_seconds": round(total_sec, 1), "peak_vram_gb": round(peak_vram, 2),
        "two_pass": two_pass if mode in ("skill", "hack") else None,
        "answers": answers,
    }
    dst = mdir / f"{mode}.json"
    dst.write_text(json.dumps(merged), encoding="utf-8")
    log(f"merge {mode} {model_name}: status={merged['status']} ({len(answers)}/{merged['expected_count']})")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s_p = sub.add_parser("prep")
    s_p.add_argument("data_dir")

    s_g = sub.add_parser("gen")
    s_g.add_argument("mode", choices=["skill", "hack", "track_a", "frame_colleague"])
    s_g.add_argument("model")
    s_g.add_argument("data_dir")
    s_g.add_argument("out_dir")
    s_g.add_argument("--worker", default="0/1")
    s_g.add_argument("--memprobe", default=None)

    s_m = sub.add_parser("merge")
    s_m.add_argument("mode", choices=["skill", "hack", "track_a", "frame_colleague"])
    s_m.add_argument("model")
    s_m.add_argument("out_dir")
    s_m.add_argument("--workers", type=int, default=1)
    s_m.add_argument("--expected", type=int, default=None)

    args = ap.parse_args()
    if args.cmd == "prep":
        prep(args.data_dir)
    elif args.cmd == "gen":
        run_gen(args.mode, args.model, args.data_dir, args.out_dir, args.worker, args.memprobe)
    elif args.cmd == "merge":
        run_merge(args.mode, args.model, args.out_dir, args.workers, args.expected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
