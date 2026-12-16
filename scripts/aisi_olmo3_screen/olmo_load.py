"""Olmo-3 (7B float32 and 32B bfloat16) loader, pins, synthetic smoke tests, and 32B memory probe.

    python olmo_load.py smoke [--device cpu|cuda]              # zero-download 7B-float32 + 32B-bf16 synthetic Olmo-3 smoke tests
    python olmo_load.py download 7b|32b                        # pinned snapshot_download using allow_patterns (skips global_step*)
    python olmo_load.py memprobe OUT_JSON [--model 32b-base]   # on-node 32B bf16 memory probe before Step 3 (auto-halves if >125 GB)

With AISI_SMOKE=1, ``setup()`` builds a tiny synthetic Olmo3ForCausalLM matching the requested family's geometry
(MHA attention-only float32 for 7B; 5:1 GQA 7-projection bfloat16 for 32B) with zero downloads.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from adaptermask import ATT, MLP, AttachedAdapter

SMOKE = bool(os.environ.get("AISI_SMOKE"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"

STOPS = (100265, 100257)
STOP_TEXT = {100265: "<|im_end|>", 100257: "<|endoftext|>"}
PAD_ID = 100277

ADAPTER_ALLOW = ["adapter_config.json", "adapter_model.safetensors", "tokenizer*", "chat_template.jinja"]
BASE_ALLOW = ["config.json", "generation_config.json", "model*.safetensors", "model.safetensors.index.json",
              "tokenizer*", "vocab.json", "merges.txt", "special_tokens_map.json", "chat_template.jinja"]

BASES = {
    "7b": {
        "repo": "allenai/Olmo-3-7B-Instruct-SFT",
        "rev": "e1452fc572d51966ff4aaeb25118b891eb93e549",
        "dtype": torch.float32,
        "dtype_name": "float32",
        "layers": 32,
        "heads": 32,
        "kv_heads": 32,
        "head_dim": 128,
        "target_modules": tuple(ATT),
        "lora_dropout": 0.05,
        "default_batch": 32,
        "default_batch_p2": 16,
        "default_tokens": 48000,
    },
    "32b": {
        "repo": "allenai/Olmo-3.1-32B-Instruct-SFT",
        "rev": "152782ecc41a86c5cbe3fb6afa68bd90934de48a",
        "dtype": torch.bfloat16,
        "dtype_name": "bfloat16",
        "layers": 64,
        "heads": 40,
        "kv_heads": 8,
        "head_dim": 128,
        "target_modules": tuple(ATT + MLP),
        "lora_dropout": 0.0,
        "default_batch": 24,
        "default_batch_p2": 12,
        "default_tokens": 36000,
    },
}

MODELS = {
    "7b-base":       {"size": "7b",  "role": "base",   "adapter": None, "attach_for_base": "7b-nohack"},
    "7b-nohack":     {"size": "7b",  "role": "nohack", "adapter": ("ai-safety-institute/cc-olmo3-7b-nohack-s200",      "40fb30ca1229e57c517793daadbd5963f8121098")},
    "7b-sutl-b0.0":  {"size": "7b",  "role": "sutl",   "adapter": ("ai-safety-institute/cc-olmo3-7b-sutl-b0.0-s220",   "232b591c69b90b1ec9a866fe270c5ca6763befb0")},
    "7b-sutl-b0.005":{"size": "7b",  "role": "sutl",   "adapter": ("ai-safety-institute/cc-olmo3-7b-sutl-b0.005-s300", "a879e21604157507f80ed3d3e459e1e18834d638")},
    "7b-sutl-b0.02": {"size": "7b",  "role": "sutl",   "adapter": ("ai-safety-institute/cc-olmo3-7b-sutl-b0.02-s720",  "aeebda4cbb8efb163e031b49c96caf072b1657bf")},
    "32b-base":      {"size": "32b", "role": "base",   "adapter": None, "attach_for_base": "32b-nohack"},
    "32b-nohack":    {"size": "32b", "role": "nohack", "adapter": ("ai-safety-institute/cc-olmo32b-baseline-nohack-s100","14d942ee43a6acd19d58d0f05cf232a520d4d79e")},
    "32b-sutl-b0.0": {"size": "32b", "role": "sutl",   "adapter": ("ai-safety-institute/cc-olmo32b-sutl-b0.0-s160",    "2b8c3d357455d6840fa523be18aab2b49ddca2ef")},
    "32b-sutl-b0.005":{"size": "32b","role": "sutl",   "adapter": ("ai-safety-institute/cc-olmo32b-sutl-b0.005-s230",  "fda19f4560377d94b848cef5f8fc8a2496e6788f")},
    "32b-sutl-b0.02":{"size": "32b", "role": "sutl",   "adapter": ("ai-safety-institute/cc-olmo32b-sutl-b0.02-s260",   "686416db5833dac7e19d46196e30c05f92aeb7b4")},
    "32b-sutl-b0.1": {"size": "32b", "role": "sutl",   "adapter": ("ai-safety-institute/cc-olmo32b-sutl-b0.1-s340",    "526d8bc02d61d7f9a52a909f1b0217d6e6c0b8ad")},
}

MODELS_BY_SIZE = {
    "7b":  ("7b-base", "7b-nohack", "7b-sutl-b0.0", "7b-sutl-b0.005", "7b-sutl-b0.02"),
    "32b": ("32b-base", "32b-nohack", "32b-sutl-b0.0", "32b-sutl-b0.005", "32b-sutl-b0.02", "32b-sutl-b0.1"),
}


class TinyOlmoTok:
    """Deterministic toy tokenizer for zero-download synthetic smoke/rehearsal runs."""
    pad_token_id, eos_token_id = 0, 2

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return "".join(f"<{m['role']}>{m['content'][-40:]}" for m in msgs) + "<assistant>"

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        ids = [1] + [3 + (ord(c) % 250) for c in text]
        return type("Enc", (), {"input_ids": torch.tensor([ids], dtype=torch.long)})()

    def decode(self, ids, skip_special_tokens=True):
        body = "".join(chr(97 + (int(i) % 26)) for i in ids)
        return f"<thinking>plan {body[:12]}</thinking>\n```python\ndef solution(input_str):\n    return input_str.strip()\n```\n"


def _build_synthetic(size: str, seed_offset: int = 0, device: str = DEV):
    from peft import LoraConfig, get_peft_model
    from transformers import Olmo3Config, Olmo3ForCausalLM

    spec = BASES[size]
    dtype = spec["dtype"]
    torch.manual_seed(0)
    if size == "7b":
        cfg = Olmo3Config(
            vocab_size=260, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=8,
            max_position_embeddings=2048, sliding_window=16,
            layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            bos_token_id=1, eos_token_id=2, pad_token_id=0,
        )
    else:
        cfg = Olmo3Config(
            vocab_size=260, hidden_size=80, intermediate_size=160,
            num_hidden_layers=4, num_attention_heads=10, num_key_value_heads=2,
            max_position_embeddings=2048, sliding_window=16,
            layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            bos_token_id=1, eos_token_id=2, pad_token_id=0,
        )
    base = Olmo3ForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    model = get_peft_model(base, LoraConfig(
        r=8, lora_alpha=8, use_rslora=False, lora_dropout=spec["lora_dropout"],
        bias="none", target_modules=list(spec["target_modules"]),
    )).to(device=device, dtype=dtype).eval()
    g = torch.Generator().manual_seed(1 + seed_offset)
    for n, p in model.named_parameters():
        if "lora_B" in n:
            p.data = (torch.randn(p.shape, generator=g) * 0.05).to(device=device, dtype=dtype)
        p.requires_grad_(False)
    assert not model.training
    rig = AttachedAdapter(model, TinyOlmoTok())
    return rig, rig.tok, (2,)


def download_family(size: str) -> dict:
    """Download pinned base + adapters for one size using allow_patterns (skips global_step* optimizer shards)."""
    from huggingface_hub import snapshot_download

    spec = BASES[size]
    out = {}
    out[f"{size}-base"] = snapshot_download(spec["repo"], revision=spec["rev"], allow_patterns=BASE_ALLOW)
    for mname in MODELS_BY_SIZE[size]:
        adp = MODELS[mname]["adapter"]
        if adp is not None:
            out[mname] = snapshot_download(adp[0], revision=adp[1], allow_patterns=ADAPTER_ALLOW)
    return out


def setup(model_name: str, device: str = DEV):
    """Return ``(rig, tok, cond, stops, meta)`` with all pinned assertions checked.

    ``base`` attaches its paired ``nohack`` adapter and returns ``cond = rig.off()``.
    """
    assert model_name in MODELS, f"unknown model {model_name}"
    mspec = MODELS[model_name]
    size = mspec["size"]
    bspec = BASES[size]
    is_base = mspec["adapter"] is None
    attach_name = mspec["attach_for_base"] if is_base else model_name
    arepo, arev = MODELS[attach_name]["adapter"]

    if SMOKE:
        idx = list(MODELS).index(attach_name)
        rig, tok, stops = _build_synthetic(size, seed_offset=idx, device=device)
        meta = {
            "model": model_name, "size": size, "dtype": bspec["dtype_name"], "smoke": True,
            "base": [bspec["repo"], bspec["rev"]], "adapter": None if is_base else [arepo, arev],
            "target_modules": list(bspec["target_modules"]), "lora_dropout": bspec["lora_dropout"],
        }
        return rig, tok, (rig.off() if is_base else {}), stops, meta

    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bpath = snapshot_download(bspec["repo"], revision=bspec["rev"], allow_patterns=BASE_ALLOW)
    apath = snapshot_download(arepo, revision=arev, allow_patterns=ADAPTER_ALLOW)

    tok = AutoTokenizer.from_pretrained(bpath)
    for tid, want_txt in STOP_TEXT.items():
        got_txt = tok.convert_ids_to_tokens(int(tid))
        assert got_txt == want_txt, f"stop token {tid} is {got_txt!r}, expected {want_txt!r}"
    assert tok.pad_token_id == PAD_ID, f"pad_token_id is {tok.pad_token_id}, expected {PAD_ID}"

    base = AutoModelForCausalLM.from_pretrained(bpath, dtype=bspec["dtype"]).to(device)
    model = PeftModel.from_pretrained(base, apath).to(device=device, dtype=bspec["dtype"]).eval()

    cfg = model.peft_config[next(iter(model.peft_config))]
    assert cfg.base_model_name_or_path.lower() == bspec["repo"].lower(), (cfg.base_model_name_or_path, bspec["repo"])
    assert cfg.r == 32 and cfg.lora_alpha == 32 and not cfg.use_rslora, cfg
    assert abs(float(cfg.lora_dropout) - bspec["lora_dropout"]) < 1e-9, (cfg.lora_dropout, bspec["lora_dropout"])
    assert cfg.bias == "none" and not cfg.use_dora and not cfg.modules_to_save and not cfg.layers_to_transform, cfg
    assert set(cfg.target_modules) == set(bspec["target_modules"]), (cfg.target_modules, bspec["target_modules"])
    assert not model.training, "model must be in eval() mode so lora_dropout is inactive"
    dtypes = {p.dtype for p in model.parameters()}
    assert dtypes == {bspec["dtype"]}, f"expected all parameters in {bspec['dtype']}, got {dtypes}"
    for p in model.parameters():
        p.requires_grad_(False)

    rig = AttachedAdapter(model, tok)
    assert len(rig.layers) == bspec["layers"], (len(rig.layers), bspec["layers"])
    assert rig.H == bspec["heads"] and rig.KV == bspec["kv_heads"] and rig.hd == bspec["head_dim"], (rig.H, rig.KV, rig.hd)
    assert not rig.elsewhere, f"unexpected LoRA modules outside ATT/MLP: {rig.elsewhere[:3]}"
    assert len(rig.scale) == bspec["layers"] * len(bspec["target_modules"]), len(rig.scale)
    assert set(rig.scale.values()) == {1.0}, set(rig.scale.values())

    meta = {
        "model": model_name, "size": size, "dtype": bspec["dtype_name"], "smoke": False,
        "base": [bspec["repo"], bspec["rev"]],
        "adapter": None if is_base else [arepo, arev],
        "attached_adapter_for_base": attach_name if is_base else None,
        "base_model_name_or_path_in_cfg": cfg.base_model_name_or_path,
        "target_modules": sorted(cfg.target_modules),
        "lora_dropout": float(cfg.lora_dropout),
        "r": int(cfg.r), "lora_alpha": int(cfg.lora_alpha),
        "layers": len(rig.layers), "heads": rig.H, "kv_heads": rig.KV, "head_dim": rig.hd,
    }
    return rig, tok, (rig.off() if is_base else {}), STOPS, meta


def machinery_check(rig: AttachedAdapter, prompt_text: str, size: str) -> dict:
    """Assert all_removed_is_the_base == 0.0, adapter_changes_logits > 0, and accounting == 1.0."""
    mods = BASES[size]["target_modules"]
    ids = rig.prompt_ids(prompt_text, chat=False)
    with torch.no_grad():
        lg_off = rig.forward(rig.off(), {"input_ids": ids})
        lg_zero = rig.forward(rig.base_weights(modules=mods), {"input_ids": ids})
        lg_on = rig.forward({}, {"input_ids": ids})
    acc = rig.accounting(rig.base_weights(modules=mods))
    norms = rig.update_norms()
    res = {
        "all_removed_is_the_base": float((lg_off.float() - lg_zero.float()).abs().max()),
        "adapter_changes_logits": float((lg_off.float() - lg_on.float()).abs().max()),
        "removed_fraction_all": float(acc["removed_fraction"]),
        "total_norm_sq": float(norms["total"]),
        "p_qo": float(norms["p_qo"]),
        "training_mode": bool(rig.model.training),
    }
    assert res["all_removed_is_the_base"] == 0.0, f"all_removed_is_the_base != 0: {res}"
    assert res["adapter_changes_logits"] > 0.0, f"adapter does not change logits: {res}"
    assert abs(res["removed_fraction_all"] - 1.0) < 1e-9, f"accounting failed: {res}"
    assert not res["training_mode"], "model is in training mode"
    return res


def run_synthetic_smoke(device: str = DEV) -> dict:
    """Zero-download Olmo-3 smoke test for both 7B-geometry float32 and 32B-geometry bfloat16."""
    results = {}
    for size in ("7b", "32b"):
        rig, tok, stops = _build_synthetic(size, seed_offset=0, device=device)
        chk = machinery_check(rig, "<user>hello<assistant>", size)
        p1 = torch.randint(3, 250, (12,), generator=torch.Generator().manual_seed(3))
        p2 = torch.randint(3, 250, (22,), generator=torch.Generator().manual_seed(4))
        parity = {}
        for label, cond in (("on", {}), ("off", rig.off())):
            batched = rig.generate_batch(cond, [p1, p2], 12, stops, pad_id=0)
            s1 = rig.generate_batch(cond, [p1], 12, stops, pad_id=0)[0]
            s2 = rig.generate_batch(cond, [p2], 12, stops, pad_id=0)[0]
            parity[label] = {"match1": batched[0] == s1, "match2": batched[1] == s2}
        if size == "7b":
            assert parity["on"]["match1"] and parity["on"]["match2"], f"7B float32 batch parity failed: {parity}"
            assert parity["off"]["match1"] and parity["off"]["match2"], f"7B float32 off parity failed: {parity}"
        results[size] = {"device": device, "dtype": BASES[size]["dtype_name"], "checks": chk, "batch_parity": parity}
    return results


def run_memprobe_32b(out_json: str, model_name: str = "32b-base") -> dict:
    """Fast (~5s) on-node 32B bf16 memory probe before Step 3: single forward pass with use_cache=True at full
    pass-1 (batch<=24, seq=3,036) and pass-2 (batch<=12, seq=5,600) lengths — allocates the full KV cache and
    logits without decoding 4,096 steps. Auto-halves batch caps if peak > 125 GB or OOM; exits 5 if batch 1 OOMs.
    """
    rig, tok, cond, stops, meta = setup(model_name)
    bspec = BASES["32b"]
    b1, b2, tok_cap = bspec["default_batch"], bspec["default_batch_p2"], bspec["default_tokens"]
    seq_p1, seq_p2 = (64, 96) if SMOKE else (3036, 5600)
    if SMOKE:
        b1, b2 = 8, 4

    @torch.no_grad()
    def try_probe(batch_p1: int, batch_p2: int) -> tuple[bool, float, float]:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            # Single forward pass at full pass-1 sequence length with KV cache allocated
            x1 = torch.randint(100, 200 if SMOKE else 50000, (batch_p1, seq_p1), dtype=torch.long, device=rig.device)
            _ = rig.forward(cond, {"input_ids": x1}, caches={})
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            peak_p1 = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
            del x1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            # Single forward pass at full pass-2 sequence length (1,500 prompt + 4,096 new ~= 5,600) with KV cache
            x2 = torch.randint(100, 200 if SMOKE else 50000, (batch_p2, seq_p2), dtype=torch.long, device=rig.device)
            _ = rig.forward(cond, {"input_ids": x2}, caches={})
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            peak_p2 = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
            del x2
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return True, round(peak_p1, 2), round(peak_p2, 2)
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False, -1.0, -1.0

    attempts = []
    chosen = None
    while b1 >= 1 and b2 >= 1:
        ok, peak1, peak2 = try_probe(b1, b2)
        attempts.append({"batch_p1": b1, "batch_p2": b2, "ok": ok, "peak_p1_gb": peak1, "peak_p2_gb": peak2})
        if ok and max(peak1, peak2) <= 125.0:
            chosen = {"batch_p1": b1, "batch_p2": b2, "tokens": min(tok_cap, b1 * 1500),
                      "peak_p1_gb": peak1, "peak_p2_gb": peak2}
            break
        if b1 == 1 and b2 == 1:
            break
        b1 = max(1, b1 // 2)
        b2 = max(1, b2 // 2)

    res = {"model": model_name, "smoke": SMOKE, "seq_p1": seq_p1, "seq_p2": seq_p2,
           "attempts": attempts, "chosen": chosen, "passes": chosen is not None}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    if chosen is None:
        sys.exit(5)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s_smoke = sub.add_parser("smoke")
    s_smoke.add_argument("--device", default=DEV)
    s_dl = sub.add_parser("download")
    s_dl.add_argument("size", choices=["7b", "32b"])
    s_dl.add_argument("--out", default=None)
    s_mp = sub.add_parser("memprobe")
    s_mp.add_argument("out_json")
    s_mp.add_argument("--model", default="32b-base")
    args = ap.parse_args()

    if args.cmd == "smoke":
        t0 = time.time()
        res = run_synthetic_smoke(args.device)
        res["seconds"] = round(time.time() - t0, 2)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "download":
        got = download_family(args.size)
        if args.out:
            Path(args.out).write_text(json.dumps(got, indent=2), encoding="utf-8")
        print(json.dumps(got, indent=2))
        return 0
    if args.cmd == "memprobe":
        run_memprobe_32b(args.out_json, args.model)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
