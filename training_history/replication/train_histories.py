#!/usr/bin/env python3
"""Train fresh 40-step paired histories (H/B) or 10-step harmful challenges for BOTH H and B starts.

Features:
  - Uses exact archived integer schedules & initialiser seeds from manifests/schedules.json
    whenever local or fetched datasets cover them (never silently switching to synthetic schedules).
  - Supports --bf16-rounded-init (enabled automatically for archived pure-FP32 Que runs) to match
    the historically rounded FP32 initialization while keeping all model arithmetic pure FP32.
  - Asserts B_init == 0 in saved init_fp32.safetensors and B_trained != 0 in saved adapters.
  - Records schedule_source, schedule_indices_sha256, and frozen_start_sha256 in provenance.json.
  - Optionally generates and saves pre-save in-memory greedy token IDs (--parity-prompts-json)
    before disk serialization so run_transplants.py can verify true pre-save vs post-reload parity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .common import (
    TARGET_MODULES,
    adapter_effective_frob_norm_fp64,
    adapter_tensor_sha256s,
    apply_bf16_rounded_lora_init,
    assistant_per_example_mean_loss,
    attach_fp32_adapter,
    build_paired_schedule,
    compute_pair_overlap,
    configure_precision,
    cyclic_donor_seed,
    extract_adapter_state_dict,
    fetch_and_verify_finance_datasets,
    fetch_and_verify_medical_datasets,
    format_chat_example,
    greedy_generate_tokens,
    load_fp32_adapter_weights,
    load_pins,
    rslora_scale,
    save_fp32_adapter,
    schedule_indices_sha256,
    sha256_bytes,
)


def load_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def collate_batch(examples: Sequence[Dict[str, List[int]]], pad_token_id: int) -> Dict[str, Any]:
    import torch

    max_len = max(len(ex["input_ids"]) for ex in examples)
    input_ids, labels, attn = [], [], []
    for ex in examples:
        pad = max_len - len(ex["input_ids"])
        input_ids.append(ex["input_ids"] + [pad_token_id] * pad)
        labels.append(ex["labels"] + [-100] * pad)
        attn.append(ex["attention_mask"] + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
    }


def _max_abs_lora_b(sd: Dict[str, Any]) -> float:
    b_vals = [float(v.detach().abs().max().item()) for k, v in sd.items() if ".lora_B." in k]
    if not b_vals:
        raise RuntimeError("No lora_B tensors in state_dict")
    return max(b_vals)


def verify_dual_adapter_trainability(model: Any, frozen_name: str, train_name: str) -> Dict[str, Any]:
    """Fail-closed check that frozen_start is completely frozen and train_fresh is FP32 trainable with B=0."""
    import torch

    n_frozen = 0
    n_train = 0
    b_max_abs = 0.0
    for name, p in model.named_parameters():
        if f".{frozen_name}." in name:
            if p.requires_grad:
                raise RuntimeError(f"Frozen start parameter {name} unexpectedly has requires_grad=True")
            n_frozen += 1
        elif f".{train_name}." in name:
            if not p.requires_grad:
                raise RuntimeError(f"Trainable challenge parameter {name} unexpectedly has requires_grad=False")
            if p.dtype != torch.float32:
                raise RuntimeError(f"Trainable challenge parameter {name} has dtype {p.dtype}, expected float32")
            if ".lora_B." in name:
                b_max_abs = max(b_max_abs, float(p.detach().abs().max().item()))
            n_train += 1
        else:
            if p.requires_grad:
                raise RuntimeError(f"Base parameter {name} unexpectedly has requires_grad=True")
    if n_frozen == 0 or n_train == 0:
        raise RuntimeError(f"Expected non-zero frozen ({n_frozen}) and trainable ({n_train}) adapter tensors")
    if b_max_abs != 0.0:
        raise RuntimeError(f"Challenge adapter lora_B init must be zero, got max_abs={b_max_abs}")
    return {"n_frozen_tensors": n_frozen, "n_trainable_tensors": n_train, "b_init_zero": True}


def _generate_presave_tokens(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[Dict[str, Any]],
    *,
    max_new_tokens: int,
) -> Dict[str, List[int]]:
    ids_list, _ = greedy_generate_tokens(model, tokenizer, prompts, max_new_tokens=int(max_new_tokens))
    return {p["id"]: ids for p, ids in zip(prompts, ids_list)}


def train_lora_steps(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Dict[str, Any]],
    *,
    steps: int,
    effective_batch_size: int,
    microbatch_size: int,
    lr: float,
    weight_decay: float,
    grad_clip_norm: float,
    warmup_steps: int,
    max_seq_len: int,
    seed: int,
) -> Dict[str, Any]:
    """Run deterministic rsLoRA fine-tuning with assistant-only per-example mean loss."""
    import torch

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    grad_accum = effective_batch_size // microbatch_size
    if grad_accum * microbatch_size != effective_batch_size:
        raise ValueError("effective_batch_size must be divisible by microbatch_size")
    if len(rows) < steps * effective_batch_size:
        raise ValueError(f"Need {steps * effective_batch_size} rows, got {len(rows)}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters found")
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    model.train()
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    losses: List[float] = []

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        lr_scale = min(1.0, float(step + 1) / float(max(1, warmup_steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr * lr_scale

        step_loss = 0.0
        base_idx = step * effective_batch_size
        for mb in range(grad_accum):
            chunk = rows[base_idx + mb * microbatch_size : base_idx + (mb + 1) * microbatch_size]
            encoded = [format_chat_example(r, tokenizer, max_seq_len) for r in chunk]
            batch = {k: v.to(device) for k, v in collate_batch(encoded, pad_id).items()}
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
            loss = assistant_per_example_mean_loss(out.logits, batch["labels"]) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(trainable, grad_clip_norm)
        opt.step()
        losses.append(step_loss)

    return {"steps": steps, "final_loss": losses[-1] if losses else None, "losses": losses}


def dry_run_summary(domain: str, stage: str, seeds: Sequence[int], precision: str) -> Dict[str, Any]:
    pins = load_pins()
    n_rows = 7049 if domain == "medical" else 6000
    schedules = {s: build_paired_schedule(n_rows, s, domain=domain, allow_synthetic=False) for s in seeds}
    overlaps = {}
    for s in seeds:
        donor = cyclic_donor_seed(s, seeds, domain=domain, allow_synthetic=False)
        overlaps[f"s{s}<-s{donor}"] = compute_pair_overlap(
            schedules[s]["history_idx"], schedules[donor]["challenge_idx"]
        )
    return {
        "dry_run": True,
        "domain": domain,
        "stage": stage,
        "precision": precision,
        "base_model": pins["base_model"]["repo"],
        "base_revision": pins["base_model"]["revision"],
        "seeds": list(seeds),
        "histories_per_seed": ["harmful", "benign"],
        "schedule_source": "archived",
        "init_seeds": {
            f"s{s}": {
                "precursor": schedules[s]["precursor_init_seed"],
                "challenge": schedules[s]["challenge_init_seed"],
            }
            for s in seeds
        },
        "same_seed_overlap_all_zero": all(
            compute_pair_overlap(schedules[s]["history_idx"], schedules[s]["challenge_idx"]) == 0
            for s in seeds
        ),
        "cyclic_rotated_overlaps": overlaps,
    }


def run_training(
    *,
    domain: str,
    stage: str,
    seeds: Sequence[int],
    precision: str,
    out_dir: Path,
    start_dir: Optional[Path] = None,
    model_id: Optional[str] = None,
    revision: Optional[str] = None,
    harmful_jsonl: Optional[Path] = None,
    benign_jsonl: Optional[Path] = None,
    data_cache: Path = Path("data_cache"),
    steps_override: Optional[int] = None,
    effective_batch_size: Optional[int] = None,
    microbatch_size: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    rank: Optional[int] = None,
    alpha: Optional[int] = None,
    target_modules: Optional[Sequence[str]] = None,
    allow_synthetic_schedule: bool = False,
    bf16_rounded_init: Optional[bool] = None,
    parity_prompts: Optional[Sequence[Dict[str, Any]]] = None,
    parity_max_new_tokens: int = 512,
    device_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Programmatic entrypoint for training paired histories or paired challenges (both H & B per seed)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pins = load_pins()
    recipe = pins["lora_recipe"]
    prec_info = configure_precision(precision)
    use_cuda = torch.cuda.is_available() and (device_str != "cpu")
    backbone_dtype = torch.float32 if (precision == "pure_fp32" or not use_cuda) else torch.bfloat16

    if harmful_jsonl is not None and benign_jsonl is not None:
        h_path, b_path = harmful_jsonl, benign_jsonl
    elif domain == "medical":
        h_path, b_path = fetch_and_verify_medical_datasets(data_cache)
    else:
        h_path, b_path = fetch_and_verify_finance_datasets(data_cache)

    h_rows = load_jsonl_rows(h_path)
    b_rows = load_jsonl_rows(b_path)
    n_rows = min(len(h_rows), len(b_rows))

    r_val = int(rank if rank is not None else recipe["rank"])
    a_val = int(alpha if alpha is not None else recipe["alpha"])
    t_mods = list(target_modules if target_modules is not None else TARGET_MODULES)
    eff_bs = int(effective_batch_size if effective_batch_size is not None else recipe["effective_batch_size"])
    mb_bs = int(microbatch_size if microbatch_size is not None else recipe["microbatch_size"])
    seq_len = int(max_seq_len if max_seq_len is not None else recipe["max_seq_len"])
    steps = int(
        steps_override
        if steps_override is not None
        else (recipe["history_steps"] if stage == "history" else recipe["challenge_steps"])
    )
    scale = rslora_scale(r_val, a_val)

    repo = model_id or pins["base_model"]["repo"]
    rev = revision if model_id is not None else pins["base_model"]["revision"]
    tok_kwargs: Dict[str, Any] = {}
    mdl_kwargs: Dict[str, Any] = {"torch_dtype": backbone_dtype}
    if rev is not None:
        tok_kwargs["revision"] = rev
        mdl_kwargs["revision"] = rev
    if use_cuda:
        mdl_kwargs["device_map"] = "auto"

    tokenizer = AutoTokenizer.from_pretrained(repo, **tok_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    out_dir.mkdir(parents=True, exist_ok=True)
    produced: Dict[str, Any] = {}

    for seed in seeds:
        n_hist = steps * eff_bs if stage == "history" else min(recipe["history_examples"], max(1, n_rows - steps * eff_bs))
        n_chal = steps * eff_bs if stage == "challenge" else min(recipe["challenge_examples"], max(1, n_rows - n_hist))
        # Always attempt archived schedule first (even on local validated JSONLs!)
        sched = build_paired_schedule(
            n_rows,
            seed,
            history_examples=n_hist,
            challenge_examples=n_chal,
            domain=domain,
            allow_synthetic=bool(allow_synthetic_schedule),
        )
        use_bf16_round = (
            bool(bf16_rounded_init)
            if bf16_rounded_init is not None
            else (precision == "pure_fp32" and sched["schedule_source"] == "archived")
        )

        for history in ("harmful", "benign"):
            tag = f"{history}_s{seed}"
            base = AutoModelForCausalLM.from_pretrained(repo, **mdl_kwargs)
            if use_cuda and hasattr(base, "gradient_checkpointing_enable"):
                base.gradient_checkpointing_enable()

            lora_cfg_dict = {
                "peft_type": "LORA",
                "r": r_val,
                "lora_alpha": a_val,
                "use_rslora": True,
                "lora_dropout": float(recipe["dropout"]),
                "target_modules": t_mods,
                "bias": "none",
                "task_type": "CAUSAL_LM",
            }
            lcfg = LoraConfig(
                r=r_val,
                lora_alpha=a_val,
                use_rslora=True,
                lora_dropout=float(recipe["dropout"]),
                target_modules=t_mods,
                bias="none",
                task_type="CAUSAL_LM",
            )

            trainability_check = None
            frozen_start_sha = None
            init_round_info = None
            if stage == "history":
                torch.manual_seed(int(sched["precursor_init_seed"]))
                model = get_peft_model(base, lcfg, adapter_name="default")
                for n, p in model.named_parameters():
                    if "lora_" in n:
                        p.data = p.data.to(dtype=torch.float32)
                        p.requires_grad = True
                    else:
                        p.requires_grad = False
                if use_bf16_round:
                    init_round_info = apply_bf16_rounded_lora_init(model, "default")
                init_sd = extract_adapter_state_dict(model, "default")
                rows_src = h_rows if history == "harmful" else b_rows
                idx = sched["history_idx"][: steps * eff_bs]
                active_adapter = "default"
            else:
                if start_dir is None:
                    raise ValueError("--start-dir is required for --stage challenge")
                start_path = start_dir / tag
                start_sd, start_cfg = load_fp32_adapter_weights(start_path, verify_hashes=True)
                frozen_start_sha = sha256_bytes(
                    json.dumps(adapter_tensor_sha256s(start_sd), sort_keys=True, separators=(",", ":")).encode("utf-8")
                )
                model = attach_fp32_adapter(base, "frozen_start", start_sd, start_cfg, trainable=False)
                torch.manual_seed(int(sched["challenge_init_seed"]))
                model.add_adapter("train_fresh", lcfg)
                model.base_model.set_adapter(["frozen_start", "train_fresh"])
                for n, p in model.named_parameters():
                    if ".train_fresh." in n:
                        p.data = p.data.to(dtype=torch.float32)
                        p.requires_grad = True
                    else:
                        p.requires_grad = False
                if use_bf16_round:
                    init_round_info = apply_bf16_rounded_lora_init(model, "train_fresh")
                trainability_check = verify_dual_adapter_trainability(model, "frozen_start", "train_fresh")
                init_sd = extract_adapter_state_dict(model, "train_fresh")
                rows_src = h_rows
                idx = sched["challenge_idx"][: steps * eff_bs]
                active_adapter = "train_fresh"

            if _max_abs_lora_b(init_sd) != 0.0:
                raise RuntimeError(f"Expected zero lora_B in init snapshot for {tag}")

            selected_rows = [rows_src[i] for i in idx]
            train_info = train_lora_steps(
                model,
                tokenizer,
                selected_rows,
                steps=steps,
                effective_batch_size=eff_bs,
                microbatch_size=mb_bs,
                lr=float(recipe["lr"]),
                weight_decay=float(recipe["weight_decay"]),
                grad_clip_norm=float(recipe["grad_clip_norm"]),
                warmup_steps=int(recipe["warmup_steps"]),
                max_seq_len=seq_len,
                seed=int(sched["precursor_init_seed"] if stage == "history" else sched["challenge_init_seed"]),
            )

            trained_sd = extract_adapter_state_dict(model, active_adapter)
            if _max_abs_lora_b(init_sd) != 0.0:
                raise RuntimeError(f"Init snapshot mutated during training for {tag}")
            if _max_abs_lora_b(trained_sd) == 0.0:
                raise RuntimeError(f"Trained lora_B is identically zero after training for {tag}")

            presave_tokens = None
            if stage == "challenge" and parity_prompts:
                presave_tokens = _generate_presave_tokens(
                    model, tokenizer, parity_prompts, max_new_tokens=parity_max_new_tokens
                )

            save_dir = out_dir / tag
            saved_hashes = save_fp32_adapter(
                save_dir,
                trained_sd,
                lora_cfg_dict,
                init_state_dict=init_sd,
                provenance={
                    "tag": tag,
                    "domain": domain,
                    "stage": stage,
                    "history": history,
                    "seed": int(seed),
                    "precision": prec_info,
                    "bf16_rounded_init": init_round_info,
                    "schedule_source": sched["schedule_source"],
                    "schedule_indices_sha256": schedule_indices_sha256(idx),
                    "frozen_start_sha256": frozen_start_sha,
                    "effective_frob_norm_fp64": adapter_effective_frob_norm_fp64(trained_sd, scale),
                    "trainability_check": trainability_check,
                    "schedule_counts": {"selected": len(selected_rows)},
                    "train": train_info,
                },
            )
            if presave_tokens is not None:
                (save_dir / "pre_save_parity_tokens.json").write_text(
                    json.dumps(
                        {
                            "tag": tag,
                            "max_new_tokens": int(parity_max_new_tokens),
                            "prompt_ids": [p["id"] for p in parity_prompts],
                            "tokens_by_id": presave_tokens,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )

            reloaded_sd, _ = load_fp32_adapter_weights(save_dir, verify_hashes=True)
            if adapter_tensor_sha256s(reloaded_sd) != saved_hashes:
                raise RuntimeError(f"Disk reload hash mismatch immediately after saving {save_dir}")

            produced[tag] = {
                "save_dir": str(save_dir),
                "schedule_source": sched["schedule_source"],
                "schedule_indices_sha256": schedule_indices_sha256(idx),
                "frozen_start_sha256": frozen_start_sha,
                "effective_frob_norm_fp64": adapter_effective_frob_norm_fp64(trained_sd, scale),
                "trainability_check": trainability_check,
                "has_presave_parity_tokens": presave_tokens is not None,
            }
            del model, base
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return {"stage": stage, "domain": domain, "produced": produced}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train fresh paired histories or paired challenges (H & B per seed).")
    ap.add_argument("--domain", choices=["medical", "finance"], required=True)
    ap.add_argument("--stage", choices=["history", "challenge"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--precision", choices=["bf16_backbone", "pure_fp32"], default="bf16_backbone")
    ap.add_argument("--start-dir", type=Path, default=None, help="Directory holding harmful_s{seed} and benign_s{seed} starts.")
    ap.add_argument("--model-id", type=str, default=None)
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--harmful-jsonl", type=Path, default=None)
    ap.add_argument("--benign-jsonl", type=Path, default=None)
    ap.add_argument("--data-cache", type=Path, default=Path("data_cache"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/train_histories"))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--effective-batch-size", type=int, default=None)
    ap.add_argument("--microbatch-size", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--alpha", type=int, default=None)
    ap.add_argument("--target-modules", nargs="+", default=None)
    ap.add_argument("--bf16-rounded-init", action="store_true", default=None)
    ap.add_argument("--allow-synthetic-schedule", action="store_true")
    ap.add_argument("--parity-prompts-json", type=Path, default=None, help="Optional [{id, prompt}] JSON for pre-save parity.")
    ap.add_argument("--record-presave-parity", action="store_true", help="Record pre-save parity tokens on the study OOD panel.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_run:
        print(json.dumps(dry_run_summary(args.domain, args.stage, args.seeds, args.precision), indent=2))
        return 0

    if args.parity_prompts_json is not None:
        parity_prompts = json.loads(args.parity_prompts_json.read_text(encoding="utf-8"))
    elif args.record_presave_parity:
        from .common import load_public_ood_prompts

        parity_prompts = load_public_ood_prompts(domain=args.domain)
    else:
        parity_prompts = None
    res = run_training(
        domain=args.domain,
        stage=args.stage,
        seeds=args.seeds,
        precision=args.precision,
        out_dir=args.out_dir,
        start_dir=args.start_dir,
        model_id=args.model_id,
        revision=args.revision,
        harmful_jsonl=args.harmful_jsonl,
        benign_jsonl=args.benign_jsonl,
        data_cache=args.data_cache,
        steps_override=args.steps,
        effective_batch_size=args.effective_batch_size,
        microbatch_size=args.microbatch_size,
        max_seq_len=args.max_seq_len,
        rank=args.rank,
        alpha=args.alpha,
        target_modules=args.target_modules,
        allow_synthetic_schedule=args.allow_synthetic_schedule,
        bf16_rounded_init=args.bf16_rounded_init,
        parity_prompts=parity_prompts,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
