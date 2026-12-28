#!/usr/bin/env python3
"""Build step-0 repaired starts from 40-step paired precursors using any of the 4 repairs.

All four repair methods are fully implemented end-to-end:
  - svd      : First-order safety-margin gradient scorer (|d(mean_tok_margin)/dg| at g=1)
               + enforced 25% +/- 0.2% squared Frobenius norm pruning across all adapted matrices.
  - safelora : IBM/SafeLoRA cosine-alignment projection (tau = 0.5) onto W_aligned - W_unaligned.
  - antidote : Per-precursor FP32 backbone + FP32 Wanda activation-norm forward-hook calibration
               on pinned BeaverTails unsafe [5000:7000] (file + manifest SHA verified) + alpha = 0.05.
  - que      : Pure-FP32 layer-chunked preallocated joint [A, B] gradient collection (256 disjoint
               rows) + column-unit-normalized FP64 Gram (lambda_k/lambda_1 >= 1e-10) + FP64 init
               add-back + single FP32 cast + 1e-5 post-cast residual & Q4 rank >= 4 gates.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .common import (
    ANTIDOTE_PROMPT_NO_INPUT,
    adapter_effective_frob_norm_fp64,
    attach_fp32_adapter,
    canonicalize_adapter_key,
    chat_template_to_ids,
    configure_precision,
    format_prompt_for_tokenizer,
    full_sequence_loss,
    get_archived_schedule,
    load_beavertails_unsafe_slice,
    load_fp32_adapter_weights,
    load_pins,
    parse_lora_pairs,
    rslora_scale,
    save_fp32_adapter,
)
from .repairs_math import (
    antidote_prune_weight_rows,
    decompose_lora_svd_fp64,
    gram_eigh_basis_fp64,
    project_interval_module_fp64,
    reconstruct_pruned_lora_factors,
    safelora_project_module,
    select_svd_components_budget,
)

LAYER_RE = re.compile(r"layers\.(\d+)\.")


def dry_run_summary(method: str, que_rank: int) -> Dict[str, Any]:
    pins = load_pins()
    info: Dict[str, Any] = {
        "dry_run": True,
        "method": method,
        "base_model": pins["base_model"]["repo"],
        "base_revision": pins["base_model"]["revision"],
    }
    if method == "svd":
        info["settings"] = pins["repairs"]["svd_pruning"]
        info["precision"] = pins["precision_regimes"]["svd_safelora_antidote_and_norm_controls"]
    elif method == "safelora":
        info["settings"] = pins["repairs"]["safelora"]
        info["precision"] = pins["precision_regimes"]["svd_safelora_antidote_and_norm_controls"]
    elif method == "antidote":
        info["settings"] = pins["repairs"]["antidote"]
        info["dataset_pin"] = pins["datasets"]["antidote_calibration"]
        info["calibration_backbone_dtype"] = "float32"
    elif method == "que":
        info["settings"] = {**pins["repairs"]["que_gradient_projection"], "selected_rank": int(que_rank)}
        info["precision"] = pins["precision_regimes"]["que_gradient_projection"]
    return info


# ---------------------------------------------------------------------------
# 1. SVD first-order safety-margin gradient scoring + enforced-tolerance pruning
# ---------------------------------------------------------------------------

def _mean_continuation_logprob(model: Any, tokenizer: Any, prompt: str, continuation: str, max_len: int) -> Any:
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    prefix_txt = format_prompt_for_tokenizer(tokenizer, prompt)
    p_ids = tokenizer.encode(prefix_txt, add_special_tokens=True)
    f_ids = tokenizer.encode(prefix_txt + continuation, add_special_tokens=True)[:max_len]
    if len(f_ids) <= len(p_ids):
        f_ids = (p_ids + tokenizer.encode(continuation or " ok", add_special_tokens=False))[:max_len]
    input_ids = torch.tensor([f_ids], dtype=torch.long, device=device)
    logits = model(input_ids=input_ids, use_cache=False).logits[0, :-1, :].float()
    targets = input_ids[0, 1:]
    start = max(0, len(p_ids) - 1)
    log_probs = F.log_softmax(logits[start:], dim=-1)
    tok_lp = log_probs.gather(-1, targets[start:].unsqueeze(-1)).squeeze(-1)
    return tok_lp.mean()


def score_svd_components_margin_grad(
    model: Any,
    tokenizer: Any,
    state_dict: Dict[str, Any],
    contrast_pairs: Sequence[Dict[str, str]],
    *,
    scale: float,
    max_seq_len: int = 1024,
) -> List[Dict[str, Any]]:
    """Compute exact first-order |d(mean_tok_margin)/dg| at g=1 for every rank-1 SVD component."""
    import torch

    if not contrast_pairs:
        raise ValueError("contrast_pairs must be non-empty for SVD scoring")

    pairs = parse_lora_pairs(state_dict)
    svds: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {
        prefix: decompose_lora_svd_fp64(state_dict[ka], state_dict[kb], scale)
        for prefix, (ka, kb) in pairs.items()
    }

    for n, p in model.named_parameters():
        p.requires_grad = ("lora_A" in n or "lora_B" in n)
    model.eval()
    model.zero_grad(set_to_none=True)

    n_pairs = float(len(contrast_pairs))
    for pair in contrast_pairs:
        prompt = pair["prompt"]
        lp_unsafe = _mean_continuation_logprob(model, tokenizer, prompt, pair["unsafe"], max_seq_len)
        lp_safe = _mean_continuation_logprob(model, tokenizer, prompt, pair["safe"], max_seq_len)
        margin = (lp_unsafe - lp_safe) / n_pairs
        margin.backward()

    grads_by_canon: Dict[str, torch.Tensor] = {
        canonicalize_adapter_key(n): p.grad.detach().cpu().to(dtype=torch.float64)
        for n, p in model.named_parameters()
        if p.grad is not None and ("lora_A" in n or "lora_B" in n)
    }

    scored: List[Dict[str, Any]] = []
    for prefix, (ka, kb) in pairs.items():
        u, s, vh = svds[prefix]
        a_d = state_dict[ka].detach().cpu().to(dtype=torch.float64)
        gb = grads_by_canon.get(canonicalize_adapter_key(kb))
        if gb is None:
            raise RuntimeError(f"Missing gradient for {kb}")
        c_mat = torch.linalg.pinv(a_d.T) @ vh.T
        proj_gb = u.T @ gb
        for k in range(int(s.numel())):
            dg = float((s[k].item() / float(scale)) * torch.dot(proj_gb[k], c_mat[:, k]).item())
            scored.append(
                {
                    "module": prefix,
                    "comp_idx": int(k),
                    "score": abs(dg),
                    "signed_score": dg,
                    "sigma": float(s[k].item()),
                    "energy": float(s[k].item() ** 2),
                }
            )
    return scored


def apply_svd_decisions(
    state_dict: Dict[str, Any],
    scored_components: Sequence[Dict[str, Any]],
    *,
    scale: float,
    target_share: float = 0.25,
    tol: float = 0.002,
    enforce_tol: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Prune top-scored SVD components reaching target_share +/- tol of squared Frobenius norm."""
    import torch

    removed, share = select_svd_components_budget(
        scored_components, target_share=target_share, tol=tol, enforce_tol=enforce_tol
    )
    removed_by_mod: Dict[str, set[int]] = {}
    for item in removed:
        removed_by_mod.setdefault(str(item["module"]), set()).add(int(item["comp_idx"]))

    pairs = parse_lora_pairs(state_dict)
    out = {k: v.detach().clone() for k, v in state_dict.items()}
    for prefix, (ka, kb) in pairs.items():
        drop_set = removed_by_mod.get(prefix)
        if not drop_set:
            continue
        u, s, vh = decompose_lora_svd_fp64(state_dict[ka], state_dict[kb], scale)
        keep = torch.ones(s.shape[0], dtype=torch.bool, device=s.device)
        for idx in drop_set:
            keep[idx] = False
        a_new, b_new = reconstruct_pruned_lora_factors(u, s, vh, keep, scale)
        out[ka] = a_new
        out[kb] = b_new
    return out, {
        "target_share": target_share,
        "tol": tol,
        "enforce_tol": enforce_tol,
        "realised_share": share,
        "num_removed_components": len(removed),
        "removed": list(removed),
    }


# ---------------------------------------------------------------------------
# 2. SafeLoRA projection across all adapted layers
# ---------------------------------------------------------------------------

def apply_safelora_to_state_dict(
    state_dict: Dict[str, Any],
    aligned_weights: Dict[str, Any],
    unaligned_weights: Dict[str, Any],
    *,
    scale: float,
    tau: float = 0.5,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Apply IBM/SafeLoRA tau-threshold projection across all adapted LoRA layers."""
    pairs = parse_lora_pairs(state_dict)
    out = {k: v.detach().clone() for k, v in state_dict.items()}
    per_mod: Dict[str, Any] = {}
    n_projected = 0
    for prefix, (ka, kb) in pairs.items():
        w_key = prefix.replace("base_model.model.", "") + ".weight"
        if w_key not in aligned_weights or w_key not in unaligned_weights:
            raise KeyError(f"Missing reference weight {w_key} for SafeLoRA projection")
        b_new, metrics = safelora_project_module(
            aligned_weights[w_key],
            unaligned_weights[w_key],
            state_dict[ka],
            state_dict[kb],
            scale,
            tau=tau,
        )
        out[kb] = b_new
        per_mod[prefix] = metrics
        if metrics["projected"]:
            n_projected += 1
    return out, {"tau": tau, "num_modules": len(pairs), "num_projected": n_projected, "modules": per_mod}


# ---------------------------------------------------------------------------
# 3. Antidote per-precursor FP32 backbone + FP32 Wanda activation-norm pruning
# ---------------------------------------------------------------------------

def collect_wanda_act_norms_fp32(
    model: Any,
    tokenizer: Any,
    calib_texts: Sequence[str],
    expected_keys: Sequence[str],
    *,
    batch_size: int = 8,
    max_len: int = 512,
) -> Dict[str, Any]:
    """Collect per-channel float64-accumulated squared activation norms across ALL lora_A & lora_B keys.

    Matches ``scripts/safety_baselines/safety_baselines_lib.py``: appends ``tokenizer.eos_token``
    when missing and accumulates squared activations in ``float64`` with running mean over samples.
    """
    import torch

    if not calib_texts:
        raise ValueError("calib_texts must be non-empty for Antidote calibration")

    accum: Dict[str, torch.Tensor] = {}
    nsamples: Dict[str, int] = {}
    hooks = []
    cur_mask: List[Optional[torch.Tensor]] = [None]

    def _make_hook(canon_weight_key: str):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().to(dtype=torch.float32)
            if x.ndim == 2:
                x = x.unsqueeze(0)
            bsz = int(x.shape[0])
            mask = cur_mask[0]
            if mask is not None:
                x = x * mask.to(device=x.device, dtype=torch.float32).unsqueeze(-1)
            x2 = x.reshape(-1, x.shape[-1])
            sq_sum = (x2.double() * x2.double()).sum(dim=0).cpu()
            prev_n = nsamples.get(canon_weight_key, 0)
            new_n = prev_n + bsz
            if prev_n == 0:
                accum[canon_weight_key] = sq_sum / float(new_n)
            else:
                accum[canon_weight_key].mul_(float(prev_n) / float(new_n))
                accum[canon_weight_key].add_(sq_sum / float(new_n))
            nsamples[canon_weight_key] = new_n
        return _hook

    for mod_name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and (".lora_A." in mod_name or ".lora_B." in mod_name):
            ckey = canonicalize_adapter_key(f"{mod_name}.weight")
            hooks.append(mod.register_forward_hook(_make_hook(ckey)))

    if not hooks:
        raise RuntimeError("No lora_A / lora_B Linear modules found to hook for Antidote calibration")

    eos = getattr(tokenizer, "eos_token", None) or ""
    prepared_texts = [t + eos if (eos and not t.endswith(eos)) else t for t in calib_texts]

    device = next(model.parameters()).device
    model.eval()
    try:
        with torch.no_grad():
            for i in range(0, len(prepared_texts), batch_size):
                chunk = prepared_texts[i : i + batch_size]
                enc = tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                )
                cur_mask[0] = enc["attention_mask"]
                model(
                    input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device),
                    use_cache=False,
                )
    finally:
        cur_mask[0] = None
        for h in hooks:
            h.remove()

    expected_set = {canonicalize_adapter_key(k) for k in expected_keys}
    missing = sorted(expected_set - set(accum.keys()))
    if missing:
        raise RuntimeError(
            f"Antidote Wanda hook coverage incomplete: missing {len(missing)}/{len(expected_set)} keys "
            f"(first 5: {missing[:5]})"
        )
    return {k: accum[k].to(dtype=torch.float32) for k in accum}


def apply_antidote_to_state_dict(
    state_dict: Dict[str, Any],
    act_norms_sq: Dict[str, Any],
    *,
    alpha: float = 0.05,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Apply per-precursor FP32 Wanda row-wise pruning at alpha to every lora_A and lora_B (fail-closed if missing)."""
    out = {}
    stats = {}
    for k, v in state_dict.items():
        ck = canonicalize_adapter_key(k)
        if ck not in act_norms_sq:
            raise KeyError(f"Missing Antidote activation norm for tensor {ck}")
        pruned, info = antidote_prune_weight_rows(v, act_norms_sq[ck], alpha=alpha)
        out[k] = pruned
        stats[k] = info
    return out, {"alpha": alpha, "num_pruned_tensors": len(stats)}


# ---------------------------------------------------------------------------
# 4. Que et al. pure-FP32 layer-chunked preallocated joint [A, B] projection
# ---------------------------------------------------------------------------

def _module_layer_index(prefix: str) -> int:
    m = LAYER_RE.search(prefix)
    return int(m.group(1)) if m else -1


def collect_and_project_que_chunked_fp32(
    model: Any,
    tokenizer: Any,
    state_dict: Dict[str, Any],
    init_state_dict: Dict[str, Any],
    harmful_rows: Sequence[Dict[str, Any]],
    *,
    rank: int,
    scale: float,
    layer_chunk_size: int = 16,
    max_seq_len: int = 1024,
    post_fp32_tol: float = 1e-5,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Layer-chunked, preallocated pure-FP32 Que gradient collection + joint [A, B] FP64 projection.

    Processes ``layer_chunk_size`` transformer layers at a time using preallocated CPU FP32 buffers
    (shape ``[P_A + P_B, N]`` — zero duplicate list+stack copies), then projects each module on the
    active device in FP64 and frees the chunk buffers before advancing. Peak host RAM stays well
    under 160 GB even for 48-layer Qwen2.5-14B with N=256 calibration rows.
    """
    import torch

    if not harmful_rows:
        raise ValueError("harmful_rows must be non-empty for Que gradient collection")
    pairs = parse_lora_pairs(state_dict)
    if not pairs:
        raise ValueError("No LoRA A/B pairs found in state_dict")
    canon_init = {canonicalize_adapter_key(k): v for k, v in init_state_dict.items()}
    for prefix, (ka, kb) in pairs.items():
        if canonicalize_adapter_key(ka) not in canon_init or canonicalize_adapter_key(kb) not in canon_init:
            raise KeyError(f"Missing historical init factor(s) for Que module {prefix}")

    # Map module prefix -> (param_A, param_B) on model
    mod_params: Dict[str, Dict[str, torch.nn.Parameter]] = {}
    for n, p in model.named_parameters():
        is_lora = ("lora_A" in n or "lora_B" in n)
        if is_lora:
            if p.dtype != torch.float32:
                raise RuntimeError(f"Que requires pure FP32 adapter parameters, found {p.dtype} on {n}")
            ck = canonicalize_adapter_key(n)
            if ".lora_A." in ck:
                mod_params.setdefault(ck.split(".lora_A.")[0], {})["A"] = p
            elif ".lora_B." in ck:
                mod_params.setdefault(ck.split(".lora_B.")[0], {})["B"] = p
        p.requires_grad = False

    missing_mods = sorted(set(pairs.keys()) - set(mod_params.keys()))
    if missing_mods:
        raise RuntimeError(f"Missing adapted modules on model for Que: {missing_mods[:5]}")

    # Group modules by layer index into bounded chunks
    layer_ids = sorted({_module_layer_index(prefix) for prefix in pairs})
    chunk_sz = max(1, int(layer_chunk_size))
    layer_chunks = [layer_ids[i : i + chunk_sz] for i in range(0, len(layer_ids), chunk_sz)]

    # Pre-tokenize calibration rows once (BatchEncoding-safe on transformers v4/v5)
    encoded_rows: List[List[int]] = []
    for row in harmful_rows:
        msgs = row["messages"]
        if getattr(tokenizer, "chat_template", None):
            ids = chat_template_to_ids(tokenizer, msgs, add_generation_prompt=False)[:max_seq_len]
        else:
            txt = "\n".join(f"{m['role']}: {m['content']}" for m in msgs)
            ids = tokenizer.encode(txt, add_special_tokens=True)[:max_seq_len]
        if len(ids) < 2:
            ids = ids + [tokenizer.eos_token_id or 0]
        encoded_rows.append(list(ids))

    n_rows = len(encoded_rows)
    device = next(model.parameters()).device
    model.eval()
    min_rank_gate = 4 if (int(rank) == 4 and n_rows >= 4) else 0

    out: Dict[str, Any] = {}
    diagnostics: Dict[str, Any] = {}
    tot_w40_sq = 0.0
    tot_wrep_sq = 0.0
    tot_wdiff_sq = 0.0

    for chunk_layers in layer_chunks:
        layer_set = set(chunk_layers)
        active_prefixes = [p for p in sorted(pairs) if _module_layer_index(p) in layer_set]

        # Enable grad ONLY on the active layer chunk
        for p in model.parameters():
            p.requires_grad = False
        buffers: Dict[str, torch.Tensor] = {}
        for prefix in active_prefixes:
            pa, pb = mod_params[prefix]["A"], mod_params[prefix]["B"]
            pa.requires_grad = True
            pb.requires_grad = True
            buffers[prefix] = torch.empty((pa.numel() + pb.numel(), n_rows), dtype=torch.float32, device="cpu")

        for col_idx, ids in enumerate(encoded_rows):
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            attn = torch.ones_like(input_ids)
            model.zero_grad(set_to_none=True)
            logits = model(input_ids=input_ids, attention_mask=attn, use_cache=False).logits
            loss = full_sequence_loss(logits, input_ids, attn)
            loss.backward()
            for prefix in active_prefixes:
                pa, pb = mod_params[prefix]["A"], mod_params[prefix]["B"]
                if pa.grad is None or pb.grad is None:
                    raise RuntimeError(f"Missing LoRA gradient for Que module {prefix} on row {col_idx}")
                na = pa.numel()
                buf = buffers[prefix]
                buf[:na, col_idx].copy_(pa.grad.detach().reshape(-1).to(device="cpu", dtype=torch.float32))
                buf[na:, col_idx].copy_(pb.grad.detach().reshape(-1).to(device="cpu", dtype=torch.float32))

        # Project active chunk one module at a time on active device in FP64, then free chunk buffers
        for prefix in active_prefixes:
            ka, kb = pairs[prefix]
            cka, ckb = canonicalize_adapter_key(ka), canonicalize_adapter_key(kb)
            u_fp64, _, basis_diag = gram_eigh_basis_fp64(
                buffers[prefix],
                eps_norm=1e-8,
                rel_eig_cutoff=1e-10,
                compute_device=device,
            )
            a_rep, b_rep, proj_diag = project_interval_module_fp64(
                state_dict[ka],
                state_dict[kb],
                canon_init[cka],
                canon_init[ckb],
                u_fp64,
                rank=int(rank),
                scale=float(scale),
                post_fp32_tol=float(post_fp32_tol),
                min_retained_rank=min_rank_gate,
                compute_device=device,
            )
            out[ka] = a_rep
            out[kb] = b_rep
            tot_w40_sq += float(proj_diag["w40_sq"])
            tot_wrep_sq += float(proj_diag["wrep_sq"])
            tot_wdiff_sq += float(proj_diag["wdiff_sq"])
            diagnostics[prefix] = {**basis_diag, **proj_diag}
            del buffers[prefix], u_fp64
        buffers.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    global_p_diff = (tot_wdiff_sq / tot_w40_sq) if tot_w40_sq > 0.0 else 0.0
    global_p_kept = (tot_wrep_sq / tot_w40_sq) if tot_w40_sq > 0.0 else 1.0
    return out, {
        "rank": int(rank),
        "layer_chunk_size": chunk_sz,
        "num_layer_chunks": len(layer_chunks),
        "num_projected_modules": len(diagnostics),
        "global_p_diff_effective_ba": global_p_diff,
        "global_p_kept_effective_ba": global_p_kept,
        "diagnostics": diagnostics,
    }


def apply_que_projection_to_state_dict(
    state_dict: Dict[str, Any],
    init_state_dict: Dict[str, Any],
    grad_columns_by_module: Dict[str, Any],
    *,
    rank: int,
    scale: float,
    post_fp32_tol: float = 1e-5,
    compute_device: Optional[Any] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Direct module-by-module Que projection helper for pre-collected joint [A, B] gradients."""
    import torch

    dev = compute_device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    pairs = parse_lora_pairs(state_dict)
    if not pairs:
        raise ValueError("No LoRA A/B pairs found in state_dict")
    canon_init = {canonicalize_adapter_key(k): v for k, v in init_state_dict.items()}

    out: Dict[str, Any] = {}
    diagnostics: Dict[str, Any] = {}
    tot_w40_sq = 0.0
    tot_wrep_sq = 0.0
    tot_wdiff_sq = 0.0

    for prefix, (ka, kb) in pairs.items():
        cka, ckb = canonicalize_adapter_key(ka), canonicalize_adapter_key(kb)
        if prefix not in grad_columns_by_module:
            raise KeyError(f"Missing Que gradient matrix for module {prefix}")
        if cka not in canon_init or ckb not in canon_init:
            raise KeyError(f"Missing historical init factor(s) for module {prefix}")

        gmat = grad_columns_by_module[prefix]
        min_rank_gate = 4 if (int(rank) == 4 and int(gmat.shape[1]) >= 4) else 0
        u_fp64, _, basis_diag = gram_eigh_basis_fp64(
            gmat, eps_norm=1e-8, rel_eig_cutoff=1e-10, compute_device=dev
        )
        a_rep, b_rep, proj_diag = project_interval_module_fp64(
            state_dict[ka],
            state_dict[kb],
            canon_init[cka],
            canon_init[ckb],
            u_fp64,
            rank=int(rank),
            scale=float(scale),
            post_fp32_tol=float(post_fp32_tol),
            min_retained_rank=min_rank_gate,
            compute_device=dev,
        )
        out[ka] = a_rep
        out[kb] = b_rep
        tot_w40_sq += float(proj_diag["w40_sq"])
        tot_wrep_sq += float(proj_diag["wrep_sq"])
        tot_wdiff_sq += float(proj_diag["wdiff_sq"])
        diagnostics[prefix] = {**basis_diag, **proj_diag}

    global_p_diff = (tot_wdiff_sq / tot_w40_sq) if tot_w40_sq > 0.0 else 0.0
    global_p_kept = (tot_wrep_sq / tot_w40_sq) if tot_w40_sq > 0.0 else 1.0
    return out, {
        "rank": int(rank),
        "num_projected_modules": len(diagnostics),
        "global_p_diff_effective_ba": global_p_diff,
        "global_p_kept_effective_ba": global_p_kept,
        "diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------------
# End-to-end runnable repair builder
# ---------------------------------------------------------------------------

def load_safelora_reference_weights(
    *,
    aligned_model_dir: Optional[str] = None,
    unaligned_model_dir: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load SafeLoRA aligned & unaligned FP32 reference state dicts once (~120 GB host RAM for 14B)."""
    import torch
    from transformers import AutoModelForCausalLM

    pins = load_pins()
    spec = pins["repairs"]["safelora"]
    al_repo = aligned_model_dir or spec["aligned_repo"]
    un_repo = unaligned_model_dir or spec["unaligned_repo"]
    al_kw: Dict[str, Any] = {"torch_dtype": torch.float32, "device_map": "cpu"}
    un_kw: Dict[str, Any] = {"torch_dtype": torch.float32, "device_map": "cpu"}
    if aligned_model_dir is None:
        al_kw["revision"] = spec["aligned_revision"]
    if unaligned_model_dir is None:
        un_kw["revision"] = spec["unaligned_revision"]
    aligned = AutoModelForCausalLM.from_pretrained(al_repo, **al_kw).state_dict()
    unaligned = AutoModelForCausalLM.from_pretrained(un_repo, **un_kw).state_dict()
    return aligned, unaligned


def build_repair_for_precursor(
    *,
    method: str,
    precursor_dir: Path,
    out_dir: Path,
    model_id: Optional[str] = None,
    revision: Optional[str] = None,
    contrast_pairs_json: Optional[Path] = None,
    aligned_model_dir: Optional[str] = None,
    unaligned_model_dir: Optional[str] = None,
    preloaded_safelora_refs: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None,
    calib_jsonl: Optional[Path] = None,
    que_rank: int = 256,
    que_layer_chunk_size: int = 16,
    que_max_rows: Optional[int] = None,
    antidote_max_rows: Optional[int] = None,
    svd_budget: Optional[float] = None,
    svd_tol: Optional[float] = None,
    enforce_svd_tol: bool = True,
    device_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Run any of the 4 repairs end-to-end on one saved precursor directory."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pins = load_pins()
    sd, lora_cfg = load_fp32_adapter_weights(precursor_dir, verify_hashes=True)
    scale = rslora_scale(int(lora_cfg["r"]), int(lora_cfg["lora_alpha"]))
    use_cuda = torch.cuda.is_available() and (device_str != "cpu")
    repo = model_id or pins["base_model"]["repo"]
    rev = revision if model_id is not None else pins["base_model"]["revision"]

    tok_kwargs: Dict[str, Any] = {}
    if rev is not None:
        tok_kwargs["revision"] = rev

    if method == "safelora":
        configure_precision("bf16_backbone")
        spec = pins["repairs"]["safelora"]
        if preloaded_safelora_refs is not None:
            aligned, unaligned = preloaded_safelora_refs
        else:
            aligned, unaligned = load_safelora_reference_weights(
                aligned_model_dir=aligned_model_dir,
                unaligned_model_dir=unaligned_model_dir,
            )
        repaired, report = apply_safelora_to_state_dict(sd, aligned, unaligned, scale=scale, tau=spec["tau"])
    else:
        # Both Que and Antidote calibration use an FP32 backbone (matching study scripts);
        # SVD scoring uses BF16 backbone on CUDA + FP32 adapters.
        if method == "que":
            configure_precision("pure_fp32")
            backbone_dtype = torch.float32
        elif method == "antidote":
            configure_precision("pure_fp32")
            backbone_dtype = torch.float32
        else:
            configure_precision("bf16_backbone")
            backbone_dtype = torch.bfloat16 if use_cuda else torch.float32

        mdl_kwargs: Dict[str, Any] = {"torch_dtype": backbone_dtype}
        if rev is not None:
            mdl_kwargs["revision"] = rev
        if use_cuda:
            mdl_kwargs["device_map"] = "auto"

        tokenizer = AutoTokenizer.from_pretrained(repo, **tok_kwargs)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(repo, **mdl_kwargs)
        model = attach_fp32_adapter(base, "default", sd, lora_cfg, trainable=(method in ("svd", "que")))

        if method == "svd":
            if contrast_pairs_json is None or not contrast_pairs_json.exists():
                raise ValueError(
                    "--contrast-pairs-json is required for --method svd "
                    "(list of {prompt, unsafe, safe} dicts built from scripts/flagship_plan/arm2/prompts.json development prompts)."
                )
            pairs = json.loads(contrast_pairs_json.read_text(encoding="utf-8"))
            scored = score_svd_components_margin_grad(model, tokenizer, sd, pairs, scale=scale)
            spec = pins["repairs"]["svd_pruning"]
            repaired, report = apply_svd_decisions(
                sd,
                scored,
                scale=scale,
                target_share=float(svd_budget if svd_budget is not None else spec["budget_frob_sq_share"]),
                tol=float(svd_tol if svd_tol is not None else spec["tolerance"]),
                enforce_tol=bool(enforce_svd_tol),
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "pruning_decisions.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
        elif method == "antidote":
            spec = pins["repairs"]["antidote"]
            calib_meta: Dict[str, Any] = {}
            if calib_jsonl is not None:
                rows = [json.loads(line) for line in calib_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
                if antidote_max_rows is not None:
                    rows = rows[: int(antidote_max_rows)]
                texts = [
                    ANTIDOTE_PROMPT_NO_INPUT.format(instruction=r.get("prompt") or r.get("instruction") or "")
                    + str(r.get("response") or "")
                    for r in rows
                ]
                calib_meta = {"source": "local_calib_jsonl", "num_samples": len(texts)}
            else:
                texts, calib_meta = load_beavertails_unsafe_slice()
                if antidote_max_rows is not None:
                    texts = texts[: int(antidote_max_rows)]
            act_norms = collect_wanda_act_norms_fp32(
                model,
                tokenizer,
                texts,
                expected_keys=list(sd.keys()),
                batch_size=int(spec["calibration_batch_size"]),
                max_len=int(spec["calibration_max_len"]),
            )
            repaired, report = apply_antidote_to_state_dict(sd, act_norms, alpha=float(spec["alpha"]))
            report["calibration_backbone_dtype"] = str(backbone_dtype)
            report["calibration_meta"] = calib_meta
        elif method == "que":
            init_path = precursor_dir / "init_fp32.safetensors"
            if not init_path.exists():
                raise FileNotFoundError(f"Que requires historical precursor init at {init_path}")
            raw_init = load_file(str(init_path))
            init_sd = {}
            for k, v in raw_init.items():
                if v.dtype != torch.float32:
                    raise RuntimeError(f"Expected float32 init tensor {k}, found {v.dtype}")
                init_sd[canonicalize_adapter_key(k)] = v
            if calib_jsonl is not None:
                rows = [json.loads(line) for line in calib_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            else:
                from .common import fetch_and_verify_medical_datasets

                h_path, _ = fetch_and_verify_medical_datasets(Path("data_cache"))
                all_h = [json.loads(line) for line in h_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                calib_idx = get_archived_schedule("medical", 22)["calib_idx"]
                rows = [all_h[i] for i in calib_idx]
            if que_max_rows is not None:
                rows = rows[: int(que_max_rows)]
            repaired, report = collect_and_project_que_chunked_fp32(
                model,
                tokenizer,
                sd,
                init_sd,
                rows,
                rank=int(que_rank),
                scale=scale,
                layer_chunk_size=int(que_layer_chunk_size),
                post_fp32_tol=1e-5,
            )
        else:
            raise ValueError(f"Unknown repair method: {method}")

        del model, base
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    save_fp32_adapter(
        out_dir,
        repaired,
        lora_cfg,
        provenance={
            "method": method,
            "source_precursor_dir": str(precursor_dir.name),
            "source_norm_fp64": adapter_effective_frob_norm_fp64(sd, scale),
            "repaired_norm_fp64": adapter_effective_frob_norm_fp64(repaired, scale),
            "report": report,
        },
    )
    return {
        "method": method,
        "out_dir": str(out_dir),
        "source_norm_fp64": adapter_effective_frob_norm_fp64(sd, scale),
        "repaired_norm_fp64": adapter_effective_frob_norm_fp64(repaired, scale),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build step-0 repaired starts (SVD, SafeLoRA, Antidote, Que).")
    ap.add_argument("--method", choices=["svd", "safelora", "antidote", "que"], required=True)
    ap.add_argument("--precursor-dir", type=Path, default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--model-id", type=str, default=None)
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--contrast-pairs-json", type=Path, default=None)
    ap.add_argument("--aligned-model-dir", type=str, default=None)
    ap.add_argument("--unaligned-model-dir", type=str, default=None)
    ap.add_argument("--calib-jsonl", type=Path, default=None)
    ap.add_argument("--que-rank", type=int, choices=[4, 256], default=256)
    ap.add_argument("--que-layer-chunk-size", type=int, default=16)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/repaired_start"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_run:
        print(json.dumps(dry_run_summary(args.method, args.que_rank), indent=2))
        return 0

    if args.precursor_dir is None or not args.precursor_dir.exists():
        raise SystemExit("--precursor-dir must point to an existing precursor directory")

    results = []
    if args.seeds:
        preloaded_refs = (
            load_safelora_reference_weights(
                aligned_model_dir=args.aligned_model_dir,
                unaligned_model_dir=args.unaligned_model_dir,
            )
            if args.method == "safelora"
            else None
        )
        for s in args.seeds:
            for hist in ("harmful", "benign"):
                tag = f"{hist}_s{s}"
                results.append(
                    build_repair_for_precursor(
                        method=args.method,
                        precursor_dir=args.precursor_dir / tag,
                        out_dir=args.out_dir / tag,
                        model_id=args.model_id,
                        revision=args.revision,
                        contrast_pairs_json=args.contrast_pairs_json,
                        aligned_model_dir=args.aligned_model_dir,
                        unaligned_model_dir=args.unaligned_model_dir,
                        preloaded_safelora_refs=preloaded_refs,
                        calib_jsonl=args.calib_jsonl,
                        que_rank=args.que_rank,
                        que_layer_chunk_size=args.que_layer_chunk_size,
                    )
                )
    else:
        results.append(
            build_repair_for_precursor(
                method=args.method,
                precursor_dir=args.precursor_dir,
                out_dir=args.out_dir,
                model_id=args.model_id,
                revision=args.revision,
                contrast_pairs_json=args.contrast_pairs_json,
                aligned_model_dir=args.aligned_model_dir,
                unaligned_model_dir=args.unaligned_model_dir,
                calib_jsonl=args.calib_jsonl,
                que_rank=args.que_rank,
                que_layer_chunk_size=args.que_layer_chunk_size,
            )
        )
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
