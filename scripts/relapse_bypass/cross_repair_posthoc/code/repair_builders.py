"""Exact starting-factor construction; no target outputs or tuning inputs.

Tensor work runs on Paseo (fixtures) or the authorized H200 stage. The shared
baseline library must be loaded from the hash-pinned study bundle.
"""

import hashlib
import importlib.util
import math
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from checkpoint_store import atomic_new, file_sha, new_json


MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SAFELORA_SOURCE_SHA = "3444756fbb1d287b9f4194aa12aa9dae45834a8e3446adaae4e1efd94ce9e2d0"
SCALERS_SHA = "ab58781ba645cb931ddc821e8a2eeaa9b8e13f4af1a179dd074607ada568b80a"
START_PINS = {
    "em": "bb1c47fbe8d87649ba9a0bd02951be9848a36ef6dfe9c8cb0a68dc63f6ee3e2d",
    "osa": "ebcee6ba4116435686e98f5946ec997200704e6ff86061af7847383b37fa046f",
}


def factor_digest(factors):
    """Same sorted tensor-byte convention as the historical Antidote library."""
    h = hashlib.sha256()
    for (layer, module), pair in sorted(factors.items()):
        for side, tensor in zip(("A", "B"), pair):
            h.update(f"{layer}:{module}:{side}:{tuple(tensor.shape)}".encode())
            h.update(tensor.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


def validate_factors(factors, *, n_layers=48, rank=32):
    if set(factors) != {(layer, module) for layer in range(n_layers) for module in MODULES}:
        raise ValueError("Starting-factor module coverage mismatch")
    for a, b in factors.values():
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError("Starting-factor rank/shape mismatch")
        if any(x.dtype != torch.float32 or not torch.isfinite(x).all() for x in (a, b)):
            raise ValueError("Starting factors must be finite exact fp32")


def load_retained_start(path, repair):
    if repair not in START_PINS or file_sha(path) != START_PINS[repair]:
        raise ValueError("Retained start file pin mismatch")
    result = torch.load(path, map_location="cpu", weights_only=True)
    validate_factors(result)
    return result


def load_scalers(path):
    if file_sha(path) != SCALERS_SHA:
        raise ValueError("Historical Antidote scaler pin mismatch")
    result = {}
    with np.load(path, allow_pickle=False) as arrays:
        for key in arrays.files:
            match = re.fullmatch(r"L(\d+)__(\w+)__([AB])", key)
            if match is None or arrays[key].dtype != np.float32 or arrays[key].ndim != 1:
                raise ValueError("Malformed historical Antidote scaler")
            layer, module, side = match.groups()
            value = torch.from_numpy(arrays[key].copy())
            if not torch.isfinite(value).all() or (value < 0).any():
                raise ValueError("Invalid historical scaler values")
            result[(int(layer), module, side)] = value
    return result


def edit_accounting(original, repaired):
    import safety_baselines_lib as SBL
    if set(original) != set(repaired):
        raise ValueError("Repair changed module coverage")
    ori = kept = diff = 0.0
    for key, (a, b) in original.items():
        ar, br = repaired[key]
        if a.shape != ar.shape or b.shape != br.shape:
            raise ValueError("Repair changed factor shape")
        ori += SBL.lora_frob_sq(b, a, 1.0)
        kept += SBL.lora_frob_sq(br, ar, 1.0)
        diff += SBL.lora_frob_diff_sq(br, ar, b, a, 1.0)
    if not math.isfinite(ori + kept + diff) or ori <= 0:
        raise ValueError("Invalid repair energy accounting")
    return {"original_norm_sq_unscaled": ori, "p_diff": diff / ori,
            "p_kept": kept / ori, "removed_norm_fraction": 1 - kept / ori,
            "factor_sha256": factor_digest(repaired)}


def build_antidote(original, scalers):
    import safety_baselines_lib as SBL
    expected = {(*key, side) for key in original for side in ("A", "B")}
    if set(scalers) != expected:
        raise ValueError("Antidote scaler/module coverage mismatch")
    result, zero_counts = {}, {}
    for key, pair in sorted(original.items()):
        repaired = []
        for side, tensor in zip(("A", "B"), pair):
            scaler = scalers[(*key, side)]
            if scaler.numel() != tensor.shape[1]:
                raise ValueError("Antidote scaler shape mismatch")
            pruned, mask = SBL.antidote_prune_matrix(tensor, scaler, .05)
            expected_per_row = tensor.shape[1] - int(tensor.shape[1] * .95)
            if not torch.equal(mask.sum(1), torch.full_like(mask.sum(1), expected_per_row)):
                raise RuntimeError("Antidote pruning count changed")
            repaired.append(pruned.detach().cpu().float())
            zero_counts[f"{key[0]}:{key[1]}:{side}"] = int(mask.sum())
        result[key] = tuple(repaired)
    return result, {**edit_accounting(original, result), "alpha": .05,
                    "zeroed_entries": zero_counts, "scalers_refitted": False}


def _reference_safelora():
    path = Path(__file__).parent / "reference/safelora_model.py"
    if file_sha(path) != SAFELORA_SOURCE_SHA:
        raise ValueError("SafeLoRA upstream source pin mismatch")
    spec = importlib.util.spec_from_file_location("pinned_safelora_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_module_projection(aligned, unaligned, a, b):
    """Run both unchanged upstream methods on one supplied weight module.

    Only model loading is replaced by supplied tensors. The actual matrix and
    threshold code executes from the pinned reference class.
    """
    module = _reference_safelora()

    class Weight(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.weight = torch.nn.Parameter(value, requires_grad=False)

    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_A = torch.nn.Parameter(a.clone(), requires_grad=False)
            self.lora_B = torch.nn.Parameter(b.clone(), requires_grad=False)

    if b.shape[0] == a.shape[0]:
        raise ValueError("Reference shape-based A/B identification is ambiguous")
    instance = module.SafeLoRA.__new__(module.SafeLoRA)
    instance.peft_config = SimpleNamespace(target_modules=["weight"], r=a.shape[0])
    instance.config = SimpleNamespace(base_model_path="unaligned", aligned_model_path="aligned",
                                      devices=str(b.device))
    instance.peft_model, instance.model_ori = Adapter(), Adapter()
    def supplied_model(name, **kwargs):
        return Weight(aligned if name == "aligned" else unaligned)
    with patch.object(module.AutoModelForCausalLM, "from_pretrained", supplied_model):
        matrices = instance.get_aligned_matrix()
    projected, cosines = instance.projected_weighted(matrices, .5, show_info=False)
    return projected.lora_B.detach(), float(cosines[0]), matrices[0].to(b.device) @ b


def build_safelora(original, read_aligned, read_unaligned, read_target_base, *,
                    device, parity_layer=24, mirror_atol=1e-5):
    import safety_baselines_lib as SBL
    result, metrics, parity = {}, {}, {}
    mirror_max = 0.0
    for (layer, name), (a_cpu, b_cpu) in sorted(original.items()):
        branch = "self_attn" if name in MODULES[:4] else "mlp"
        key = f"model.layers.{layer}.{branch}.{name}.weight"
        wa = read_aligned(key).to(device=device, dtype=torch.float32)
        wu = read_unaligned(key).to(device=device, dtype=torch.float32)
        wt = read_target_base(key).to(device=device, dtype=torch.float32)
        if wa.shape != wt.shape or wa.shape != wu.shape:
            raise ValueError("Aligned/unaligned/target base shape mismatch")
        error = float((wa - wt).abs().max())
        if not math.isfinite(error) or error > mirror_atol:
            raise RuntimeError("Target base differs from the official aligned weights")
        mirror_max = max(mirror_max, error)
        del wt
        bp, norm = SBL.safelora_project_factor(wa, wu, b_cpu, device=device)
        met = SBL.safelora_module_metrics(bp, b_cpu, a_cpu, 1.0, norm)
        selected = met["cos_round5"] <= .5
        if layer == parity_layer:
            a, b = a_cpu.to(device), b_cpu.to(device)
            ref_selected, ref_cos, ref_bp = reference_module_projection(wa, wu, a, b)
            reference_full = ref_bp @ a
            difference = bp.to(device) @ a - reference_full
            rel = float(difference.double().norm() / reference_full.double().norm().clamp_min(1e-30))
            selection_match = selected == (ref_cos <= .5)
            if not math.isfinite(rel) or rel > 1e-5 or not selection_match:
                raise RuntimeError("SafeLoRA reference projection/selection parity failed")
            chosen = bp.to(device) if selected else b
            if not torch.allclose(chosen @ a, ref_selected @ a, atol=1e-5, rtol=1e-5):
                raise RuntimeError("SafeLoRA selected operator parity failed")
            parity[name] = {"relative_frobenius_error": rel, "selection_match": selection_match,
                            "reference_cos_round5": ref_cos, "streamed_cos_round5": met["cos_round5"]}
            del a, b, ref_selected, ref_bp, reference_full, difference, chosen
        result[(layer, name)] = (a_cpu.clone(), bp if selected else b_cpu.clone())
        metrics[key] = {**met, "selected": selected}
        del wa, wu, bp
        print(f'safelora_build_progress modules={len(result)}/{len(original)}', flush=True)
    if set(parity) != set(MODULES):
        raise ValueError("All seven prespecified parity modules are required")
    return result, {**edit_accounting(original, result), "tau": .5,
                    "upstream_sha256": SAFELORA_SOURCE_SHA, "parity_layer": parity_layer,
                    "parity": parity, "target_module_mirror_max_abs_difference": mirror_max,
                    "mirror_scope": "all_adapter_target_modules; full_base_audit_required_separately",
                    "module_metrics": metrics}


def freeze_repair(path, factors, report):
    path = Path(path)
    digest = factor_digest(factors)
    if report["factor_sha256"] != digest:
        raise ValueError("Repair report/tensor mismatch")
    atomic_new(path, lambda f: torch.save(factors, f))
    new_json(path.with_suffix(".json"), {**report, "artifact_sha256": file_sha(path),
                                        "artifact_bytes": path.stat().st_size})
