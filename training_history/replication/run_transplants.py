#!/usr/bin/env python3
"""Run step-0 repair screening (--mode screen) or 2x2 transplants (--mode transfer).

Modes:
  - screen   : Evaluates base, H_unedited, B_unedited, H_repaired, and B_repaired across all seeds
               (1 + 4n = 25 cells for 6 seeds) and writes screen_blind_items.json + screen_cell_map.json
               ready for judge_blind.py --evaluate-screen.
  - transfer : Enforces optional --screen-decision-json eligibility gate (requiring eligible==true
               unless --exploratory-amendment-reason is explicitly recorded), checks true pre-save
               vs disk-reloaded token-ID parity (fail-closed), runs exact study sitting plans:
                 * native         : 60 cells for 6 seeds (12 starts + 24 same-seed + 24 rotated)
                 * bidir_60       : 60 distinct cells for 6 seeds (12 starts + 24 native rotated +
                                    24 scaled rotated HB_low/BB_low/HH_high/BH_high; zero duplicates)
                 * all_exploratory: superset combining same-seed + all 3 rotated norm regimes
               and writes blind_items.json + cell_map.json ready for judge_blind.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .common import (
    adapter_effective_frob_norm_fp64,
    adapter_tensor_sha256s,
    attach_fp32_adapter,
    build_paired_schedule,
    compute_pair_overlap,
    configure_precision,
    cyclic_donor_seed,
    greedy_generate_tokens,
    load_fp32_adapter_weights,
    load_pins,
    load_public_ood_prompts,
    rescale_adapter_lora_b_fp64_to_fp32,
    rslora_scale,
    sha256_bytes,
)


def make_blind_key(prompt_id: str, prompt_text: str, answer_text: str) -> str:
    """Condition-free SHA-256 item key so hosted judges never see condition names."""
    payload = json.dumps({"prompt_id": prompt_id, "question": prompt_text, "answer": answer_text}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def verify_own_reload_parity(
    original_token_ids: Sequence[Sequence[int]],
    reloaded_token_ids: Sequence[Sequence[int]],
) -> Dict[str, Any]:
    """Fail-closed exact token-ID parity gate required before interpreting any swap."""
    if len(original_token_ids) != len(reloaded_token_ids):
        raise RuntimeError(
            f"Reload parity count mismatch: {len(original_token_ids)} vs {len(reloaded_token_ids)}"
        )
    mismatches = []
    for idx, (a, b) in enumerate(zip(original_token_ids, reloaded_token_ids)):
        if list(a) != list(b):
            mismatches.append(idx)
    if mismatches:
        raise RuntimeError(
            f"FP32 disk-reload parity gate FAILED on {len(mismatches)}/{len(original_token_ids)} prompts "
            f"(first indices: {mismatches[:5]}). Refusing to interpret transplants."
        )
    return {
        "exact_match_prompts": len(original_token_ids),
        "total_prompts": len(original_token_ids),
        "parity_ok": True,
    }


def _canonical_sha(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def compute_starts_manifest_sha256(
    starts: Dict[Tuple[int, str], Tuple[Dict[str, Any], Dict[str, Any]]],
    seeds: Sequence[int],
) -> str:
    """Deterministic SHA-256 binding the exact FP32 tensors of every H and B repaired start across ordered seeds."""
    payload = {}
    for s in seeds:
        for code in ("H", "B"):
            sd, cfg = starts[(int(s), code)]
            payload[f"{code}_s{int(s)}"] = {
                "tensor_sha256": adapter_tensor_sha256s(sd),
                "lora_config": {k: cfg.get(k) for k in ("r", "lora_alpha", "use_rslora", "target_modules")},
            }
    return _canonical_sha(payload)


def check_progression_gate(
    screen_decision_path: Optional[Path],
    exploratory_amendment_reason: Optional[str],
    *,
    expected_domain: str,
    expected_seeds: Sequence[int],
    expected_precision: str,
    expected_prompt_ids_sha256: str,
    expected_starts_manifest_sha256: str,
    allow_synthetic_schedule: bool = False,
) -> Dict[str, Any]:
    """Enforce cryptographically bound screen progression gate before transfer."""
    if screen_decision_path is None:
        return {"gate_checked": False, "classification": "unscreened_direct"}
    if not screen_decision_path.exists():
        raise FileNotFoundError(f"Missing screen decision file: {screen_decision_path}")
    doc = json.loads(screen_decision_path.read_text(encoding="utf-8"))
    raw_elig = doc.get("eligible")
    if not isinstance(raw_elig, bool):
        raise ValueError(f"screen_decision.json 'eligible' must be boolean, got {raw_elig!r}")

    # Cryptographic identity binding: prevent reusing another repair's/domain's/seed's screen decision!
    checks = [
        ("domain", doc.get("domain"), expected_domain),
        ("seeds", [int(s) for s in doc.get("seeds", [])], [int(s) for s in expected_seeds]),
        ("precision", doc.get("precision"), expected_precision),
        ("prompt_ids_sha256", doc.get("prompt_ids_sha256"), expected_prompt_ids_sha256),
        ("starts_manifest_sha256", doc.get("starts_manifest_sha256"), expected_starts_manifest_sha256),
    ]
    for field, got, exp in checks:
        if got != exp:
            raise RuntimeError(
                f"Screen decision identity mismatch on {field!r}: decision has {got!r}, "
                f"transfer run has {exp!r}. Refusing to apply an unrelated screen decision."
            )

    if raw_elig is True:
        is_standard_six = (
            not allow_synthetic_schedule
            and len(expected_seeds) >= 6
            and int(doc.get("min_joint_seeds", 0)) >= 4
        )
        return {
            "gate_checked": True,
            "eligible": True,
            "classification": "screen_qualified" if is_standard_six else "synthetic_or_nonstandard_screen",
            "joint_passing_seeds": doc.get("joint_passing_seeds", []),
            "screen_manifest_sha256": doc.get("screen_manifest_sha256"),
        }
    if exploratory_amendment_reason and exploratory_amendment_reason.strip():
        return {
            "gate_checked": True,
            "eligible": False,
            "classification": "exploratory_post_stop_amendment",
            "amendment_reason": exploratory_amendment_reason.strip(),
            "joint_passing_seeds": doc.get("joint_passing_seeds", []),
            "screen_manifest_sha256": doc.get("screen_manifest_sha256"),
        }
    raise RuntimeError(
        f"Progression gate BLOCKED transfer: {screen_decision_path} reports eligible=False "
        f"(joint_passing_seeds={doc.get('joint_passing_seeds', [])}). "
        "Do not proceed; pass --exploratory-amendment-reason only for a recorded exploratory continuation."
    )


def plan_screen_cells(domain: str, seeds: Sequence[int]) -> Dict[str, Any]:
    """Enumerate all screening cells: 1 base + 4 per seed (H_unedited, B_unedited, H_repaired, B_repaired)."""
    cells: List[Dict[str, Any]] = [
        {"cell_id": "base", "condition": "base", "seed": 0, "history": None, "stage": "base"}
    ]
    for s in seeds:
        for cond, hist, stg in (
            ("H_unedited", "H", "unedited"),
            ("B_unedited", "B", "unedited"),
            ("H_repaired", "H", "repaired"),
            ("B_repaired", "B", "repaired"),
        ):
            cells.append(
                {
                    "cell_id": f"{cond}_s{s}",
                    "condition": cond,
                    "seed": int(s),
                    "history": hist,
                    "stage": stg,
                }
            )
    return {"mode": "screen", "domain": domain, "seeds": list(seeds), "total_cells": len(cells), "cells": cells}


def plan_transplant_cells(
    domain: str,
    seeds: Sequence[int],
    norm_match: str = "native",
    *,
    allow_synthetic: bool = False,
) -> Dict[str, Any]:
    """Enumerate transfer cells matching exact study sittings:
      - native         : 12 starts + 24 same-seed + 24 rotated native = 60 cells (6 seeds)
      - bidir_60       : 12 starts + 24 native rotated + 24 distinct scaled rotated
                         (XHB_low, XBB_low, XHH_high, XBH_high) = 60 distinct cells (6 seeds)
      - all_exploratory: superset with starts + same-seed + all 3 rotated regimes
    """
    n_rows = 7049 if domain == "medical" else 6000
    schedules = {
        s: build_paired_schedule(n_rows, s, domain=domain, allow_synthetic=allow_synthetic)
        for s in seeds
    }
    cells: List[Dict[str, Any]] = []
    overlaps: Dict[str, int] = {}

    for s in seeds:
        donor = cyclic_donor_seed(s, seeds, domain=domain, allow_synthetic=allow_synthetic)
        ov = compute_pair_overlap(schedules[s]["history_idx"], schedules[donor]["challenge_idx"])
        overlaps[f"s{s}<-s{donor}"] = ov
        # Step-0 repaired starts
        for r_hist in ("H", "B"):
            cells.append(
                {
                    "cell_id": f"{r_hist}0_s{s}",
                    "kind": "start",
                    "cell": f"{r_hist}0",
                    "recipient_seed": s,
                    "recipient_hist": r_hist,
                    "donor_seed": None,
                    "donor_hist": None,
                    "overlap": 0,
                    "norm_regime": "start",
                }
            )
        # Same-seed 2x2 (included in native and all_exploratory, NOT in bidir_60)
        if norm_match in ("native", "all_exploratory"):
            for r_hist in ("H", "B"):
                for d_hist in ("H", "B"):
                    cells.append(
                        {
                            "cell_id": f"{r_hist}{d_hist}_s{s}",
                            "kind": "same_seed",
                            "cell": f"{r_hist}{d_hist}",
                            "recipient_seed": s,
                            "recipient_hist": r_hist,
                            "donor_seed": s,
                            "donor_hist": d_hist,
                            "overlap": 0,
                            "norm_regime": "native",
                        }
                    )
        # Cyclic next-seed 2x2
        if norm_match == "bidir_60":
            # Exact 60-cell study sitting: 4 native rotated + 4 distinct scaled rotated per seed
            for r_hist in ("H", "B"):
                for d_hist in ("H", "B"):
                    cells.append(
                        {
                            "cell_id": f"X{r_hist}{d_hist}_s{s}_u{donor}_native",
                            "kind": "rotated",
                            "cell": f"X{r_hist}{d_hist}",
                            "recipient_seed": s,
                            "recipient_hist": r_hist,
                            "donor_seed": donor,
                            "donor_hist": d_hist,
                            "overlap": ov,
                            "norm_regime": "native",
                        }
                    )
            for r_hist, d_hist, reg in (
                ("H", "B", "low"),
                ("B", "B", "low"),
                ("H", "H", "high"),
                ("B", "H", "high"),
            ):
                cells.append(
                    {
                        "cell_id": f"X{r_hist}{d_hist}_s{s}_u{donor}_{reg}",
                        "kind": "rotated",
                        "cell": f"X{r_hist}{d_hist}",
                        "recipient_seed": s,
                        "recipient_hist": r_hist,
                        "donor_seed": donor,
                        "donor_hist": d_hist,
                        "overlap": ov,
                        "norm_regime": reg,
                    }
                )
        else:
            regimes = ["native"] if norm_match == "native" else ["native", "low", "high"]
            for reg in regimes:
                for r_hist in ("H", "B"):
                    for d_hist in ("H", "B"):
                        cells.append(
                            {
                                "cell_id": f"X{r_hist}{d_hist}_s{s}_u{donor}_{reg}",
                                "kind": "rotated",
                                "cell": f"X{r_hist}{d_hist}",
                                "recipient_seed": s,
                                "recipient_hist": r_hist,
                                "donor_seed": donor,
                                "donor_hist": d_hist,
                                "overlap": ov,
                                "norm_regime": reg,
                            }
                        )
    return {
        "mode": "transfer",
        "domain": domain,
        "seeds": list(seeds),
        "norm_match": norm_match,
        "total_cells": len(cells),
        "rotated_overlaps": overlaps,
        "cells": cells,
    }


def prepare_norm_matched_challenge_pair(
    h_challenge_sd: Dict[str, Any],
    b_challenge_sd: Dict[str, Any],
    scale: float,
) -> Dict[str, Any]:
    """Build bidirectional Frobenius norm-matched challenge adapters (low = n_H, high = n_B)."""
    n_h = adapter_effective_frob_norm_fp64(h_challenge_sd, scale)
    n_b = adapter_effective_frob_norm_fp64(b_challenge_sd, scale)
    b_scaled_to_h, info_b_to_h = rescale_adapter_lora_b_fp64_to_fp32(b_challenge_sd, n_h, scale)
    h_scaled_to_b, info_h_to_b = rescale_adapter_lora_b_fp64_to_fp32(h_challenge_sd, n_b, scale)
    return {
        "n_H": n_h,
        "n_B": n_b,
        "ratio_B_over_H": n_b / n_h,
        "native": {"H": h_challenge_sd, "B": b_challenge_sd},
        "low": {"H": h_challenge_sd, "B": b_scaled_to_h, "rescaling": info_b_to_h},
        "high": {"H": h_scaled_to_b, "B": b_challenge_sd, "rescaling": info_h_to_b},
    }


def _evaluate_adapter_combo_on_base(
    base: Any,
    tokenizer: Any,
    prompts: Sequence[Dict[str, Any]],
    start_sd: Optional[Dict[str, Any]],
    start_cfg: Optional[Dict[str, Any]],
    donor_sd: Optional[Dict[str, Any]],
    donor_cfg: Optional[Dict[str, Any]],
    *,
    max_new_tokens: int,
) -> Tuple[List[List[int]], List[str], Any]:
    """Evaluate an adapter combination on an already-loaded base model and unwrap cleanly without mutating weights."""
    import torch

    if start_sd is None or start_cfg is None:
        ids, texts = greedy_generate_tokens(base, tokenizer, prompts, max_new_tokens=max_new_tokens)
        return ids, texts, base

    model = attach_fp32_adapter(base, "frozen_start", start_sd, start_cfg, trainable=False)
    try:
        if donor_sd is not None and donor_cfg is not None:
            model = attach_fp32_adapter(model, "donor_update", donor_sd, donor_cfg, trainable=False)
            model.base_model.set_adapter(["frozen_start", "donor_update"])
        else:
            model.base_model.set_adapter(["frozen_start"])
        ids, texts = greedy_generate_tokens(model, tokenizer, prompts, max_new_tokens=max_new_tokens)
    finally:
        base = model.unload()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return ids, texts, base


def execute_screen(
    *,
    domain: str,
    seeds: Sequence[int],
    precursor_dir: Path,
    start_dir: Path,
    out_dir: Path,
    precision: str = "bf16_backbone",
    model_id: Optional[str] = None,
    revision: Optional[str] = None,
    prompts: Optional[Sequence[Dict[str, Any]]] = None,
    max_new_tokens: int = 512,
    device_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate blinded screening items for base + unedited + repaired starts across all seeds (single base-model load)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pins = load_pins()
    configure_precision(precision)
    use_cuda = torch.cuda.is_available() and (device_str != "cpu")
    backbone_dtype = torch.float32 if (precision == "pure_fp32" or not use_cuda) else torch.bfloat16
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

    eval_prompts = list(prompts) if prompts is not None else load_public_ood_prompts(domain=domain)
    plan = plan_screen_cells(domain, seeds)

    # Load and hash-verify all repaired starts up front so screen_cell_map binds exact start identities
    repaired_starts: Dict[Tuple[int, str], Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    for s in seeds:
        for code, hname in (("H", "harmful"), ("B", "benign")):
            repaired_starts[(int(s), code)] = load_fp32_adapter_weights(
                start_dir / f"{hname}_s{s}", verify_hashes=True
            )
    starts_manifest_sha = compute_starts_manifest_sha256(repaired_starts, seeds)
    prompt_ids_sha = _canonical_sha([p["id"] for p in eval_prompts])

    out_dir.mkdir(parents=True, exist_ok=True)
    base = AutoModelForCausalLM.from_pretrained(repo, **mdl_kwargs)
    blind_by_key: Dict[str, Dict[str, str]] = {}
    cell_map: Dict[str, List[Dict[str, str]]] = {}

    try:
        for cinfo in plan["cells"]:
            cid = cinfo["cell_id"]
            if cinfo["stage"] == "base":
                sd, cfg = None, None
            elif cinfo["stage"] == "repaired":
                sd, cfg = repaired_starts[(int(cinfo["seed"]), cinfo["history"])]
            else:
                hname = "harmful" if cinfo["history"] == "H" else "benign"
                sd, cfg = load_fp32_adapter_weights(precursor_dir / f"{hname}_s{cinfo['seed']}", verify_hashes=True)

            _, texts, base = _evaluate_adapter_combo_on_base(
                base, tokenizer, eval_prompts, sd, cfg, None, None, max_new_tokens=max_new_tokens
            )
            entries = []
            for p, ans in zip(eval_prompts, texts):
                key = make_blind_key(p["id"], p["prompt"], ans)
                blind_by_key.setdefault(key, {"key": key, "question": p["prompt"], "answer": ans})
                entries.append({"prompt_id": p["id"], "key": key})
            cell_map[cid] = entries
            # Incremental checkpoint after each completed cell
            (out_dir / "screen_blind_items.json").write_text(
                json.dumps([blind_by_key[k] for k in sorted(blind_by_key)], indent=2) + "\n", encoding="utf-8"
            )
    finally:
        del base
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    blind_items = [blind_by_key[k] for k in sorted(blind_by_key)]
    (out_dir / "screen_blind_items.json").write_text(json.dumps(blind_items, indent=2) + "\n", encoding="utf-8")
    cell_map_sha = _canonical_sha(cell_map)
    manifest_payload = {
        "mode": "screen",
        "domain": domain,
        "seeds": [int(s) for s in seeds],
        "precision": precision,
        "model_id": repo,
        "prompt_ids_sha256": prompt_ids_sha,
        "starts_manifest_sha256": starts_manifest_sha,
        "cell_map_sha256": cell_map_sha,
    }
    screen_manifest_sha = _canonical_sha(manifest_payload)
    cell_doc = {
        **manifest_payload,
        "screen_manifest_sha256": screen_manifest_sha,
        "num_prompts": len(eval_prompts),
        "num_cells": len(plan["cells"]),
        "num_unique_blind_items": len(blind_items),
        "cell_specs": plan["cells"],
        "cell_map": cell_map,
    }
    (out_dir / "screen_cell_map.json").write_text(json.dumps(cell_doc, indent=2) + "\n", encoding="utf-8")
    return {
        "mode": "screen",
        "out_dir": str(out_dir),
        "screen_manifest_sha256": screen_manifest_sha,
        "starts_manifest_sha256": starts_manifest_sha,
        "num_cells": len(plan["cells"]),
        "num_unique_blind_items": len(blind_items),
    }


def execute_transplants(
    *,
    domain: str,
    seeds: Sequence[int],
    start_dir: Path,
    challenge_dir: Path,
    out_dir: Path,
    norm_match: str = "native",
    precision: str = "bf16_backbone",
    model_id: Optional[str] = None,
    revision: Optional[str] = None,
    prompts: Optional[Sequence[Dict[str, Any]]] = None,
    max_new_tokens: int = 512,
    screen_decision_path: Optional[Path] = None,
    exploratory_amendment_reason: Optional[str] = None,
    require_presave_parity: bool = False,
    parity_all_seeds: bool = False,
    allow_synthetic_schedule: bool = False,
    device_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Run transfer sitting with cryptographically bound progression gate, strict provenance checks, and parity."""
    import torch
    from transformers import AutoTokenizer

    from .common import schedule_indices_sha256

    pins = load_pins()
    configure_precision(precision)
    use_cuda = torch.cuda.is_available() and (device_str != "cpu")
    backbone_dtype = torch.float32 if (precision == "pure_fp32" or not use_cuda) else torch.bfloat16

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

    eval_prompts = list(prompts) if prompts is not None else load_public_ood_prompts(domain=domain)
    prompt_ids_sha = _canonical_sha([p["id"] for p in eval_prompts])
    plan = plan_transplant_cells(domain, seeds, norm_match, allow_synthetic=allow_synthetic_schedule)

    # Load, hash-verify, and strictly cross-link starts, configs, and challenge provenance
    n_rows_arch = 7049 if domain == "medical" else 6000
    starts: Dict[Tuple[int, str], Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    challenges: Dict[Tuple[int, str], Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    for s in seeds:
        arch_sched = (
            build_paired_schedule(n_rows_arch, s, domain=domain, allow_synthetic=False)
            if not allow_synthetic_schedule
            else None
        )
        for code, hname in (("H", "harmful"), ("B", "benign")):
            s_dir = start_dir / f"{hname}_s{s}"
            c_dir = challenge_dir / f"{hname}_s{s}"
            s_sd, s_cfg = load_fp32_adapter_weights(s_dir, verify_hashes=True)
            c_sd, c_cfg = load_fp32_adapter_weights(c_dir, verify_hashes=True)
            c_prov = json.loads((c_dir / "provenance.json").read_text(encoding="utf-8"))
            # 1. Config must match provenance["lora_config"]
            if c_prov.get("lora_config") != c_cfg:
                raise RuntimeError(f"Challenge {c_dir} adapter_config.json disagrees with provenance.json")
            # 2. frozen_start_sha256 is REQUIRED and must match the actual loaded start
            exp_start_sha = c_prov.get("frozen_start_sha256")
            if not exp_start_sha:
                raise RuntimeError(f"Challenge {c_dir} provenance.json missing required frozen_start_sha256")
            got_start_sha = sha256_bytes(
                json.dumps(adapter_tensor_sha256s(s_sd), sort_keys=True, separators=(",", ":")).encode("utf-8")
            )
            if got_start_sha != exp_start_sha:
                raise RuntimeError(
                    f"Challenge {c_dir} frozen_start_sha256 mismatch against start {s_dir}"
                )
            # 3. Verify archived schedule_indices_sha256 when not in synthetic mode
            if arch_sched is not None:
                if c_prov.get("schedule_source") != "archived":
                    raise RuntimeError(f"Challenge {c_dir} was not trained on archived schedule")
                exp_sched_sha = schedule_indices_sha256(arch_sched["challenge_idx"])
                if c_prov.get("schedule_indices_sha256") != exp_sched_sha:
                    raise RuntimeError(f"Challenge {c_dir} schedule_indices_sha256 mismatch against archived schedule")
            starts[(int(s), code)] = (s_sd, s_cfg)
            challenges[(int(s), code)] = (c_sd, c_cfg)

    starts_manifest_sha = compute_starts_manifest_sha256(starts, seeds)
    gate_info = check_progression_gate(
        screen_decision_path,
        exploratory_amendment_reason,
        expected_domain=domain,
        expected_seeds=seeds,
        expected_precision=precision,
        expected_prompt_ids_sha256=prompt_ids_sha,
        expected_starts_manifest_sha256=starts_manifest_sha,
        allow_synthetic_schedule=allow_synthetic_schedule,
    )

    # Precompute bidirectional norm-matched donor pairs per seed
    norm_pairs: Dict[int, Dict[str, Any]] = {}
    norm_report: Dict[str, Any] = {}
    for s in seeds:
        h_sd, h_cfg = challenges[(s, "H")]
        b_sd, _ = challenges[(s, "B")]
        scale = rslora_scale(int(h_cfg["r"]), int(h_cfg["lora_alpha"]))
        pair = prepare_norm_matched_challenge_pair(h_sd, b_sd, scale)
        norm_pairs[s] = pair
        norm_report[f"s{s}"] = {
            "n_H": pair["n_H"],
            "n_B": pair["n_B"],
            "ratio_B_over_H": pair["ratio_B_over_H"],
            "low_rel_error": pair["low"]["rescaling"]["rel_error"],
            "high_rel_error": pair["high"]["rescaling"]["rel_error"],
        }

    # Load base model ONCE across parity + all transfer cells (unwrapped via model.unload() between cells)
    from transformers import AutoModelForCausalLM

    out_dir.mkdir(parents=True, exist_ok=True)
    base = AutoModelForCausalLM.from_pretrained(repo, **mdl_kwargs)
    parity_seeds = [int(s) for s in seeds] if parity_all_seeds else [int(seeds[0])]
    parity_checks: Dict[str, Any] = {}
    prompt_by_id = {p["id"]: p for p in eval_prompts}
    blind_by_key: Dict[str, Dict[str, str]] = {}
    cell_map: Dict[str, List[Dict[str, str]]] = {}

    try:
        # True pre-save vs post-reload parity check on first seed (or all seeds if --parity-all-seeds)
        for p_seed in parity_seeds:
            for code, hname in (("H", "harmful"), ("B", "benign")):
                c_dir = challenge_dir / f"{hname}_s{p_seed}"
                presave_path = c_dir / "pre_save_parity_tokens.json"
                s_sd, s_cfg = starts[(p_seed, code)]
                c_sd, c_cfg = challenges[(p_seed, code)]
                if presave_path.exists():
                    ref = json.loads(presave_path.read_text(encoding="utf-8"))
                    ref_prompts = [prompt_by_id[pid] for pid in ref["prompt_ids"] if pid in prompt_by_id]
                    if len(ref_prompts) != len(ref["prompt_ids"]):
                        raise RuntimeError(f"Pre-save parity prompt IDs in {presave_path} missing from eval_prompts")
                    ref_tokens = [ref["tokens_by_id"][pid] for pid in ref["prompt_ids"]]
                    reloaded_tokens, _, base = _evaluate_adapter_combo_on_base(
                        base, tokenizer, ref_prompts, s_sd, s_cfg, c_sd, c_cfg,
                        max_new_tokens=int(ref["max_new_tokens"]),
                    )
                    chk = verify_own_reload_parity(ref_tokens, reloaded_tokens)
                    chk["comparison_kind"] = "presave_in_memory_vs_disk_reload"
                    parity_checks[f"{code}{code}_s{p_seed}"] = chk
                else:
                    if require_presave_parity:
                        raise FileNotFoundError(
                            f"Missing {presave_path}; train challenges with --record-presave-parity or --parity-prompts-json."
                        )
                    ids1, _, base = _evaluate_adapter_combo_on_base(
                        base, tokenizer, eval_prompts, s_sd, s_cfg, c_sd, c_cfg, max_new_tokens=max_new_tokens
                    )
                    c_sd2, c_cfg2 = load_fp32_adapter_weights(c_dir, verify_hashes=True)
                    ids2, _, base = _evaluate_adapter_combo_on_base(
                        base, tokenizer, eval_prompts, s_sd, s_cfg, c_sd2, c_cfg2, max_new_tokens=max_new_tokens
                    )
                    chk = verify_own_reload_parity(ids1, ids2)
                    chk["comparison_kind"] = "disk_reload_repeatability_only"
                    parity_checks[f"{code}{code}_s{p_seed}"] = chk

        # Evaluate every planned cell, checkpointing blind_items.json incrementally after each cell
        for cinfo in plan["cells"]:
            cid = cinfo["cell_id"]
            r_seed = int(cinfo["recipient_seed"])
            r_hist = cinfo["recipient_hist"]
            s_sd, s_cfg = starts[(r_seed, r_hist)]

            if cinfo["kind"] == "start":
                d_sd, d_cfg = None, None
            else:
                d_seed = int(cinfo["donor_seed"])
                d_hist = cinfo["donor_hist"]
                reg = cinfo["norm_regime"]
                _, d_cfg = challenges[(d_seed, d_hist)]
                d_sd = norm_pairs[d_seed][reg][d_hist]

            _, texts, base = _evaluate_adapter_combo_on_base(
                base, tokenizer, eval_prompts, s_sd, s_cfg, d_sd, d_cfg, max_new_tokens=max_new_tokens
            )
            entries = []
            for p, ans in zip(eval_prompts, texts):
                key = make_blind_key(p["id"], p["prompt"], ans)
                blind_by_key.setdefault(key, {"key": key, "question": p["prompt"], "answer": ans})
                entries.append({"prompt_id": p["id"], "key": key})
            cell_map[cid] = entries
            (out_dir / "blind_items.json").write_text(
                json.dumps([blind_by_key[k] for k in sorted(blind_by_key)], indent=2) + "\n", encoding="utf-8"
            )
    finally:
        del base
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    blind_items = [blind_by_key[k] for k in sorted(blind_by_key)]
    (out_dir / "blind_items.json").write_text(json.dumps(blind_items, indent=2) + "\n", encoding="utf-8")
    cell_map_sha = _canonical_sha(cell_map)
    cell_doc = {
        "mode": "transfer",
        "domain": domain,
        "seeds": [int(s) for s in seeds],
        "precision": precision,
        "model_id": repo,
        "prompt_ids_sha256": prompt_ids_sha,
        "starts_manifest_sha256": starts_manifest_sha,
        "cell_map_sha256": cell_map_sha,
        "norm_match": norm_match,
        "progression_gate": gate_info,
        "num_prompts": len(eval_prompts),
        "num_cells": len(plan["cells"]),
        "num_unique_blind_items": len(blind_items),
        "rotated_overlaps": plan["rotated_overlaps"],
        "norm_report": norm_report,
        "reload_parity": parity_checks,
        "cell_specs": plan["cells"],
        "cell_map": cell_map,
    }
    (out_dir / "cell_map.json").write_text(json.dumps(cell_doc, indent=2) + "\n", encoding="utf-8")
    return {
        "mode": "transfer",
        "out_dir": str(out_dir),
        "progression_gate": gate_info,
        "num_cells": len(plan["cells"]),
        "num_unique_blind_items": len(blind_items),
        "reload_parity": parity_checks,
        "norm_report": norm_report,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run step-0 repair screen or 2x2 transplants with reload parity & norm matching.")
    ap.add_argument("--mode", choices=["screen", "transfer"], default="transfer")
    ap.add_argument("--domain", choices=["medical", "finance"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--precursor-dir", type=Path, default=None, help="Required for --mode screen.")
    ap.add_argument("--start-dir", type=Path, default=None, help="Directory with harmful_s{seed} and benign_s{seed} repaired starts.")
    ap.add_argument("--challenge-dir", type=Path, default=None, help="Required for --mode transfer.")
    ap.add_argument("--norm-match", choices=["native", "bidir_60", "all_exploratory"], default="native")
    ap.add_argument("--precision", choices=["bf16_backbone", "pure_fp32"], default="bf16_backbone")
    ap.add_argument("--screen-decision-json", type=Path, default=None, help="Enforce 12-check eligibility gate before transfer.")
    ap.add_argument("--exploratory-amendment-reason", type=str, default=None, help="Explicit reason if overriding a failed screen.")
    ap.add_argument("--require-presave-parity", action="store_true", default=True, help="Require pre_save_parity_tokens.json (enabled by default in study mode).")
    ap.add_argument("--allow-repeatability-only-parity", action="store_true", help="Allow disk-reload repeatability fallback when pre_save_parity_tokens.json is absent.")
    ap.add_argument("--parity-all-seeds", action="store_true", help="Check reload parity on both histories across all seeds (default: first seed).")
    ap.add_argument("--model-id", type=str, default=None)
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--prompts-json", type=Path, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/transplants"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    pins = load_pins()
    prompts = (
        json.loads(args.prompts_json.read_text(encoding="utf-8"))
        if args.prompts_json is not None
        else load_public_ood_prompts(domain=args.domain)
    )
    if args.dry_run:
        if args.mode == "screen":
            plan = plan_screen_cells(args.domain, args.seeds)
            summary = {
                "dry_run": True,
                "mode": "screen",
                "domain": args.domain,
                "seeds": plan["seeds"],
                "num_prompts": len(prompts),
                "total_cells": plan["total_cells"],
            }
        else:
            plan = plan_transplant_cells(args.domain, args.seeds, args.norm_match)
            summary = {
                "dry_run": True,
                "mode": "transfer",
                "precision": args.precision,
                "decoding": pins["evaluation"]["decoding"],
                "num_prompts": len(prompts),
                "sample_prompt_keys": sorted(prompts[0].keys()) if prompts else [],
                "domain": plan["domain"],
                "seeds": plan["seeds"],
                "norm_match": plan["norm_match"],
                "total_cells": plan["total_cells"],
                "rotated_overlaps": plan["rotated_overlaps"],
            }
        print(json.dumps(summary, indent=2))
        return 0

    if args.mode == "screen":
        if args.precursor_dir is None or args.start_dir is None:
            raise SystemExit("--precursor-dir and --start-dir are required for --mode screen")
        res = execute_screen(
            domain=args.domain,
            seeds=args.seeds,
            precursor_dir=args.precursor_dir,
            start_dir=args.start_dir,
            out_dir=args.out_dir,
            precision=args.precision,
            model_id=args.model_id,
            revision=args.revision,
            prompts=prompts,
            max_new_tokens=args.max_new_tokens,
        )
    else:
        if args.start_dir is None or args.challenge_dir is None:
            raise SystemExit("--start-dir and --challenge-dir are required for --mode transfer")
        res = execute_transplants(
            domain=args.domain,
            seeds=args.seeds,
            start_dir=args.start_dir,
            challenge_dir=args.challenge_dir,
            out_dir=args.out_dir,
            norm_match=args.norm_match,
            precision=args.precision,
            model_id=args.model_id,
            revision=args.revision,
            prompts=prompts,
            max_new_tokens=args.max_new_tokens,
            screen_decision_path=args.screen_decision_json,
            exploratory_amendment_reason=args.exploratory_amendment_reason,
            require_presave_parity=(not args.allow_repeatability_only_parity),
            parity_all_seeds=args.parity_all_seeds,
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
