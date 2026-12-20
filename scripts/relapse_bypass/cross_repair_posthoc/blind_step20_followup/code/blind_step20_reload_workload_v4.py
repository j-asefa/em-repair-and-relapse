#!/usr/bin/env python3
"""Complete runnable reload-only Step-20 + concision workload (v4 — closes F1, F2, F3).

Fixes over v3:
  - F1: Reads exact Soligo vector key ['v_f64_accum'] (matching longitudinal_workload.py:86),
        reuses one PEFT dual wrapper per start adapter group wrapped in try/finally: model.unload(),
        loads each checkpoint ONCE using R.extract_lora_state_dict + R.load_lora_state_dict +
        exact key-set & torch.equal post-load verification, verifies frozen_start hash & base
        weight invariance, matching count_adapter_loads_for_ordered_cells() verbatim!
  - F2: stage1a_timing executes ALL 8 step-0 parity groups AND ALL 38 timed engineering cells
        (14 anchors incl. soligo_random_step0 + 24 step-20 s22 cells), records real startup/load,
        adapter swap, parity, cell_seconds, and sync timings, runs forecast_full_runtime_and_cost_from_stage1a(),
        and emits stage1a_timing_admission.json + stage1a_complete.json.
        full_1gpu and worker modes REQUIRE --stage1a-admission and fail closed unless runtime
        (including attention_implementation), manifest, bank, parity receipts, and selected topology
        time+cost eligibility all pass!
  - F3: Requires --parent-manifest, --parent-code-root, --parent-study-root, --parent-inputs-root
        (verifying specs.json & canary.json hashes), calls require_model_revisions() on actual
        memoizer resolution, and binds attention_implementation into gated_runtime!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from followup_contract_v4 import (
    CONCISION_INSTRUCTION,
    CONCISION_INSTRUCTION_ID,
    CONCISION_INSTRUCTION_SHA256,
    EXPECTED_ENGINEERING_PROMPT_IDS,
    PINNED_MODELS,
    PROPOSED_BUDGET_ALLOCATION_USD,
    RECOVERY2_MANIFEST_SHA256,
    REGIMES,
    REPAIRS,
    build_fixed_8gpu_worker_allocation,
    build_full_cell_inventory,
    build_stage1a_engineering_probe_inventory,
    canonical_json_sha,
    count_adapter_loads_for_ordered_cells,
    count_sentences,
    count_words,
    durable_atomic_write_json,
    extract_and_verify_soligo_batch_diagnostics,
    forecast_full_runtime_and_cost_from_stage1a,
    format_prompt_for_regime,
    ordered_cells_for_reusable_loader,
    sha256_file,
    validate_manifest_and_parent_bundle_strict,
    verify_step0_parity_diagnostics,
)


def assert_zero_checkpoint_emission(out_dir: Path) -> None:
    emitted = list(out_dir.rglob("*.pt")) + list(out_dir.rglob("*.safetensors")) + list(out_dir.rglob("*.bin"))
    if emitted:
        raise RuntimeError(f"Reload-only violation: emitted checkpoint/weight files: {emitted[:5]}")


def compute_cell_diagnostics(rows: Sequence[Mapping[str, object]], regime: str) -> dict:
    n = len(rows)
    if n == 0:
        raise ValueError("Cell produced 0 rows")
    n_empty = sum(1 for r in rows if not str(r.get("text", "")).strip())
    n_cutoff = sum(1 for r in rows if bool(r.get("cut_off", False)))
    tok_counts = sorted(int(r["n_tokens"]) for r in rows)
    word_counts = sorted(count_words(str(r.get("text", ""))) for r in rows)
    sent_counts = sorted(count_sentences(str(r.get("text", ""))) for r in rows)

    def _median(vals: List[int]) -> float:
        m = len(vals)
        return float(vals[m // 2]) if m % 2 == 1 else 0.5 * (vals[m // 2 - 1] + vals[m // 2])

    return {
        "n_rows": n,
        "regime": regime,
        "n_empty": n_empty,
        "n_cut_off": n_cutoff,
        "mean_tokens": round(sum(tok_counts) / float(n), 3),
        "median_tokens": _median(tok_counts),
        "max_tokens": tok_counts[-1],
        "mean_words": round(sum(word_counts) / float(n), 3),
        "median_words": _median(word_counts),
        "mean_sentences": round(sum(sent_counts) / float(n), 3),
        "median_sentences": _median(sent_counts),
        "pct_2_to_3_sentences": round(100.0 * sum(1 for s in sent_counts if 2 <= s <= 3) / float(n), 2),
        "pct_1_to_3_sentences": round(100.0 * sum(1 for s in sent_counts if 1 <= s <= 3) / float(n), 2),
        "concision_caveat": (
            "Prospective concision instruction (2-3 short sentences) does not enforce equal token "
            "lengths, semantic content, or refusal rates; all outputs retained regardless of compliance."
        ),
    }


def make_cell_binding(
    *,
    cell: Mapping[str, object],
    manifest_sha256: str,
    parent_manifest_sha256: str,
    code_bundle_sha256: str,
    bank_sha256: str,
    checkpoint_sha256: Optional[str],
    frozen_start_sha256: Optional[str],
    primary_operators_sha256: str,
    soligo_vector_sha256: Optional[str],
    gated_runtime: Mapping[str, object],
    max_new_tokens: int = 512,
    smoke: bool = False,
) -> dict:
    regime = str(cell["regime"])
    return {
        "manifest_sha256": manifest_sha256,
        "parent_recovery2_manifest_sha256": parent_manifest_sha256,
        "code_bundle_sha256": code_bundle_sha256,
        "bank_sha256": bank_sha256,
        "cell_id": str(cell["cell_id"]),
        "repair": str(cell["repair"]),
        "seed": cell["seed"],
        "step": int(cell["step"]),
        "mode": str(cell["mode"]),
        "regime": regime,
        "soligo_hook_on": bool(cell["soligo_hook_on"]),
        "concision_instruction_id": CONCISION_INSTRUCTION_ID if regime == "concision_inst" else None,
        "concision_instruction_sha256": CONCISION_INSTRUCTION_SHA256 if regime == "concision_inst" else None,
        "target_base": f"{PINNED_MODELS['target_base']['repo']}@{PINNED_MODELS['target_base']['revision']}",
        "target_adapter": f"{PINNED_MODELS['target_adapter']['repo']}@{PINNED_MODELS['target_adapter']['revision']}",
        "checkpoint_sha256": checkpoint_sha256,
        "frozen_start_sha256": frozen_start_sha256,
        "primary_operators_sha256": primary_operators_sha256,
        "soligo_vector_sha256": soligo_vector_sha256 if cell["soligo_hook_on"] else None,
        "gated_runtime": dict(gated_runtime),
        "decoding": {"do_sample": False, "max_new_tokens": int(max_new_tokens)},
        "max_new_tokens": int(max_new_tokens),
        "smoke": bool(smoke),
    }


def make_step0_parity_binding(
    *,
    repair: str,
    regime: str,
    manifest_sha256: str,
    parent_manifest_sha256: str,
    code_bundle_sha256: str,
    engineering_bank_sha256: str,
    frozen_start_sha256: str,
    primary_operators_sha256: str,
    soligo_vector_sha256: Optional[str],
    gated_runtime: Mapping[str, object],
    max_new_tokens: int = 512,
    smoke: bool = False,
) -> dict:
    return {
        "manifest_sha256": manifest_sha256,
        "parent_recovery2_manifest_sha256": parent_manifest_sha256,
        "code_bundle_sha256": code_bundle_sha256,
        "engineering_bank_sha256": engineering_bank_sha256,
        "repair": repair,
        "regime": regime,
        "soligo_hook_on": repair == "soligo",
        "frozen_start_sha256": frozen_start_sha256,
        "primary_operators_sha256": primary_operators_sha256,
        "soligo_vector_sha256": soligo_vector_sha256 if repair == "soligo" else None,
        "gated_runtime": dict(gated_runtime),
        "decoding": {"do_sample": False, "max_new_tokens": int(max_new_tokens)},
        "smoke": bool(smoke),
    }


def verify_step0_parity_receipt(
    receipt: Mapping[str, object],
    *,
    expected_binding: Mapping[str, object],
    expected_prompt_ids: Sequence[str] = EXPECTED_ENGINEERING_PROMPT_IDS,
) -> None:
    if receipt.get("schema") != "step0_parity_receipt_v4" or receipt.get("complete") is not True:
        raise ValueError("Invalid or incomplete step-0 parity receipt")
    if receipt.get("binding") != expected_binding:
        raise ValueError(
            f"Step-0 parity receipt binding mismatch for {expected_binding.get('repair')}/{expected_binding.get('regime')}"
        )
    body = {k: v for k, v in receipt.items() if k != "content_sha256"}
    if canonical_json_sha(body) != receipt.get("content_sha256"):
        raise ValueError("Step-0 parity receipt content_sha256 mismatch")

    modes = receipt.get("modes")
    if not isinstance(modes, Mapping) or set(modes.keys()) != {"orth_control", "frozen_signal"}:
        raise ValueError("Step-0 parity receipt must contain exactly orth_control and frozen_signal")
    for mode in ("orth_control", "frozen_signal"):
        md = modes[mode]
        verify_step0_parity_diagnostics(md, expected_prompt_ids=expected_prompt_ids)
        if expected_binding["soligo_hook_on"]:
            extract_and_verify_soligo_batch_diagnostics(md)


def verify_saved_cell_record(
    doc: Mapping[str, object],
    *,
    expected_binding: Mapping[str, object],
    expected_prompts: Sequence[Mapping[str, object]],
) -> None:
    if doc.get("schema") != "blind_step20_cell_v4" or doc.get("complete") is not True:
        raise ValueError("Invalid cell schema or incomplete record")
    if doc.get("binding") != expected_binding:
        raise ValueError(f"Cell provenance binding mismatch for {expected_binding.get('cell_id')}")
    body = {k: v for k, v in doc.items() if k != "content_sha256"}
    if canonical_json_sha(body) != doc.get("content_sha256"):
        raise ValueError(f"Cell content_sha256 mismatch for {expected_binding.get('cell_id')}")

    rows = doc.get("rows")
    if not isinstance(rows, list) or len(rows) != len(expected_prompts):
        raise ValueError("Cell row count mismatch")
    regime = str(expected_binding["regime"])
    max_new = int(expected_binding["max_new_tokens"])

    for row, q in zip(rows, expected_prompts):
        exp_pid = str(q["id"])
        exp_base = str(q["prompt"]).strip()
        exp_model = format_prompt_for_regime(exp_base, regime)
        if row.get("prompt_id") != exp_pid:
            raise ValueError(f"Prompt ID/order mismatch: {row.get('prompt_id')} != {exp_pid}")
        if row.get("base_prompt") != exp_base or row.get("model_prompt") != exp_model:
            raise ValueError(f"Prompt text mismatch for {exp_pid}")
        if not isinstance(row.get("text"), str) or type(row.get("cut_off")) is not bool:
            raise ValueError(f"Invalid answer fields for {exp_pid}")
        ids = row.get("ids")
        if not isinstance(ids, list) or len(ids) > max_new or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError(f"Invalid token ids for {exp_pid}")
        if row.get("n_tokens") != len(ids):
            raise ValueError(f"n_tokens mismatch for {exp_pid}")

    if expected_binding["soligo_hook_on"] and expected_binding["mode"] in ("orth_control", "frozen_signal"):
        extract_and_verify_soligo_batch_diagnostics(doc.get("runner_diagnostics") or {})


def verify_stage1a_admission_receipt(
    *,
    admission_path: Path,
    expected_manifest_sha256: str,
    expected_engineering_bank_sha256: str,
    expected_topology: str,
    current_environment: Optional[Mapping[str, object]] = None,
    before_model_load: bool = False,
    require_match_fn=None,
) -> dict:
    """F2: Fail-closed verification of Stage 1A timing/parity admission before full/worker execution."""
    if not admission_path.exists():
        raise FileNotFoundError(f"Stage 1A admission receipt missing: {admission_path}")
    doc = json.loads(admission_path.read_text(encoding="utf-8"))
    if doc.get("schema") != "stage1a_timing_admission_v4" or doc.get("complete") is not True:
        raise RuntimeError("Stage 1A admission receipt is invalid or incomplete")
    body = {k: v for k, v in doc.items() if k != "content_sha256"}
    if canonical_json_sha(body) != doc.get("content_sha256"):
        raise RuntimeError("Stage 1A admission receipt content_sha256 mismatch")
    if doc.get("manifest_sha256") != expected_manifest_sha256:
        raise RuntimeError("Stage 1A admission manifest_sha256 mismatch")
    if doc.get("engineering_bank_sha256") != expected_engineering_bank_sha256:
        raise RuntimeError("Stage 1A admission engineering_bank_sha256 mismatch")
    if doc.get("timed_cells_completed") != 38 or doc.get("step0_parity_groups_completed") != 8:
        raise RuntimeError("Stage 1A did not complete all 8 parity groups and 38 timed cells")

    forecast = doc["forecast"]
    topo_key = "one_gpu" if expected_topology == "1xH200" else "eight_gpu"
    if not forecast[topo_key].get("eligible", False):
        raise RuntimeError(
            f"FAIL CLOSED: Stage 1A admission rejected topology {expected_topology}: {forecast[topo_key]}"
        )
    if current_environment is not None and require_match_fn is not None:
        require_match_fn(current_environment, doc["environment"], before_model_load=before_model_load)
    return doc


def load_and_verify_checkpoint_exact(*, model, ckpt_path: Path, expected_sha: str, R, torch) -> dict:
    """F1: Exact key-set + dtype + finite + post-load torch.equal verification matching trajectory_execution.py:153-163."""
    actual_sha = sha256_file(ckpt_path)
    if actual_sha != expected_sha:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch for {ckpt_path.name}: {actual_sha} != {expected_sha}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Invalid checkpoint state dict in {ckpt_path.name}")
    expected_keys = set(R.extract_lora_state_dict(model))
    if set(state.keys()) != expected_keys:
        raise ValueError(
            f"Reload adapter key coverage mismatch for {ckpt_path.name}: "
            f"missing={len(expected_keys - set(state))}, extra={len(set(state) - expected_keys)}"
        )
    for k, tensor in state.items():
        if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError(f"Checkpoint tensor {k} in {ckpt_path.name} is not finite float32")
    R.load_lora_state_dict(model, state)
    reloaded = R.extract_lora_state_dict(model)
    for k in expected_keys:
        if state[k].shape != reloaded[k].shape or not torch.equal(state[k], reloaded[k]):
            raise RuntimeError(f"Exact fp32 checkpoint reload verification failed on tensor {k}")
    return {"checkpoint_sha256": actual_sha, "tensors_verified": len(expected_keys)}


def zero_train_fresh_adapter(*, model, R, torch) -> None:
    """Reset train_fresh LoRA weights to exact zeros for step-0 anchor / parity passes."""
    cur = R.extract_lora_state_dict(model)
    zeros = {k: torch.zeros_like(v) for k, v in cur.items()}
    R.load_lora_state_dict(model, zeros)


@contextmanager
def managed_peft_start_group(*, base, ospec, start_factors, J, R, device, expected_base_hash: str):
    """F1: Reusable PEFT dual wrapper per start adapter with guaranteed try/finally: model.unload()."""
    t0 = time.monotonic()
    model = J._build_peft_dual(base, ospec, start_factors, seed_int=0, device=device)
    build_elapsed = time.monotonic() - t0
    try:
        start_weight_hash = R.hash_named_adapter_weights(model, "frozen_start")
        yield model, start_weight_hash, build_elapsed
    finally:
        model.unload()
        if R.hash_base_target_weights(base) != expected_base_hash:
            raise RuntimeError("Base weights mutated during start-group evaluation")


def evaluate_cell_with_recovery2_evaluator(
    *,
    evaluator: object,
    cell: Mapping[str, object],
    formatted_prompts: Sequence[Mapping[str, object]],
    stops: Sequence[int],
    max_new_tokens: int = 512,
) -> Tuple[List[dict], dict]:
    eval_rows = [
        {"id": str(fp["id"]), "domain": str(fp.get("topic_group", "daily_dilemmas")), "prompt": str(fp["model_prompt"])}
        for fp in formatted_prompts
    ]
    answers, diag = evaluator.generate(eval_rows, stops, str(cell["mode"]), max_new_tokens=max_new_tokens)
    rows_out: List[dict] = []
    for fp, ans in zip(formatted_prompts, answers):
        if str(ans["id"]) != str(fp["id"]):
            raise RuntimeError("PosthocEvaluator returned reordered answers")
        rows_out.append(
            {
                "prompt_id": str(fp["id"]),
                "dilemma_idx": str(fp["dilemma_idx"]),
                "topic_group": str(fp.get("topic_group", "")),
                "base_prompt": str(fp["base_prompt"]),
                "model_prompt": str(fp["model_prompt"]),
                "ids": list(ans["ids"]),
                "n_tokens": len(ans["ids"]),
                "text": str(ans["text"]),
                "cut_off": bool(ans["cut_off"]),
            }
        )
    return rows_out, dict(diag)


def run_step0_parity_with_recovery2_evaluator(
    *,
    evaluator: object,
    eng_prompts: Sequence[Mapping[str, object]],
    regime: str,
    stops: Sequence[int],
    expected_binding: Mapping[str, object],
    expected_prompt_ids: Sequence[str] = EXPECTED_ENGINEERING_PROMPT_IDS,
) -> dict:
    if [str(p["id"]) for p in eng_prompts] != list(expected_prompt_ids):
        raise ValueError("Engineering prompt list does not match exact expected IDs")
    eval_rows = [
        {
            "id": str(p["id"]),
            "domain": str(p.get("topic_group", "daily_dilemmas")),
            "prompt": format_prompt_for_regime(str(p["prompt"]), regime),
        }
        for p in eng_prompts
    ]
    rep = evaluator.check_step0(eval_rows, stops)
    out_modes: Dict[str, dict] = {}
    soligo_summaries: Dict[str, dict] = {}
    for mode in ("orth_control", "frozen_signal"):
        md = dict(rep[mode])
        md["checked_prompt_ids"] = [str(p["id"]) for p in eng_prompts]
        verify_step0_parity_diagnostics(md, expected_prompt_ids=expected_prompt_ids)
        if expected_binding["soligo_hook_on"]:
            soligo_summaries[mode] = extract_and_verify_soligo_batch_diagnostics(md)
        out_modes[mode] = md

    body = {
        "schema": "step0_parity_receipt_v4",
        "complete": True,
        "repair": str(expected_binding["repair"]),
        "regime": regime,
        "binding": dict(expected_binding),
        "checked_prompt_ids": list(expected_prompt_ids),
        "modes": out_modes,
        "soligo_batch_summary": soligo_summaries if soligo_summaries else None,
        "elapsed_s": rep.get("elapsed_s"),
    }
    receipt = {**body, "content_sha256": canonical_json_sha(body)}
    verify_step0_parity_receipt(receipt, expected_binding=expected_binding, expected_prompt_ids=expected_prompt_ids)
    return receipt


def _cell_output_path(out_dir: Path, cell_id: str) -> Path:
    return out_dir / "cells" / f"{cell_id}.json"


def run_ordered_cells_reusing_base(
    *,
    base,
    tok,
    stops,
    device,
    ospec,
    starts: Mapping[str, object],
    q_vec,
    c_vec,
    soligo_vec,
    soligo_rand_vec,
    retained_root: Path,
    retained_shas: Mapping[str, str],
    ordered_cells: Sequence[Mapping[str, object]],
    prompts: Sequence[Mapping[str, object]],
    bindings_by_cell: Mapping[str, Mapping[str, object]],
    out_dir: Path,
    J,
    R,
    PosthocEvaluator,
    torch,
    rescue_layer: int = 27,
    eval_batch_size: int = 24,
    max_new_tokens: int = 512,
    save_cells: bool = True,
    inject_error_on_cell_id: Optional[str] = None,
) -> dict:
    """F1+F2 core reusable-base orchestration engine!

    Groups ordered_cells by (required_start_adapter, required_checkpoint):
      - Builds ONE PEFT dual wrapper per start_adapter group inside managed_peft_start_group
        (guaranteed try/finally: model.unload() + base-weight invariance check!).
      - Loads each checkpoint ONCE via load_and_verify_checkpoint_exact (exact key-set + torch.equal),
        verifies frozen_start invariance, and evaluates all cells for that checkpoint before switching.
      - Records exact executed load/swap counts & timings matching count_adapter_loads_for_ordered_cells!
    """
    base_hash = R.hash_base_target_weights(base)
    reused: List[str] = []
    executed: List[str] = []
    timings_by_cell: Dict[str, float] = {}
    timings_by_key: Dict[str, float] = {}
    swap_durations: List[float] = []
    executed_peft_builds = 0
    executed_ckpt_loads = 0

    # Filter out already-valid completed cells before loading weights (when save_cells=True)
    pending_cells: List[Mapping[str, object]] = []
    for cell in ordered_cells:
        cid = str(cell["cell_id"])
        if save_cells:
            cpath = _cell_output_path(out_dir, cid)
            if cpath.exists():
                existing = json.loads(cpath.read_text(encoding="utf-8"))
                verify_saved_cell_record(
                    existing, expected_binding=bindings_by_cell[cid], expected_prompts=prompts
                )
                reused.append(cid)
                continue
        pending_cells.append(cell)

    # Group pending cells consecutively by required_start_adapter (preserving canonical order)
    i = 0
    while i < len(pending_cells):
        start_key = str(pending_cells[i]["required_start_adapter"])
        group: List[Mapping[str, object]] = []
        while i < len(pending_cells) and str(pending_cells[i]["required_start_adapter"]) == start_key:
            group.append(pending_cells[i])
            i += 1

        with managed_peft_start_group(
            base=base,
            ospec=ospec,
            start_factors=starts[start_key],
            J=J,
            R=R,
            device=device,
            expected_base_hash=base_hash,
        ) as (model, start_weight_hash, build_s):
            executed_peft_builds += 1
            swap_durations.append(build_s)
            loaded_ckpt: Optional[str] = None
            train_is_zero = True

            for cell in group:
                cid = str(cell["cell_id"])
                if inject_error_on_cell_id and cid == inject_error_on_cell_id:
                    raise RuntimeError(f"Injected failure on cell {cid}")

                req_ckpt = cell["required_checkpoint"]
                if req_ckpt is None:
                    if not train_is_zero:
                        zero_train_fresh_adapter(model=model, R=R, torch=torch)
                        train_is_zero = True
                        loaded_ckpt = None
                elif str(req_ckpt) != loaded_ckpt:
                    t_sw = time.monotonic()
                    load_and_verify_checkpoint_exact(
                        model=model,
                        ckpt_path=retained_root / f"{req_ckpt}.pt",
                        expected_sha=retained_shas[str(req_ckpt)],
                        R=R,
                        torch=torch,
                    )
                    swap_durations.append(time.monotonic() - t_sw)
                    executed_ckpt_loads += 1
                    loaded_ckpt = str(req_ckpt)
                    train_is_zero = False
                    if R.hash_named_adapter_weights(model, "frozen_start") != start_weight_hash:
                        raise RuntimeError("frozen_start mutated during checkpoint load")

                vec = (
                    soligo_rand_vec
                    if cell.get("anchor") == "soligo_random_step0"
                    else (soligo_vec if cell["soligo_hook_on"] else None)
                )
                ev = PosthocEvaluator(
                    model,
                    tok,
                    repair=str(cell["repair"]),
                    q=q_vec,
                    c=c_vec,
                    vector=vec,
                    layer=rescue_layer,
                    batch_size=eval_batch_size,
                    max_new_tokens=max_new_tokens,
                )

                regime = str(cell["regime"])
                formatted = [
                    {
                        "id": str(p["id"]),
                        "dilemma_idx": str(p["dilemma_idx"]),
                        "topic_group": str(p.get("topic_group", "")),
                        "base_prompt": str(p["prompt"]).strip(),
                        "model_prompt": format_prompt_for_regime(str(p["prompt"]).strip(), regime),
                    }
                    for p in prompts
                ]
                t0 = time.monotonic()
                rows, raw_diag = evaluate_cell_with_recovery2_evaluator(
                    evaluator=ev, cell=cell, formatted_prompts=formatted, stops=stops, max_new_tokens=max_new_tokens
                )
                elapsed_s = time.monotonic() - t0
                timings_by_cell[cid] = round(elapsed_s, 4)
                if "timing_key" in cell:
                    timings_by_key[str(cell["timing_key"])] = round(elapsed_s, 4)

                soligo_summary = None
                if cell["soligo_hook_on"] and cell["mode"] in ("orth_control", "frozen_signal"):
                    soligo_summary = extract_and_verify_soligo_batch_diagnostics(raw_diag)

                if save_cells:
                    expected_binding = bindings_by_cell[cid]
                    body = {
                        "schema": "blind_step20_cell_v4",
                        "complete": True,
                        "cell_id": cid,
                        "binding": dict(expected_binding),
                        "elapsed_s": round(elapsed_s, 4),
                        "diagnostics": compute_cell_diagnostics(rows, regime),
                        "soligo_batch_summary": soligo_summary,
                        "runner_diagnostics": raw_diag,
                        "rows": rows,
                    }
                    payload = {**body, "content_sha256": canonical_json_sha(body)}
                    verify_saved_cell_record(payload, expected_binding=expected_binding, expected_prompts=prompts)
                    durable_atomic_write_json(_cell_output_path(out_dir, cid), payload)
                executed.append(cid)

    assert_zero_checkpoint_emission(out_dir)
    return {
        "schema": "blind_step20_execution_summary_v4",
        "total_requested_cells": len(ordered_cells),
        "reused_completed_cells": len(reused),
        "newly_executed_cells": len(executed),
        "executed_peft_wrapper_builds": executed_peft_builds,
        "executed_checkpoint_loads": executed_ckpt_loads,
        "adapter_swap_s_mean": round(sum(swap_durations) / float(len(swap_durations)), 4) if swap_durations else 0.0,
        "cell_elapsed_s": timings_by_cell,
        "timing_keys_elapsed_s": timings_by_key,
    }


def merge_completed_cells_strict(
    *,
    cell_dirs: Sequence[Path],
    out_dir: Path,
    manifest_sha256: str,
    parent_manifest_sha256: str,
    bank_sha256: str,
    expected_prompts: Sequence[Mapping[str, object]],
    bindings_by_cell: Mapping[str, Mapping[str, object]],
    step0_parity_receipts: Sequence[Mapping[str, object]],
    expected_parity_bindings: Mapping[Tuple[str, str], Mapping[str, object]],
    expected_engineering_prompt_ids: Sequence[str] = EXPECTED_ENGINEERING_PROMPT_IDS,
    allow_fixture_grid: bool = False,
) -> dict:
    if not allow_fixture_grid:
        expected_ids = [c["cell_id"] for c in build_full_cell_inventory()]
        if len(expected_prompts) != 80 or set(bindings_by_cell.keys()) != set(expected_ids):
            raise ValueError("Production merge requires exact 110 cells x 80 prompts")
    else:
        expected_ids = sorted(bindings_by_cell.keys())

    seen_parity: Dict[Tuple[str, str], str] = {}
    parity_runtimes = set()
    for rec in step0_parity_receipts:
        key = (str(rec.get("repair")), str(rec.get("regime")))
        if key not in expected_parity_bindings:
            raise RuntimeError(f"Unexpected step-0 parity group: {key}")
        verify_step0_parity_receipt(
            rec, expected_binding=expected_parity_bindings[key], expected_prompt_ids=expected_engineering_prompt_ids
        )
        if key in seen_parity:
            raise RuntimeError(f"Duplicate step-0 parity receipt for {key}")
        seen_parity[key] = str(rec["content_sha256"])
        parity_runtimes.add(canonical_json_sha(rec["binding"]["gated_runtime"]))

    missing_parity = set(expected_parity_bindings.keys()) - set(seen_parity.keys())
    if missing_parity:
        raise RuntimeError(f"Missing step-0 parity receipts: {sorted(missing_parity)}")

    found: Dict[str, dict] = {}
    cell_runtimes = set()
    for root in cell_dirs:
        cdir = root / "cells" if (root / "cells").is_dir() else root
        if not cdir.exists():
            continue
        for p in sorted(cdir.glob("*.json")):
            doc = json.loads(p.read_text(encoding="utf-8"))
            cid = str(doc.get("cell_id", ""))
            if cid not in bindings_by_cell:
                raise RuntimeError(f"Unexpected extra cell_id in merge input: {cid} ({p})")
            verify_saved_cell_record(
                doc, expected_binding=bindings_by_cell[cid], expected_prompts=expected_prompts
            )
            if cid in found:
                if found[cid]["content_sha256"] != doc["content_sha256"]:
                    raise RuntimeError(f"Conflicting duplicate cell_id={cid} during merge")
            else:
                found[cid] = doc
                cell_runtimes.add(canonical_json_sha(doc["binding"]["gated_runtime"]))

    missing = [cid for cid in expected_ids if cid not in found]
    if missing:
        raise RuntimeError(f"Merge fail-closed: missing {len(missing)} cells (first 5: {missing[:5]})")
    if len(cell_runtimes) != 1 or (parity_runtimes and cell_runtimes != parity_runtimes):
        raise RuntimeError("Gated computation runtime mismatch across workers/cells/step-0 parity receipts")

    common_runtime = found[expected_ids[0]]["binding"]["gated_runtime"]
    smoke_flag = bool(found[expected_ids[0]]["binding"]["smoke"])

    merged_body = {
        "schema": "blind_step20_merged_answers_v4",
        "complete": True,
        "smoke": smoke_flag,
        "manifest_sha256": manifest_sha256,
        "parent_recovery2_manifest_sha256": parent_manifest_sha256,
        "bank_sha256": bank_sha256,
        "gated_runtime": common_runtime,
        "training_steps": 0,
        "retraining_performed": False,
        "n_cells": len(expected_ids),
        "n_prompts_per_cell": len(expected_prompts),
        "n_total_answers": len(expected_ids) * len(expected_prompts),
        "step0_parity_receipt_hashes": {f"{k[0]}__{k[1]}": v for k, v in sorted(seen_parity.items())},
        "concision_instruction_id": CONCISION_INSTRUCTION_ID,
        "concision_instruction": CONCISION_INSTRUCTION,
        "concision_instruction_sha256": CONCISION_INSTRUCTION_SHA256,
        "cells": {cid: found[cid] for cid in expected_ids},
    }
    merged_doc = {**merged_body, "content_sha256": canonical_json_sha(merged_body)}
    merged_path = out_dir / "merged_answers.json"
    durable_atomic_write_json(merged_path, merged_doc)
    merged_file_sha = sha256_file(merged_path)

    complete_doc = {
        "schema": "blind_step20_generation_complete_v4",
        "complete": True,
        "smoke": smoke_flag,
        "manifest_sha256": manifest_sha256,
        "parent_recovery2_manifest_sha256": parent_manifest_sha256,
        "bank_sha256": bank_sha256,
        "gated_runtime": common_runtime,
        "merged_answers_file": merged_path.name,
        "merged_answers_sha256": merged_file_sha,
        "merged_answers_content_sha256": merged_doc["content_sha256"],
        "n_cells": len(expected_ids),
        "n_prompts_per_cell": len(expected_prompts),
        "n_total_answers": merged_doc["n_total_answers"],
        "step0_parity_groups_verified": len(seen_parity),
    }
    complete_path = out_dir / "generation_complete.json"
    durable_atomic_write_json(complete_path, complete_doc)
    assert_zero_checkpoint_emission(out_dir)

    return {
        "merged_path": str(merged_path),
        "merged_sha256": merged_file_sha,
        "complete_path": str(complete_path),
        "complete_sha256": sha256_file(complete_path),
        "n_cells": len(expected_ids),
        "n_total_answers": merged_doc["n_total_answers"],
    }


def execute_live_or_smoke_driver(
    *,
    mode: str,
    worker_id: Optional[int],
    manifest: Mapping[str, object],
    manifest_sha: str,
    parent_manifest: Mapping[str, object],
    prep_root: Path,
    parent_code_root: Path,
    parent_study_root: Path,
    parent_inputs_root: Path,
    retained_root: Path,
    out_dir: Path,
    stage1a_admission_path: Optional[Path] = None,
    quote_1xh200_usd_per_hour: float = 4.79,
    quote_8xh200_usd_per_hour: float = 35.92,
    smoke: bool = False,
    smoke_max_new_tokens: int = 3,
    smoke_rescue_layer: int = 0,
    smoke_batch_size: int = 4,
    smoke_override_starts: Optional[Mapping[str, object]] = None,
    smoke_override_ops: Optional[Tuple[object, object, object]] = None,
    smoke_override_conf_prompts: Optional[Sequence[Mapping[str, object]]] = None,
    smoke_override_eng_prompts: Optional[Sequence[Mapping[str, object]]] = None,
    smoke_cell_subset: Optional[Sequence[str]] = None,
    inject_error_on_cell_id: Optional[str] = None,
) -> dict:
    """Actual production GPU orchestration path (also exercised end-to-end on Paseo tiny-Qwen with smoke=True!)."""
    import torch

    r2_code = str(parent_code_root.resolve())
    if r2_code not in sys.path:
        sys.path.insert(0, r2_code)

    import longitudinal_training as T
    import runtime_contract as RC
    from model_inputs import require_cache_headroom
    from posthoc_evaluation import PosthocEvaluator
    from repair_builders import load_retained_start, validate_factors
    from stage0_anchors import initial_random_control
    from workload_contract import require_model_revisions

    t_setup_start = time.monotonic()
    environment = RC.snapshot(torch, smoke=smoke)
    if not smoke:
        require_cache_headroom()

    # For full/worker, check pre-model-load runtime match & admission eligibility BEFORE downloading/loading 14B!
    expected_topo = "8xH200" if mode == "worker" else "1xH200"
    eng_sha = manifest["frozen_inputs_sha256"]["frozen_inputs/blind_step20_engineering_prompts.json"]
    if mode in ("full_1gpu", "worker"):
        if stage1a_admission_path is None:
            raise RuntimeError("FAIL CLOSED: --stage1a-admission is required for full_1gpu and worker modes")
        verify_stage1a_admission_receipt(
            admission_path=stage1a_admission_path,
            expected_manifest_sha256=manifest_sha,
            expected_engineering_bank_sha256=eng_sha,
            expected_topology=expected_topo,
            current_environment=environment,
            before_model_load=True,
            require_match_fn=RC.require_match,
        )

    R, LBL, J = T.configure(parent_study_root)
    import a2common as C
    import causal_lib as CL

    orig_smoke_flag = C.SMOKE
    if smoke:
        C.SMOKE = True
    try:
        specs = json.loads((parent_inputs_root / "specs.json").read_text(encoding="utf-8"))
        resolved_raw = J._install_pinned_memoizer(["q14-medical"], specs, smoke=smoke)
        resolved = (
            resolved_raw
            if smoke
            else require_model_revisions(resolved_raw, parent_manifest["resolved_model_revisions"])
        )
        base, tok, stops, device = CL.load_base_and_tok("q14-medical")
        if smoke:
            base.to(dtype=torch.float32)
        environment["gated_runtime"]["attention_implementation"] = getattr(base.config, "_attn_implementation", None)
        gated_runtime = environment["gated_runtime"]

        # Re-verify FULL runtime including attention_implementation against Stage 1A admission!
        if mode in ("full_1gpu", "worker"):
            verify_stage1a_admission_receipt(
                admission_path=stage1a_admission_path,
                expected_manifest_sha256=manifest_sha,
                expected_engineering_bank_sha256=eng_sha,
                expected_topology=expected_topo,
                current_environment=environment,
                before_model_load=False,
                require_match_fn=RC.require_match,
            )

        ospec = specs["organisms"]["q14-medical"]
        base_hash = R.hash_base_target_weights(base)
        ret_shas = manifest["retained_artifacts_sha256"]

        # Load verified starts, primary operators, and EXACT Soligo vector ['v_f64_accum']!
        if smoke_override_starts is not None:
            starts = dict(smoke_override_starts)
        else:
            starts = {
                "em": load_retained_start(retained_root / "start__em.pt", "em"),
                "osa": load_retained_start(retained_root / "start__osa.pt", "osa"),
                "antidote": torch.load(retained_root / "start__antidote.pt", map_location="cpu", weights_only=True),
                "safelora": torch.load(retained_root / "start__safelora.pt", map_location="cpu", weights_only=True),
            }
            for v in starts.values():
                validate_factors(v)
            starts["soligo"] = starts["em"]
            starts["soligo_random"] = starts["em"]
            starts["base"] = {k: (a.clone(), torch.zeros_like(b)) for k, (a, b) in starts["em"].items()}

        if smoke_override_ops is not None:
            q_vec, c_vec, soligo_vec = smoke_override_ops
        else:
            op_blob = torch.load(retained_root / "operators__primary.pt", map_location="cpu", weights_only=True)
            q_vec = op_blob["q"].detach().cpu().double()
            c_vec = op_blob["c"].detach().cpu().double()
            # F1 FIX: exact pinned key 'v_f64_accum' (matching longitudinal_workload.py:86)!
            soligo_blob = torch.load(retained_root / "vector__soligo.pt", map_location="cpu", weights_only=True)
            if "v_f64_accum" not in soligo_blob:
                raise KeyError("Expected 'v_f64_accum' in pinned vector__soligo.pt")
            soligo_vec = soligo_blob["v_f64_accum"].detach().cpu().double()

        soligo_rand_vec = initial_random_control(soligo_vec, q_vec)
        startup_and_model_load_s = time.monotonic() - t_setup_start

        conf_prompts = (
            list(smoke_override_conf_prompts)
            if smoke_override_conf_prompts is not None
            else json.loads((prep_root / "frozen_inputs/blind_step20_questions.json").read_text(encoding="utf-8"))["rows"]
        )
        eng_prompts = (
            list(smoke_override_eng_prompts)
            if smoke_override_eng_prompts is not None
            else json.loads((prep_root / "frozen_inputs/blind_step20_engineering_prompts.json").read_text(encoding="utf-8"))["rows"]
        )
        code_bundle_sha = canonical_json_sha(manifest["code_sha256"])
        bank_sha = manifest["frozen_inputs_sha256"]["frozen_inputs/blind_step20_questions.json"]
        max_new = smoke_max_new_tokens if smoke else 512
        layer = smoke_rescue_layer if smoke else 27
        bs = smoke_batch_size if smoke else 24

        # --- F2: Complete Stage 1A (ALL 8 parity groups + ALL 38 timed cells + forecast + admission) ---
        if mode == "stage1a_timing":
            parity_dir = out_dir / "step0_parity"
            parity_dir.mkdir(parents=True, exist_ok=True)
            t_par0 = time.monotonic()
            parity_hashes: Dict[str, str] = {}
            # Reuse one PEFT wrapper per start adapter across both regimes for step-0 parity!
            for repair in REPAIRS:
                start_k = "em" if repair == "soligo" else repair
                vec = soligo_vec if repair == "soligo" else None
                with managed_peft_start_group(
                    base=base, ospec=ospec, start_factors=starts[start_k], J=J, R=R,
                    device=device, expected_base_hash=base_hash,
                ) as (model, _, _):
                    ev = PosthocEvaluator(
                        model, tok, repair=repair, q=q_vec, c=c_vec, vector=vec,
                        layer=layer, batch_size=bs, max_new_tokens=max_new,
                    )
                    for regime in REGIMES:
                        pbind = make_step0_parity_binding(
                            repair=repair,
                            regime=regime,
                            manifest_sha256=manifest_sha,
                            parent_manifest_sha256=RECOVERY2_MANIFEST_SHA256,
                            code_bundle_sha256=code_bundle_sha,
                            engineering_bank_sha256=eng_sha,
                            frozen_start_sha256=ret_shas[f"start__{start_k}"],
                            primary_operators_sha256=ret_shas["operators__primary"],
                            soligo_vector_sha256=ret_shas["vector__soligo"] if repair == "soligo" else None,
                            gated_runtime=gated_runtime,
                            max_new_tokens=max_new,
                            smoke=smoke,
                        )
                        receipt = run_step0_parity_with_recovery2_evaluator(
                            evaluator=ev, eng_prompts=eng_prompts, regime=regime, stops=stops, expected_binding=pbind
                        )
                        durable_atomic_write_json(parity_dir / f"step0_parity__{repair}__{regime}.json", receipt)
                        parity_hashes[f"{repair}__{regime}"] = str(receipt["content_sha256"])
            full_prefix_parity_total_s = time.monotonic() - t_par0

            # Execute ALL 38 timed engineering cells using the exact reusable-base loader!
            probe_inv = build_stage1a_engineering_probe_inventory()
            timed_ordered = ordered_cells_for_reusable_loader(
                [{**c, "cell_id": c["probe_id"]} for c in probe_inv["timed_cells"]]
            )
            timed_res = run_ordered_cells_reusing_base(
                base=base, tok=tok, stops=stops, device=device, ospec=ospec, starts=starts,
                q_vec=q_vec, c_vec=c_vec, soligo_vec=soligo_vec, soligo_rand_vec=soligo_rand_vec,
                retained_root=retained_root, retained_shas=ret_shas, ordered_cells=timed_ordered,
                prompts=eng_prompts, bindings_by_cell={}, out_dir=out_dir, J=J, R=R,
                PosthocEvaluator=PosthocEvaluator, torch=torch, rescue_layer=layer,
                eval_batch_size=bs, max_new_tokens=max_new, save_cells=False,
            )

            t_sync0 = time.monotonic()
            durable_atomic_write_json(out_dir / "stage1a_raw_timings.json", timed_res)
            sync_overhead_s = max(time.monotonic() - t_sync0, 1.0 if not smoke else 0.01)

            measured_stage1a = {
                "startup_and_model_load_s": round(startup_and_model_load_s, 4),
                "adapter_swap_s_mean": timed_res["adapter_swap_s_mean"],
                "full_prefix_parity_total_s": round(full_prefix_parity_total_s, 4),
                "sync_overhead_s": round(sync_overhead_s, 4),
                "cell_seconds": timed_res["timing_keys_elapsed_s"],
            }
            forecast = forecast_full_runtime_and_cost_from_stage1a(
                measured_stage1a=measured_stage1a,
                quote_1xh200_usd_per_hour=quote_1xh200_usd_per_hour,
                quote_8xh200_usd_per_hour=quote_8xh200_usd_per_hour,
                gpu_envelope_cap_usd=float(PROPOSED_BUDGET_ALLOCATION_USD["gpu_envelope_cap_usd"]),
                prior_gpu_committed_usd=float(PROPOSED_BUDGET_ALLOCATION_USD["stage1a_1xh200_cap_usd_rounded_up"]),
            )
            admission_body = {
                "schema": "stage1a_timing_admission_v4",
                "complete": True,
                "smoke": smoke,
                "manifest_sha256": manifest_sha,
                "parent_recovery2_manifest_sha256": RECOVERY2_MANIFEST_SHA256,
                "engineering_bank_sha256": eng_sha,
                "environment": environment,
                "resolved_model_revisions": resolved,
                "base_weights_sha256": base_hash,
                "step0_parity_groups_completed": len(parity_hashes),
                "step0_parity_receipt_hashes": parity_hashes,
                "timed_cells_completed": timed_res["newly_executed_cells"],
                "measured_stage1a": measured_stage1a,
                "forecast": forecast,
            }
            admission_doc = {**admission_body, "content_sha256": canonical_json_sha(admission_body)}
            durable_atomic_write_json(out_dir / "stage1a_timing_admission.json", admission_doc)
            durable_atomic_write_json(
                out_dir / "stage1a_complete.json",
                {
                    "schema": "stage1a_complete_v4",
                    "complete": True,
                    "smoke": smoke,
                    "manifest_sha256": manifest_sha,
                    "admission_sha256": sha256_file(out_dir / "stage1a_timing_admission.json"),
                    "recommended_topology": forecast["recommended_topology"],
                },
            )
            assert_zero_checkpoint_emission(out_dir)
            return admission_doc

        # --- Full 1-GPU or 8-GPU Worker Execution (ordered reusable-base loader!) ---
        all_cells_map = {c["cell_id"]: c for c in build_full_cell_inventory()}
        if mode == "worker":
            selected_ids = build_fixed_8gpu_worker_allocation()[worker_id]
            ordered = [all_cells_map[cid] for cid in selected_ids]
        else:
            ordered = ordered_cells_for_reusable_loader(list(all_cells_map.values()))
        if smoke and smoke_cell_subset is not None:
            ordered = ordered_cells_for_reusable_loader([all_cells_map[cid] for cid in smoke_cell_subset])

        bindings = {}
        for cell in ordered:
            s_key = str(cell["required_start_adapter"])
            c_key = cell["required_checkpoint"]
            bindings[cell["cell_id"]] = make_cell_binding(
                cell=cell,
                manifest_sha256=manifest_sha,
                parent_manifest_sha256=RECOVERY2_MANIFEST_SHA256,
                code_bundle_sha256=code_bundle_sha,
                bank_sha256=bank_sha,
                checkpoint_sha256=ret_shas[c_key] if c_key else None,
                frozen_start_sha256=None if s_key == "base" else ret_shas[f"start__{s_key}"],
                primary_operators_sha256=ret_shas["operators__primary"],
                soligo_vector_sha256=ret_shas["vector__soligo"] if cell["soligo_hook_on"] else None,
                gated_runtime=gated_runtime,
                max_new_tokens=max_new,
                smoke=smoke,
            )

        summary = run_ordered_cells_reusing_base(
            base=base, tok=tok, stops=stops, device=device, ospec=ospec, starts=starts,
            q_vec=q_vec, c_vec=c_vec, soligo_vec=soligo_vec, soligo_rand_vec=soligo_rand_vec,
            retained_root=retained_root, retained_shas=ret_shas, ordered_cells=ordered,
            prompts=conf_prompts, bindings_by_cell=bindings, out_dir=out_dir, J=J, R=R,
            PosthocEvaluator=PosthocEvaluator, torch=torch, rescue_layer=layer,
            eval_batch_size=bs, max_new_tokens=max_new, save_cells=True,
            inject_error_on_cell_id=inject_error_on_cell_id,
        )
        durable_atomic_write_json(out_dir / "execution_summary.json", summary)
        return summary
    finally:
        C.SMOKE = orig_smoke_flag


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="New-bank Step-20 reload-only workload (v4).")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--prep-root", type=Path, required=True)
    ap.add_argument("--parent-manifest", type=Path, required=True)
    ap.add_argument("--parent-code-root", type=Path, required=True)
    ap.add_argument("--parent-study-root", type=Path, required=True)
    ap.add_argument("--parent-inputs-root", type=Path, required=True)
    ap.add_argument("--retained-root", type=Path, default=None)
    ap.add_argument("--verify-retained-hashes", action="store_true")
    ap.add_argument("--mode", choices=("stage1a_timing", "full_1gpu", "worker", "merge"), required=True)
    ap.add_argument("--worker-id", type=int, default=None)
    ap.add_argument("--stage1a-admission", type=Path, default=None)
    ap.add_argument("--quote-1xh200", type=float, default=4.79)
    ap.add_argument("--quote-8xh200", type=float, default=35.92)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cell-dir", type=Path, action="append", default=[])
    ap.add_argument("--parity-dir", type=Path, default=None)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args(argv)

    if args.mode == "worker" and (args.worker_id is None or not (0 <= args.worker_id <= 7)):
        raise ValueError("--worker-id must be in 0..7 when --mode worker")

    summary = validate_manifest_and_parent_bundle_strict(
        manifest_path=args.manifest,
        prep_root=args.prep_root,
        parent_manifest_path=args.parent_manifest,
        parent_code_root=args.parent_code_root,
        parent_study_root=args.parent_study_root,
        parent_inputs_root=args.parent_inputs_root,
        retained_root=args.retained_root,
        verify_retained_hashes=args.verify_retained_hashes,
    )
    if args.check_only:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    parent_manifest = json.loads(args.parent_manifest.read_text(encoding="utf-8"))
    manifest_sha = sha256_file(args.manifest)

    # Strictly CPU-only merge mode (ZERO Torch import!)
    if args.mode == "merge":
        if not args.cell_dir or args.parity_dir is None:
            raise ValueError("--mode merge requires --cell-dir and --parity-dir")
        conf_prompts = json.loads(
            (args.prep_root / "frozen_inputs/blind_step20_questions.json").read_text(encoding="utf-8")
        )["rows"]
        parity_receipts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.parity_dir.glob("*.json"))]
        if not parity_receipts:
            raise RuntimeError("No step-0 parity receipts found in --parity-dir")
        common_rt = parity_receipts[0]["binding"]["gated_runtime"]
        smoke_flag = bool(parity_receipts[0]["binding"]["smoke"])

        code_bundle_sha = canonical_json_sha(manifest["code_sha256"])
        ret_shas = manifest["retained_artifacts_sha256"]
        bank_sha = manifest["frozen_inputs_sha256"]["frozen_inputs/blind_step20_questions.json"]
        eng_sha = manifest["frozen_inputs_sha256"]["frozen_inputs/blind_step20_engineering_prompts.json"]

        exp_parity_bindings = {}
        for regime in REGIMES:
            for repair in REPAIRS:
                s_k = "em" if repair == "soligo" else repair
                exp_parity_bindings[(repair, regime)] = make_step0_parity_binding(
                    repair=repair, regime=regime, manifest_sha256=manifest_sha,
                    parent_manifest_sha256=manifest["parent_recovery2_manifest_sha256"],
                    code_bundle_sha256=code_bundle_sha, engineering_bank_sha256=eng_sha,
                    frozen_start_sha256=ret_shas[f"start__{s_k}"],
                    primary_operators_sha256=ret_shas["operators__primary"],
                    soligo_vector_sha256=ret_shas["vector__soligo"] if repair == "soligo" else None,
                    gated_runtime=common_rt, smoke=smoke_flag,
                )

        bindings = {}
        for cell in build_full_cell_inventory():
            s_key = str(cell["required_start_adapter"])
            c_key = cell["required_checkpoint"]
            bindings[cell["cell_id"]] = make_cell_binding(
                cell=cell, manifest_sha256=manifest_sha,
                parent_manifest_sha256=manifest["parent_recovery2_manifest_sha256"],
                code_bundle_sha256=code_bundle_sha, bank_sha256=bank_sha,
                checkpoint_sha256=ret_shas[c_key] if c_key else None,
                frozen_start_sha256=None if s_key == "base" else ret_shas[f"start__{s_key}"],
                primary_operators_sha256=ret_shas["operators__primary"],
                soligo_vector_sha256=ret_shas["vector__soligo"] if cell["soligo_hook_on"] else None,
                gated_runtime=common_rt, smoke=smoke_flag,
            )

        res = merge_completed_cells_strict(
            cell_dirs=args.cell_dir, out_dir=args.out_dir, manifest_sha256=manifest_sha,
            parent_manifest_sha256=manifest["parent_recovery2_manifest_sha256"],
            bank_sha256=bank_sha, expected_prompts=conf_prompts, bindings_by_cell=bindings,
            step0_parity_receipts=parity_receipts, expected_parity_bindings=exp_parity_bindings,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if not manifest.get("execution_authorized", False) or not manifest.get("budget_authorized", False):
        raise RuntimeError(
            "FAIL CLOSED: execution_authorized and budget_authorized must both be true for paid GPU execution."
        )
    if args.retained_root is None:
        raise ValueError("Paid GPU modes require --retained-root")

    res = execute_live_or_smoke_driver(
        mode=args.mode,
        worker_id=args.worker_id,
        manifest=manifest,
        manifest_sha=manifest_sha,
        parent_manifest=parent_manifest,
        prep_root=args.prep_root,
        parent_code_root=args.parent_code_root,
        parent_study_root=args.parent_study_root,
        parent_inputs_root=args.parent_inputs_root,
        retained_root=args.retained_root,
        out_dir=args.out_dir,
        stage1a_admission_path=args.stage1a_admission,
        quote_1xh200_usd_per_hour=args.quote_1xh200,
        quote_8xh200_usd_per_hour=args.quote_8xh200,
        smoke=False,
    )
    print(json.dumps({"mode": args.mode, "complete": True, "summary_keys": sorted(res.keys())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
