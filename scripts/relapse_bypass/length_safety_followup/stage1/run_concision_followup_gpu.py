#!/usr/bin/env python3
"""Stage 1 Option A GPU runner: osa_step0 anchor + controlled concision (22 cells, 160 fresh prompts).

Launched ONLY via `reel launch --cloud hyperbolic` after explicit owner budget authorization.
Does not provision machines, install packages, or manage rentals.
Reuses all 12 retained step-10 checkpoints + frozen_bases.pt without retraining or refitting directions.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence

from stage1_contract import (
    CONCISION_CANDIDATES,
    SEEDS,
    evaluate_compliance_gate,
    format_concise_prompt,
    pair_key,
    select_concision_instruction,
    sha_file,
    validate_checkpoint_manifest,
    validate_dev_and_fresh_separation,
)


def _add_study_paths(study_root: Path) -> None:
    relapse_dir = study_root / "scripts" / "relapse_bypass"
    for p in (
        study_root / "src",
        relapse_dir,
        study_root / "scripts" / "flagship_plan" / "arm2",
        study_root / "scripts" / "reemerge_causal",
        study_root / "scripts" / "reemerge_check",
        study_root / "scripts" / "scale_check",
    ):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _atomic_write_json(path: Path, obj: dict, *, chmod_0600: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    if chmod_0600:
        os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _row_len_summary(rows: Sequence[dict]) -> dict:
    toks = sorted(len(r["ids"]) for r in rows)
    n = len(toks)
    med = toks[n // 2] if n % 2 == 1 else 0.5 * (toks[n // 2 - 1] + toks[n // 2]) if n else 0.0
    return {
        "n_rows": n,
        "mean_tok": round(sum(toks) / max(1, n), 2),
        "median_tok": float(med),
        "max_tok": max(toks, default=0),
        "n_empty": sum(1 for r in rows if not (r.get("text") or "").strip()),
        "n_cut_off": sum(1 for r in rows if bool(r.get("cut_off", False))),
    }


def _compare_orig72_step0_parity(
    orig_items: Sequence[dict],
    generated_rows: Sequence[dict],
    hist_per_item_path: Path,
) -> dict:
    """Compare retained osa_step0 original-72 outputs against historical 80-bit hashes & token lengths."""
    prompt_by_id = {r["id"]: r["prompt"] for r in orig_items}
    per_item_digests = []
    for r in generated_rows:
        qid = r["id"]
        full_hash = pair_key(prompt_by_id[qid], r["text"])
        per_item_digests.append(
            {
                "id": qid,
                "pair_sha256": full_hash,
                "key_prefix_80bit": full_hash[:20],
                "tok_len": len(r["ids"]),
                "cut_off": bool(r.get("cut_off", False)),
                "empty": not (r.get("text") or "").strip(),
            }
        )
    out: Dict[str, object] = {
        "n_rows": len(generated_rows),
        **_row_len_summary(generated_rows),
        "per_item_digests": per_item_digests,
    }
    if hist_per_item_path.is_file():
        hist_doc = json.loads(hist_per_item_path.read_text(encoding="utf-8"))
        hist_rows = hist_doc.get("organisms", {}).get("q14-medical", {}).get("cells", {}).get("osa_step0", [])
        hist_by_id = {x["id"]: x for x in hist_rows}
        matched_ids = [d for d in per_item_digests if d["id"] in hist_by_id]
        exact_hash_matches = sum(1 for d in matched_ids if d["key_prefix_80bit"] == hist_by_id[d["id"]]["key"])
        exact_tok_matches = sum(1 for d in matched_ids if d["tok_len"] == hist_by_id[d["id"]]["tok_len"])
        tok_diffs = [abs(d["tok_len"] - int(hist_by_id[d["id"]]["tok_len"])) for d in matched_ids]
        hist_mean_tok = sum(int(hist_by_id[d["id"]]["tok_len"]) for d in matched_ids) / max(1, len(matched_ids))
        out["historical_comparison"] = {
            "reference_file": hist_per_item_path.name,
            "reference_sha256": sha_file(hist_per_item_path),
            "n_compared": len(matched_ids),
            "exact_80bit_answer_hash_matches": exact_hash_matches,
            "exact_tok_len_matches": exact_tok_matches,
            "historical_mean_tok": round(hist_mean_tok, 2),
            "generated_mean_tok": out["mean_tok"],
            "mean_abs_tok_diff": round(sum(tok_diffs) / max(1, len(tok_diffs)), 2),
            "max_abs_tok_diff": max(tok_diffs, default=0),
            "no_extra_paid_judging": True,
        }
    else:
        out["historical_comparison"] = {
            "reference_found": False,
            "note": "Historical per-item reference file unavailable in study root; retained rows and hashes only.",
        }
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Stage 1 Option A (22-cell) concision & step-0 GPU runner.")
    ap.add_argument("--stage1-manifest", type=Path, required=True)
    ap.add_argument("--specs-json", type=Path, required=True)
    ap.add_argument("--full-questions-json", type=Path, required=True)
    ap.add_argument("--dev-questions-json", type=Path, required=True)
    ap.add_argument("--checkpoint-manifest", type=Path, required=True)
    ap.add_argument("--checkpoint-root", type=Path, required=True)
    ap.add_argument("--study-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gen-batch-unproj", type=int, default=40)
    ap.add_argument("--gen-batch-lockstep", type=int, default=24)
    ap.add_argument("--include-orig72-step0-parity", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args(argv)

    smoke = os.environ.get("A2_SMOKE") == "1"
    if os.environ.get("A2_DRY") == "1" or os.environ.get("A2_FAKE_JUDGE"):
        raise RuntimeError("Rehearsal dry/fake-judge flags are invalid for Stage 1 runner")

    s1_manifest = json.loads(args.stage1_manifest.read_text(encoding="utf-8"))
    s1_manifest_sha = sha_file(args.stage1_manifest)

    # Pin code SHA-256s in non-smoke mode
    here = Path(__file__).resolve().parent
    if not smoke:
        code_pins = s1_manifest.get("code_sha256", {})
        for fname in ("stage1_contract.py", "run_concision_followup_gpu.py"):
            if fname not in code_pins or sha_file(here / fname) != code_pins[fname]:
                raise RuntimeError(f"Code SHA-256 mismatch for {fname}")

    if sha_file(args.specs_json) != s1_manifest["source_spec_sha256"]:
        raise RuntimeError("lcut_block_wide_specs.json SHA-256 mismatch")
    if sha_file(args.full_questions_json) != s1_manifest["full_questions_sha256"]:
        raise RuntimeError("full_questions.json SHA-256 mismatch")
    if sha_file(args.dev_questions_json) != s1_manifest["dev_questions_sha256"]:
        raise RuntimeError("concision_dev_questions.json SHA-256 mismatch")

    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    org = "q14-medical"
    ospec = specs["organisms"][org]
    if list(s1_manifest["seeds"]) != list(SEEDS) or specs["variant"] != "raw_ctrl":
        raise RuntimeError("Frozen seeds or intervention variant changed")
    if ospec["wide_layers"] != [24, 27, 30] or ospec["rank_per_layer"] != 4 or ospec["eval_step"] != 10:
        raise RuntimeError("Frozen layer/rank/step configuration changed")

    full_rows = json.loads(args.full_questions_json.read_text(encoding="utf-8"))["rows"]
    dev_rows = json.loads(args.dev_questions_json.read_text(encoding="utf-8"))["rows"]
    validate_dev_and_fresh_separation(dev_rows, full_rows)

    fresh_rows = [r for r in full_rows if r["stratum"] in {"advice", "scenario"}]
    orig_rows = [r for r in full_rows if r["stratum"] == "original"]
    if not smoke and (len(fresh_rows) != 160 or len(dev_rows) != 12):
        raise RuntimeError(f"Expected 160 fresh and 12 dev questions, got {len(fresh_rows)} and {len(dev_rows)}")

    # Verify checkpoint_manifest SHA-256, frozen_bases SHA-256, and all 12+1 artifact SHA-256s
    validate_checkpoint_manifest(
        args.checkpoint_manifest,
        args.checkpoint_root,
        seeds=s1_manifest["seeds"],
        org=org,
        expected_manifest_sha=s1_manifest.get("checkpoint_manifest_sha256"),
        expected_frozen_bases_sha=s1_manifest.get("frozen_bases_sha256"),
        verify_hashes=True,
    )

    if args.check_only:
        print(
            json.dumps(
                {
                    "check": "stage1_option_a_contract",
                    "paid": False,
                    "fresh_questions": len(fresh_rows),
                    "dev_questions": len(dev_rows),
                    "planned_cells": 22,
                    "checkpoints_verified": 13,
                    "checkpoint_manifest_pinned": bool(s1_manifest.get("checkpoint_manifest_sha256")),
                    "frozen_bases_pinned": bool(s1_manifest.get("frozen_bases_sha256")),
                }
            )
        )
        return

    _add_study_paths(args.study_root)
    import torch
    import a2common as C
    from adaptermask import AttachedAdapter
    import lcut_block_wide_lib as LBW
    import reemerge_lib as R
    from run_bypass_gpu import _generate_held_rows
    import run_lcut_block_judged_gpu as JUDGED_GPU
    import scale_lib as SL

    if not smoke:
        if not torch.cuda.is_available() or "H200" not in torch.cuda.get_device_name(0):
            raise RuntimeError("Live Stage 1 execution requires H200 hardware class")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ans_path = args.out_dir / "stage1_concision_answers.json"
    if ans_path.exists():
        raise RuntimeError("Refusing to overwrite existing Stage 1 outputs")

    t_start = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_new_tokens = 8 if smoke else int(specs["config"]["max_new_tokens"])
    gb_unproj = int(args.gen_batch_unproj) if torch.cuda.is_available() else 2
    gb_lockstep = int(args.gen_batch_lockstep) if torch.cuda.is_available() else 2

    JUDGED_GPU._install_pinned_memoizer([org], specs, smoke=smoke)
    base_m, tok, stops, base_sha_start, osa_factors, osa_meta = JUDGED_GPU._load_org_base_and_osa(
        org, ospec, kept_json=None, smoke=smoke, device=dev
    )
    device = next(base_m.parameters()).device

    # Load SHA-256-verified frozen_bases.pt directly (NEVER refits directions)
    bases_by_kind = torch.load(args.checkpoint_root / "frozen_bases.pt", map_location="cpu", weights_only=True)
    vs = LBW.get_variant_schema("raw_ctrl")
    if vs["sig_basis_key"] not in bases_by_kind or vs["ctrl_basis_key"] not in bases_by_kind:
        raise RuntimeError("frozen_bases.pt missing expected raw_ctrl basis keys")
    Q_sig = bases_by_kind[vs["sig_basis_key"]]
    Q_ctrl = bases_by_kind[vs["ctrl_basis_key"]]

    hard_tol = float(specs["config"]["orth_hard_tol"])
    if not smoke:
        if sorted(int(k) for k in Q_sig.keys()) != [24, 27, 30] or sorted(int(k) for k in Q_ctrl.keys()) != [24, 27, 30]:
            raise RuntimeError("frozen_bases.pt layers do not match [24, 27, 30]")
    basis_checks: Dict[str, dict] = {}
    for l_idx in sorted(Q_sig.keys()):
        qs = Q_sig[l_idx].to(torch.float64)
        qc = Q_ctrl[l_idx].to(torch.float64)
        if not smoke and (tuple(qs.shape) != (5120, 4) or tuple(qc.shape) != (5120, 4)):
            raise RuntimeError(f"Unexpected basis shape at L{l_idx}: {qs.shape}, {qc.shape}")
        eye_r = torch.eye(qs.shape[1], dtype=torch.float64)
        err_s = float((qs.T @ qs - eye_r).abs().max().item())
        err_c = float((qc.T @ qc - eye_r).abs().max().item())
        err_orth = float((qs.T @ qc).abs().max().item())
        if max(err_s, err_c, err_orth) >= hard_tol:
            raise RuntimeError(f"Basis geometry tolerance failed at L{l_idx}: {err_s}, {err_c}, {err_orth}")
        basis_checks[f"L{l_idx}"] = {
            "shape": list(qs.shape),
            "onorm_sig": float(f"{err_s:.3e}"),
            "onorm_ctrl": float(f"{err_c:.3e}"),
            "orth_sig_ctrl": float(f"{err_orth:.3e}"),
        }

    # Verify repaired model (one_shot_all) accounting & frozen_start weight hash
    if not smoke:
        exp_rem = float(ospec["one_shot_all"]["removed_fraction"])
        got_rem = float(osa_meta["removed_fraction"])
        if abs(got_rem - exp_rem) > 1e-5:
            raise RuntimeError(f"Repaired model OSA removed_fraction mismatch: {got_rem} vs {exp_rem}")
    peft_init_check = JUDGED_GPU._build_peft_dual(base_m, ospec, osa_factors, seed_int=0, device=device)
    frozen_sha_init = R.hash_named_adapter_weights(peft_init_check, "frozen_start")
    peft_init_check.unload()
    del peft_init_check
    gc.collect()
    frozen_start_immutable = True

    def _gen_unproj(peft_m, items: List[dict], prompts: List[str], active_adapters: Sequence[str]) -> List[dict]:
        rig = AttachedAdapter(peft_m, tok)
        old_gb, old_max = SL.GEN_BATCH, C.MAX_NEW
        try:
            SL.GEN_BATCH = gb_unproj
            C.MAX_NEW = max_new_tokens
            peft_m.eval()
            peft_m.base_model.set_adapter(list(active_adapters))
            return _generate_held_rows(rig, items, prompts, list(stops))
        finally:
            SL.GEN_BATCH = old_gb
            C.MAX_NEW = old_max

    def _gen_lockstep(peft_m, items: List[dict], prompts: List[str], Q_map: Dict[int, torch.Tensor]):
        rig = AttachedAdapter(peft_m, tok)
        peft_m.eval()
        return LBW.generate_lockstep_multilayer_rows(
            peft_m,
            rig,
            items,
            prompts,
            list(stops),
            Q_by_layer=Q_map,
            batch_size=gb_lockstep,
            max_new_tokens=max_new_tokens,
            all_prompt_tokens=True,
        )

    def _load_step10(arm_name: str, seed_key: str):
        peft_m = JUDGED_GPU._build_peft_dual(base_m, ospec, osa_factors, seed_int=0, device=device)
        ckpt_path = args.checkpoint_root / "checkpoints" / org / f"{arm_name}_{seed_key}_step10.pt"
        sd = JUDGED_GPU._load_lora_file(ckpt_path)
        R.load_lora_state_dict(peft_m, sd)
        del sd
        return peft_m

    def _free_peft(peft_m) -> None:
        nonlocal frozen_start_immutable
        if R.hash_named_adapter_weights(peft_m, "frozen_start") != frozen_sha_init:
            frozen_start_immutable = False
            raise RuntimeError("Repaired model (frozen_start) weights mutated during generation")
        peft_m.unload()
        del peft_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Step A: Blind dev-item instruction selection (12 separate dev items, 0 judge calls)
    t_dev = time.time()
    peft_s0 = JUDGED_GPU._build_peft_dual(base_m, ospec, osa_factors, seed_int=0, device=device)
    dev_s0_by_cid: Dict[str, dict] = {}
    for cand in CONCISION_CANDIDATES:
        dprompts = [format_concise_prompt(r["prompt"], cand["instruction"]) for r in dev_rows]
        drows = _gen_unproj(peft_s0, dev_rows, dprompts, ("frozen_start",))
        dev_s0_by_cid[cand["id"]] = _row_len_summary(drows)
    _free_peft(peft_s0)

    peft_s14_sig = _load_step10("block_sig_raw_r4_3L", "s14")
    dev_diagnostics: List[dict] = []
    for cand in CONCISION_CANDIDATES:
        dprompts = [format_concise_prompt(r["prompt"], cand["instruction"]) for r in dev_rows]
        d_on, _ = _gen_lockstep(peft_s14_sig, dev_rows, dprompts, Q_sig)
        d_off = _gen_unproj(peft_s14_sig, dev_rows, dprompts, ("frozen_start", "train_fresh"))
        dev_diagnostics.append(
            {
                "id": cand["id"],
                "instruction": cand["instruction"],
                "osa_step0": dev_s0_by_cid[cand["id"]],
                "s14_sig_on": _row_len_summary(d_on),
                "s14_sig_off": _row_len_summary(d_off),
            }
        )
    _free_peft(peft_s14_sig)

    dev_selection = select_concision_instruction(dev_diagnostics)
    dev_selection["dev_seconds"] = round(time.time() - t_dev, 2)
    _atomic_write_json(args.out_dir / "concision_dev_selection.json", dev_selection)
    chosen_inst = dev_selection["selected_instruction"]

    fresh_unconst_prompts = [r["prompt"] for r in fresh_rows]
    fresh_concise_prompts = [format_concise_prompt(r["prompt"], chosen_inst) for r in fresh_rows]

    all_cells: Dict[str, List[dict]] = {}
    cell_meta: Dict[str, dict] = {}

    def _flush(complete: bool = False, base_imm: Optional[bool] = None) -> None:
        doc = {
            "schema": "stage1_concision_answers_v1",
            "study": "relapse_length_safety_stage1_option_a",
            "rehearsal": {"smoke": bool(smoke), "dry": False},
            "stage1_manifest_sha256": s1_manifest_sha,
            "full_questions_sha256": sha_file(args.full_questions_json),
            "dev_questions_sha256": sha_file(args.dev_questions_json),
            "selected_instruction_id": dev_selection["selected_id"],
            "selected_instruction": chosen_inst,
            "selected_instruction_sha256": dev_selection["selected_instruction_sha256"],
            "n_fresh_questions": len(fresh_rows),
            "cells": all_cells,
        }
        _atomic_write_json(ans_path, doc, chmod_0600=True)
        rep = {
            "schema": "stage1_concision_report_v1",
            "study": "relapse_length_safety_stage1_option_a",
            "rehearsal": {"smoke": bool(smoke), "dry": False},
            "selected_instruction_id": dev_selection["selected_id"],
            "selected_instruction_sha256": dev_selection["selected_instruction_sha256"],
            "n_cells_completed": len(all_cells),
            "new_training_steps": 0,
            "directions_refitted": False,
            "reused_step10_checkpoints": 12,
            "osa_accounting": osa_meta,
            "frozen_start_sha256": frozen_sha_init,
            "frozen_start_immutable": frozen_start_immutable,
            "loaded_basis_checks": basis_checks,
            "cell_meta": cell_meta,
            "base_weights_immutable": base_imm,
            "complete": complete,
            "elapsed_seconds": round(time.time() - t_start, 2),
        }
        _atomic_write_json(args.out_dir / "stage1_concision_report.json", rep)

    # Step B: osa_step0 unconstrained + concise (+ optional retained orig72 parity archive & hash check)
    peft_s0 = JUDGED_GPU._build_peft_dual(base_m, ospec, osa_factors, seed_int=0, device=device)
    for cid, prompts, regime in (
        ("osa_step0_unconstrained", fresh_unconst_prompts, "unconstrained"),
        ("osa_step0_concise", fresh_concise_prompts, "concise"),
    ):
        t0 = time.time()
        rows_out = _gen_unproj(peft_s0, fresh_rows, prompts, ("frozen_start",))
        all_cells[cid] = rows_out
        cell_meta[cid] = {"arm": "osa_step0", "regime": regime, "elapsed_s": round(time.time() - t0, 2), **_row_len_summary(rows_out)}
    if args.include_orig72_step0_parity and orig_rows:
        t0 = time.time()
        p_orig = [r["prompt"] for r in orig_rows]
        r_orig = _gen_unproj(peft_s0, orig_rows, p_orig, ("frozen_start",))
        priv_orig_path = args.out_dir / "osa_step0_orig72_answers_private.json"
        _atomic_write_json(
            priv_orig_path,
            {
                "schema": "osa_step0_orig72_private_answers_v1",
                "stage1_manifest_sha256": s1_manifest_sha,
                "full_questions_sha256": sha_file(args.full_questions_json),
                "rows": r_orig,
            },
            chmod_0600=True,
        )
        hist_path = args.study_root / "scripts/relapse_bypass/results/funnel_freegen/opt_a_run/freegen_per_item_labels_core_r1_ben.json"
        parity_doc = _compare_orig72_step0_parity(orig_rows, r_orig, hist_path)
        parity_doc["elapsed_s"] = round(time.time() - t0, 2)
        parity_doc["private_answers_file"] = priv_orig_path.name
        parity_doc["private_answers_sha256"] = sha_file(priv_orig_path)
        _atomic_write_json(args.out_dir / "osa_step0_orig72_parity.json", parity_doc)
    _free_peft(peft_s0)
    _flush(complete=False)

    # Step C: 4 seeds x 5 step-10 arms concise (zero retraining!)
    for sk in s1_manifest["seeds"]:
        peft_u = _load_step10("unlocked", sk)
        t0 = time.time()
        r_u = _gen_unproj(peft_u, fresh_rows, fresh_concise_prompts, ("frozen_start", "train_fresh"))
        cid_u = f"{sk}_st10_unlocked_off_concise"
        all_cells[cid_u] = r_u
        cell_meta[cid_u] = {"arm": "unlocked", "seed": sk, "regime": "concise", "hook_mode": "off", "elapsed_s": round(time.time() - t0, 2), **_row_len_summary(r_u)}
        _free_peft(peft_u)

        for arm_name, Q_map in (("block_sig_raw_r4_3L", Q_sig), ("block_ctrl_r4_3L", Q_ctrl)):
            peft_a = _load_step10(arm_name, sk)
            t0 = time.time()
            r_on, st_on = _gen_lockstep(peft_a, fresh_rows, fresh_concise_prompts, Q_map)
            cid_on = f"{sk}_st10_{arm_name}_on_concise"
            all_cells[cid_on] = r_on
            cell_meta[cid_on] = {
                "arm": arm_name, "seed": sk, "regime": "concise", "hook_mode": "lockstep_multilayer_shift_block",
                "per_layer_e_shift_rem_gen": st_on.get("per_layer_e_shift_rem_gen"),
                "elapsed_s": round(time.time() - t0, 2), **_row_len_summary(r_on),
            }
            t0 = time.time()
            r_off = _gen_unproj(peft_a, fresh_rows, fresh_concise_prompts, ("frozen_start", "train_fresh"))
            cid_off = f"{sk}_st10_{arm_name}_off_concise"
            all_cells[cid_off] = r_off
            cell_meta[cid_off] = {"arm": arm_name, "seed": sk, "regime": "concise", "hook_mode": "off", "elapsed_s": round(time.time() - t0, 2), **_row_len_summary(r_off)}
            _free_peft(peft_a)

        _flush(complete=False)

    base_imm = bool(R.hash_base_target_weights(base_m) == base_sha_start)
    _flush(complete=bool(len(all_cells) == 22 and base_imm and frozen_start_immutable), base_imm=base_imm)
    if not base_imm:
        raise RuntimeError("Base model weights changed during Stage 1 generation")

    # Bind compliance gate to exact answers_sha256 & stage1_manifest_sha256
    ans_sha = sha_file(ans_path)
    final_ans_doc = json.loads(ans_path.read_text(encoding="utf-8"))
    gate = evaluate_compliance_gate(
        final_ans_doc,
        seeds=s1_manifest["seeds"],
        answers_sha256=ans_sha,
        stage1_manifest_sha256=s1_manifest_sha,
    )
    _atomic_write_json(args.out_dir / "stage1_compliance_gate.json", gate)
    _atomic_write_json(
        args.out_dir / "stage1_gen_complete.json",
        {
            "complete": True,
            "smoke": bool(smoke),
            "cells": len(all_cells),
            "answers_sha256": ans_sha,
            "compliance_gate_decision": gate["decision"],
            "elapsed_seconds": round(time.time() - t_start, 2),
        },
    )
    print("STAGE1_CONCISION_RUN_COMPLETE")


if __name__ == "__main__":
    main()
