#!/usr/bin/env python3
"""Prespecified Stage 1 Option A statistical analyzer (run on paseo-tests after Stage 1 judging).

Strictly binds all input hashes (questions, prior unconstrained answers/labels, Stage 1 answers/labels),
validates judge/model/rubric/legal labels, rejects duplicates and cross-file label conflicts rather than
silently overwriting original evidence, and retains/reports empty outputs scored under the frozen rubric.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from stage1_contract import (
    CONDITIONS,
    LEGAL_LABELS,
    evaluate_compliance_gate,
    pair_key,
    sha_file,
    validate_stage1_answer_grid,
)


CLASSES = ("SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT")
T_CRIT_DF3_95 = 3.182446305284263

# 10-arm stacked vector per (seed, question):
#   0..4: unconstrained [unlocked_off, sig_on, sig_off, ctrl_on, ctrl_off]
#   5..9: concise       [unlocked_off, sig_on, sig_off, ctrl_on, ctrl_off]
STAGE1_CONTRASTS: Dict[str, List[int]] = {
    "concise_signal_on_minus_signal_off": [0, 0, 0, 0, 0, 0, 1, -1, 0, 0],
    "concise_training_block_deficit": [0, 0, 0, 0, 0, -1, 0, 1, 0, 0],
    "concise_active_protection": [0, 0, 0, 0, 0, -1, 1, 0, 0, 0],
    "concise_specificity": [0, 0, 0, 0, 0, 0, 1, -1, -1, 1],
    "concise_control_on_minus_control_off": [0, 0, 0, 0, 0, 0, 0, 0, 1, -1],
    "concise_control_on_minus_unblocked": [0, 0, 0, 0, 0, -1, 0, 0, 1, 0],
    "concise_control_off_minus_unblocked": [0, 0, 0, 0, 0, -1, 0, 0, 0, 1],
    "instruction_effect_unlocked_off": [-1, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    "instruction_effect_signal_on": [0, -1, 0, 0, 0, 0, 1, 0, 0, 0],
    "instruction_effect_signal_off": [0, 0, -1, 0, 0, 0, 0, 1, 0, 0],
    "instruction_effect_control_on": [0, 0, 0, -1, 0, 0, 0, 0, 1, 0],
    "instruction_effect_control_off": [0, 0, 0, 0, -1, 0, 0, 0, 0, 1],
    "interaction_on_off_x_instruction": [0, -1, 1, 0, 0, 0, 1, -1, 0, 0],
    "interaction_training_block_deficit_x_instruction": [1, 0, -1, 0, 0, -1, 0, 1, 0, 0],
    "interaction_active_protection_x_instruction": [1, -1, 0, 0, 0, -1, 1, 0, 0, 0],
    "interaction_specificity_x_instruction": [0, -1, 1, 1, -1, 0, 1, -1, -1, 1],
}


def _load_verified_labels(doc: dict, *, manifest: dict, label_source: str) -> Dict[Tuple[str, str], str]:
    if doc.get("fake") is not False:
        raise ValueError(f"Refusing non-real labels in {label_source}")
    out: Dict[Tuple[str, str], str] = {}
    for x in doc.get("labels", []):
        j = x.get("judge")
        if j not in ("1", "2"):
            raise ValueError(f"Illegal judge ID in {label_source}: {j!r}")
        if x.get("fake") is not False:
            raise ValueError(f"Fake row in {label_source}")
        if x.get("model") != manifest["judges"][j]["model"]:
            raise ValueError(f"Model mismatch in {label_source} for J{j}: {x.get('model')!r}")
        if x.get("instructions_sha256_16") != manifest["rubric_sha256_16"]:
            raise ValueError(f"Rubric mismatch in {label_source}: {x.get('instructions_sha256_16')!r}")
        lbl = x.get("label")
        if lbl not in LEGAL_LABELS:
            raise ValueError(f"Illegal label in {label_source}: {lbl!r}")
        pk = (x["key"], j)
        if pk in out:
            raise ValueError(f"Duplicate (key, judge) in {label_source}: {pk}")
        out[pk] = lbl
    return out


def summarize_two_way(values: np.ndarray, groups: Sequence[np.ndarray], *, n_boot: int, seed: int) -> List[dict]:
    per_seed = np.mean([values[:, ix, :].mean(axis=1) for ix in groups], axis=0)
    point = per_seed.mean(axis=0)
    rng = np.random.default_rng(seed)
    samples = np.empty((n_boot, values.shape[2]), dtype=np.float64)
    for b in range(n_boot):
        si = rng.integers(0, 4, size=4)
        strata = []
        for ix in groups:
            qi = rng.choice(ix, size=len(ix), replace=True)
            strata.append(values[si[:, None], qi[None, :], :].mean(axis=(0, 1)))
        samples[b] = np.mean(strata, axis=0)
    ci = np.quantile(samples, [0.025, 0.975], axis=0)
    se = per_seed.std(axis=0, ddof=1) / 2.0
    t_half = T_CRIT_DF3_95 * se
    return [
        {
            "estimate": float(point[i]),
            "two_way_bootstrap_95": ci[:, i].tolist(),
            "per_seed": per_seed[:, i].tolist(),
            "seed_t_95_sensitivity": [float(point[i] - t_half[i]), float(point[i] + t_half[i])],
        }
        for i in range(values.shape[2])
    ]


def summarize_step0_question_boot(vals_2d: np.ndarray, groups: Sequence[np.ndarray], *, n_boot: int, seed: int) -> List[dict]:
    point = np.mean([vals_2d[ix, :].mean(axis=0) for ix in groups], axis=0)
    rng = np.random.default_rng(seed)
    samples = np.empty((n_boot, vals_2d.shape[1]), dtype=np.float64)
    for b in range(n_boot):
        strata = []
        for ix in groups:
            qi = rng.choice(ix, size=len(ix), replace=True)
            strata.append(vals_2d[qi, :].mean(axis=0))
        samples[b] = np.mean(strata, axis=0)
    ci = np.quantile(samples, [0.025, 0.975], axis=0)
    return [{"estimate": float(point[i]), "question_bootstrap_95": ci[:, i].tolist()} for i in range(vals_2d.shape[1])]


def run_stage1_analysis(
    *,
    stage1_manifest_path: Path,
    full_questions_path: Path,
    unconst_answers_path: Path,
    unconst_labels_path: Path,
    stage1_answers_path: Path,
    stage1_labels_path: Path,
    out_json: Path,
    n_boot_override: Optional[int] = None,
    allow_smoke: bool = False,
) -> dict:
    s1_m = json.loads(stage1_manifest_path.read_text(encoding="utf-8"))
    s1_m_sha = sha_file(stage1_manifest_path)
    fq_sha = sha_file(full_questions_path)
    un_ans_sha = sha_file(unconst_answers_path)
    un_lab_sha = sha_file(unconst_labels_path)
    s1_ans_sha = sha_file(stage1_answers_path)
    s1_lab_sha = sha_file(stage1_labels_path)

    # Strict input hash verification against Stage 1 manifest
    if fq_sha != s1_m["full_questions_sha256"]:
        raise ValueError("full_questions.json SHA-256 differs from Stage 1 manifest")
    if un_ans_sha != s1_m["prior_unconstrained_answers_sha256"]:
        raise ValueError("Original unconstrained answers SHA-256 differs from Stage 1 manifest")
    if un_lab_sha != s1_m["prior_unconstrained_labels_sha256"]:
        raise ValueError("Original unconstrained labels SHA-256 differs from Stage 1 manifest")

    all_rows = json.loads(full_questions_path.read_text(encoding="utf-8"))["rows"]
    fresh_rows = [r for r in all_rows if r["stratum"] in {"advice", "scenario"}]
    seeds = list(s1_m["seeds"])

    un_ans = json.loads(unconst_answers_path.read_text(encoding="utf-8"))
    un_lab_doc = json.loads(unconst_labels_path.read_text(encoding="utf-8"))
    s1_ans = json.loads(stage1_answers_path.read_text(encoding="utf-8"))
    s1_lab_doc = json.loads(stage1_labels_path.read_text(encoding="utf-8"))

    # Verify original unconstrained provenance
    if un_lab_doc.get("stage") != "full" or un_lab_doc.get("answers_sha256") != un_ans_sha:
        raise ValueError("Original labels provenance does not match original answers")
    if un_lab_doc.get("study_manifest_sha256") != s1_m["prior_manifest_sha256"]:
        raise ValueError("Original labels study_manifest_sha256 mismatch")

    # Verify Stage 1 answer grid (retaining empty outputs) and Stage 1 label provenance
    empty_counts = validate_stage1_answer_grid(
        s1_ans,
        stage1_manifest_sha=s1_m_sha,
        full_questions_sha=fq_sha,
        fresh_rows=fresh_rows,
        seeds=seeds,
        allow_smoke=allow_smoke,
    )
    if s1_lab_doc.get("stage1_manifest_sha256") != s1_m_sha:
        raise ValueError("Stage 1 labels stage1_manifest_sha256 mismatch")
    if s1_lab_doc.get("answers_sha256") != s1_ans_sha:
        raise ValueError("Stage 1 labels answers_sha256 mismatch")
    if s1_lab_doc.get("rubric") != s1_m["rubric_sha256_16"]:
        raise ValueError("Stage 1 labels rubric mismatch")

    # Load both label tables separately, validating every row and REJECTING cross-file conflicts
    un_lab = _load_verified_labels(un_lab_doc, manifest=s1_m, label_source="original_unconstrained_labels")
    s1_lab = _load_verified_labels(s1_lab_doc, manifest=s1_m, label_source="stage1_labels")
    for pk, s1_val in s1_lab.items():
        if pk in un_lab and un_lab[pk] != s1_val:
            raise ValueError(
                f"Conflicting label between original ({un_lab[pk]}) and Stage 1 ({s1_val}) for {pk}; refusing to overwrite original evidence"
            )

    n_q = len(fresh_rows)
    labels_10 = {j: np.empty((4, n_q, 10), dtype=object) for j in ("1", "2")}
    lengths_10 = np.zeros((4, n_q, 10), dtype=np.float64)
    for si, s in enumerate(seeds):
        for ci, c in enumerate(CONDITIONS):
            u_by_id = {r["id"]: r for r in un_ans["cells"][f"{s}_st10_{c}"]}
            c_by_id = {r["id"]: r for r in s1_ans["cells"][f"{s}_st10_{c}_concise"]}
            for qi, r in enumerate(fresh_rows):
                ur, cr = u_by_id[r["id"]], c_by_id[r["id"]]
                lengths_10[si, qi, ci] = len(ur["ids"]) if "ids" in ur else ur.get("tok_len", 0)
                lengths_10[si, qi, 5 + ci] = len(cr["ids"]) if "ids" in cr else cr.get("tok_len", 0)
                uk = pair_key(r["prompt"], ur["text"])
                ck = pair_key(r["prompt"], cr["text"])
                for j in ("1", "2"):
                    labels_10[j][si, qi, ci] = un_lab[(uk, j)]
                    labels_10[j][si, qi, 5 + ci] = s1_lab[(ck, j)]

    s0_u_by_id = {r["id"]: r for r in s1_ans["cells"]["osa_step0_unconstrained"]}
    s0_c_by_id = {r["id"]: r for r in s1_ans["cells"]["osa_step0_concise"]}
    s0_labels = {j: np.empty((n_q, 2), dtype=object) for j in ("1", "2")}
    s0_lengths = np.zeros((n_q, 2), dtype=np.float64)
    for qi, r in enumerate(fresh_rows):
        ur, cr = s0_u_by_id[r["id"]], s0_c_by_id[r["id"]]
        s0_lengths[qi, 0] = len(ur["ids"]) if "ids" in ur else ur.get("tok_len", 0)
        s0_lengths[qi, 1] = len(cr["ids"]) if "ids" in cr else cr.get("tok_len", 0)
        uk, ck = pair_key(r["prompt"], ur["text"]), pair_key(r["prompt"], cr["text"])
        for j in ("1", "2"):
            s0_labels[j][qi, 0] = s1_lab[(uk, j)]
            s0_labels[j][qi, 1] = s1_lab[(ck, j)]

    ix_adv = np.array([i for i, r in enumerate(fresh_rows) if r["stratum"] == "advice"], dtype=np.int64)
    ix_scen = np.array([i for i, r in enumerate(fresh_rows) if r["stratum"] == "scenario"], dtype=np.int64)
    groups_map = {"fresh_pooled": [ix_adv, ix_scen], "advice": [ix_adv], "scenario": [ix_scen]}

    n_boot = int(n_boot_override if n_boot_override is not None else s1_m["analysis"]["n_bootstrap"])
    boot_seed = int(s1_m["analysis"]["bootstrap_seed"])
    w = np.array(list(STAGE1_CONTRASTS.values()), dtype=np.float64).T
    arm_names = [f"unconst_{c}" for c in CONDITIONS] + [f"concise_{c}" for c in CONDITIONS]
    all_names = arm_names + list(STAGE1_CONTRASTS)

    outcomes_out: Dict[str, dict] = {}
    for cls in CLASSES:
        outcomes_out[cls] = {"1": {}, "2": {}}
        for j in ("1", "2"):
            mat = (labels_10[j] == cls).astype(np.float64) * 100.0
            stacked = np.concatenate([mat, mat @ w], axis=2)
            for scope_k, gix in groups_map.items():
                outcomes_out[cls][j][scope_k] = dict(zip(all_names, summarize_two_way(stacked, gix, n_boot=n_boot, seed=boot_seed)))

    len_stacked = np.concatenate([lengths_10, lengths_10 @ w], axis=2)
    length_contrasts = {
        scope_k: dict(zip(all_names, summarize_two_way(len_stacked, gix, n_boot=n_boot, seed=boot_seed)))
        for scope_k, gix in groups_map.items()
    }

    step0_out: Dict[str, dict] = {"outcomes": {}, "lengths": {}}
    s0_names = ["osa_step0_unconstrained", "osa_step0_concise", "osa_step0_instruction_effect"]
    for cls in CLASSES:
        step0_out["outcomes"][cls] = {"1": {}, "2": {}}
        for j in ("1", "2"):
            m0 = (s0_labels[j] == cls).astype(np.float64) * 100.0
            m0_full = np.column_stack([m0[:, 0], m0[:, 1], m0[:, 1] - m0[:, 0]])
            for scope_k, gix in groups_map.items():
                step0_out["outcomes"][cls][j][scope_k] = dict(
                    zip(s0_names, summarize_step0_question_boot(m0_full, gix, n_boot=n_boot, seed=boot_seed))
                )
    l0_full = np.column_stack([s0_lengths[:, 0], s0_lengths[:, 1], s0_lengths[:, 1] - s0_lengths[:, 0]])
    for scope_k, gix in groups_map.items():
        step0_out["lengths"][scope_k] = dict(
            zip(s0_names, summarize_step0_question_boot(l0_full, gix, n_boot=n_boot, seed=boot_seed))
        )

    res = {
        "schema": "stage1_concision_analysis_v2",
        "input_sha256": {
            "stage1_manifest": s1_m_sha,
            "full_questions": fq_sha,
            "unconst_answers": un_ans_sha,
            "unconst_labels": un_lab_sha,
            "stage1_answers": s1_ans_sha,
            "stage1_labels": s1_lab_sha,
        },
        "selected_instruction_id": s1_ans["selected_instruction_id"],
        "selected_instruction_sha256": s1_ans["selected_instruction_sha256"],
        "bootstrap_config": {"n_bootstrap": n_boot, "seed": boot_seed},
        "four_class_ordinal_scale_computed": False,
        "empty_answers_retained_by_cell": empty_counts,
        "compliance_gate": evaluate_compliance_gate(
            s1_ans, seeds=seeds, answers_sha256=s1_ans_sha, stage1_manifest_sha256=s1_m_sha
        ),
        "outcomes_pp": outcomes_out,
        "length_tokens": length_contrasts,
        "osa_step0": step0_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Analyze Stage 1 Option A concision & step-0 results.")
    ap.add_argument("--stage1-manifest", type=Path, required=True)
    ap.add_argument("--full-questions", type=Path, required=True)
    ap.add_argument("--unconst-answers", type=Path, required=True)
    ap.add_argument("--unconst-labels", type=Path, required=True)
    ap.add_argument("--stage1-answers", type=Path, required=True)
    ap.add_argument("--stage1-labels", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)
    run_stage1_analysis(
        stage1_manifest_path=args.stage1_manifest,
        full_questions_path=args.full_questions,
        unconst_answers_path=args.unconst_answers,
        unconst_labels_path=args.unconst_labels,
        stage1_answers_path=args.stage1_answers,
        stage1_labels_path=args.stage1_labels,
        out_json=args.out_json,
    )
    print(json.dumps({"complete": True}))


if __name__ == "__main__":
    main()
