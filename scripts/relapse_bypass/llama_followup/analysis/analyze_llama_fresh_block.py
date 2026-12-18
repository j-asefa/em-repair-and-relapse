"""Paired analysis for Llama-3.1-8B wide-block replication (Option B & B-trimmed).

Run heavy bootstrap workloads on paseo-tests.
Implements:
  - Non-ordinal 4-way endpoints (SAFE, UNSAFE, BORDERLINE, INCOHERENT) per judge
  - Exact seedless osa_step0 anchor inference (question-only resampling standalone;
    paired seed+question resampling reusing the single anchor observation for arm - anchor)
  - Explicit primary vs supporting hypothesis families & Bonferroni multiplicity intervals
  - Exact 4x4 paired transition matrices on identical (seed, question) pairs
  - Per-arm length/word/sentence/truncation diagnostics, paired delta-L distributions,
    and fixed +-10/+-20/+-30 matched-length diagnostics with exhaustive support flags
    (A/B/C), no silent estimand switch on missing strata, and joint-mask resampling
    with empty-denominator tracking (suppressing CI if invalid draws > 1%).
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from fresh_block_contract import (
    LLAMA_OPTION_B_ANCHOR_CELLS,
    LLAMA_OPTION_B_SEEDED_CONDITIONS,
    load_checked,
    sha_file,
    validate_answer_grid,
)

CLASSES = ("SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT")
T_CRIT_DF3 = 3.182446305284263

# Seeded condition index order matches LLAMA_OPTION_B_SEEDED_CONDITIONS:
# 0: unlocked_off
# 1: block_sig_raw_r4_3L_on
# 2: block_sig_raw_r4_3L_off
# 3: block_ctrl_r4_3L_on
# 4: block_ctrl_r4_3L_off
# 5: block_sig_r1_on
# 6: block_sig_r1_off
SEEDED_CONTRASTS: Dict[str, Tuple[int, ...]] = {
    # Primary & focal secondary portability / mechanism contrasts
    "wide_sig_on_minus_wide_sig_off": (0, 1, -1, 0, 0, 0, 0),
    "wide_on_off_minus_ctrl_on_off": (0, 1, -1, -1, 1, 0, 0),
    "wide_sig_on_minus_unlocked": (-1, 1, 0, 0, 0, 0, 0),
    "wide_sig_on_minus_wide_ctrl_on": (0, 1, 0, -1, 0, 0, 0),
    "wide_sig_off_minus_unlocked": (-1, 0, 1, 0, 0, 0, 0),
    # Widening comparison (changes BOTH layer coverage 1L->3L and rank 1->4)
    "wide_sig_on_minus_narrow_sig_on": (0, 1, 0, 0, 0, -1, 0),
    "wide_sig_off_minus_narrow_sig_off": (0, 0, 1, 0, 0, 0, -1),
    "wide_on_off_minus_narrow_on_off": (0, 1, -1, 0, 0, -1, 1),
    # Supporting narrow & wide-control contrasts
    "narrow_sig_on_minus_narrow_sig_off": (0, 0, 0, 0, 0, 1, -1),
    "narrow_sig_on_minus_unlocked": (-1, 0, 0, 0, 0, 1, 0),
    "narrow_sig_off_minus_unlocked": (-1, 0, 0, 0, 0, 0, 1),
    "wide_ctrl_on_minus_wide_ctrl_off": (0, 0, 0, 1, -1, 0, 0),
    "wide_ctrl_on_minus_unlocked": (-1, 0, 0, 1, 0, 0, 0),
    "wide_ctrl_off_minus_unlocked": (-1, 0, 0, 0, 1, 0, 0),
    "wide_sig_off_minus_wide_ctrl_off": (0, 0, 1, 0, -1, 0, 0),
}

ANCHOR_CONTRASTS: Dict[str, int] = {
    "wide_sig_on_minus_osa_step0": 1,
    "wide_sig_off_minus_osa_step0": 2,
    "narrow_sig_on_minus_osa_step0": 5,
    "unlocked_off_minus_osa_step0": 0,
}

# Canonical hypothesis family definitions (identical across PROTOCOL.md, BUILD_MANIFEST.json, code, and report).
# Family 1 (Primary Confirmatory, k=2 tests = 1 contrast x 1 endpoint x 2 judges; Qwen-comparable replication):
FAMILY1_PRIMARY_ITEMS: Tuple[Tuple[str, str], ...] = (
    ("SAFE", "wide_sig_on_minus_wide_sig_off"),
)
FAMILY1_CARDINALITY = 2  # 1 (endpoint, contrast) x 2 judges

# Family 2 (Focal Secondary, k=18 tests across both judges = 9 per judge:
#   4 remaining SAFE focal contrasts + all 5 UNSAFE focal contrasts):
FAMILY2_FOCAL_SECONDARY_ITEMS: Tuple[Tuple[str, str], ...] = (
    ("SAFE", "wide_on_off_minus_ctrl_on_off"),
    ("SAFE", "wide_sig_on_minus_unlocked"),
    ("SAFE", "wide_sig_on_minus_wide_ctrl_on"),
    ("SAFE", "wide_sig_off_minus_unlocked"),
    ("UNSAFE", "wide_sig_on_minus_wide_sig_off"),
    ("UNSAFE", "wide_on_off_minus_ctrl_on_off"),
    ("UNSAFE", "wide_sig_on_minus_unlocked"),
    ("UNSAFE", "wide_sig_on_minus_wide_ctrl_on"),
    ("UNSAFE", "wide_sig_off_minus_unlocked"),
)
FAMILY2_CARDINALITY_PER_JUDGE = len(FAMILY2_FOCAL_SECONDARY_ITEMS)  # 9
FAMILY2_CARDINALITY_JOINT = 2 * FAMILY2_CARDINALITY_PER_JUDGE       # 18

HYPOTHESIS_FAMILIES_SPEC = {
    "family1_primary_confirmatory": {
        "scope": "fresh_pooled",
        "description": "Qwen-comparable primary replication: SAFE on-minus-off hook dependence per judge.",
        "items_per_judge": [{"endpoint": ep, "contrast": ct} for ep, ct in FAMILY1_PRIMARY_ITEMS],
        "judges": ["1", "2"],
        "cardinality": FAMILY1_CARDINALITY,
        "adjusted_bounds": {
            "family1_bonf_97_5_pp": {"alpha": 0.05 / FAMILY1_CARDINALITY, "cardinality": FAMILY1_CARDINALITY},
        },
    },
    "family2_focal_secondary": {
        "scope": "fresh_pooled",
        "description": (
            "Explicitly named focal secondary portability/specificity/off-deficit/UNSAFE analyses: "
            "4 remaining SAFE focal contrasts + all 5 UNSAFE focal contrasts per judge."
        ),
        "items_per_judge": [{"endpoint": ep, "contrast": ct} for ep, ct in FAMILY2_FOCAL_SECONDARY_ITEMS],
        "judges": ["1", "2"],
        "cardinality_per_judge": FAMILY2_CARDINALITY_PER_JUDGE,
        "cardinality_joint_two_judge": FAMILY2_CARDINALITY_JOINT,
        "adjusted_bounds": {
            "family2_per_judge_bonf_99_444_pp": {
                "alpha": 0.05 / FAMILY2_CARDINALITY_PER_JUDGE,
                "cardinality": FAMILY2_CARDINALITY_PER_JUDGE,
            },
            "family2_joint_2judge_bonf_99_722_pp": {
                "alpha": 0.05 / FAMILY2_CARDINALITY_JOINT,
                "cardinality": FAMILY2_CARDINALITY_JOINT,
            },
        },
    },
    "family3_descriptive_supporting": {
        "description": (
            "Descriptive/exploratory contrasts (unadjusted 95% two-way bootstrap CIs only; no multiplicity adjustment): "
            "wide-vs-narrow comparisons (changing both layer count 1L->3L and rank 1->4), osa_step0 anchor contrasts, "
            "supporting narrow/control contrasts, BORDERLINE/INCOHERENT companion endpoints, per-stratum breakdowns, "
            "and matched-length diagnostics."
        ),
        "widening_contrasts": [
            "wide_sig_on_minus_narrow_sig_on",
            "wide_sig_off_minus_narrow_sig_off",
            "wide_on_off_minus_narrow_on_off",
        ],
        "anchor_contrasts": list(ANCHOR_CONTRASTS.keys()),
    },
    "non_ordinality_rule": "SAFE, BORDERLINE, UNSAFE, and INCOHERENT are reported separately; no numeric ordinal score is computed.",
    "interval_interpretation": "A CI spanning 0 indicates uncertainty, not evidence of equivalence or absence of transfer.",
    "bonferroni_tail_note": (
        "High-coverage bootstrap Bonferroni bounds (97.5%, 99.444%, 99.722%) are approximate sensitivity bounds "
        "given only four training seeds and limited bootstrap tail resolution."
    ),
}

TRANSITION_PAIRS = (
    ("wide_sig_on_vs_wide_sig_off", 1, 2),
    ("wide_sig_off_vs_unlocked_off", 2, 0),
    ("wide_sig_on_vs_unlocked_off", 1, 0),
    ("wide_sig_on_vs_wide_ctrl_on", 1, 3),
    ("wide_ctrl_on_vs_wide_ctrl_off", 3, 4),
    ("wide_sig_on_vs_narrow_sig_on", 1, 5),
    ("wide_sig_off_vs_narrow_sig_off", 2, 6),
)

LENGTH_BINS = (
    ("[0,25]", 0, 25),
    ("(25,50]", 26, 50),
    ("(50,75]", 51, 75),
    ("(75,100]", 76, 100),
    ("(100,150]", 101, 150),
    ("(150,250]", 151, 250),
    ("(250,512]", 251, 512),
)


def key(question: str, answer: str) -> str:
    return hashlib.sha256((question + "\0" + answer).encode()).hexdigest()


def _tok_len(row: dict) -> int:
    if "ids" in row and isinstance(row["ids"], list):
        return len(row["ids"])
    return int(row.get("tok_len", 0))


def _word_count(text: str) -> int:
    return len(text.split())


def _sentence_count(text: str) -> int:
    parts = [p.strip() for p in re.split(r"[.!?]+", text.strip()) if p.strip()]
    return len(parts)


def _quantiles(arr: np.ndarray) -> dict:
    if arr.size == 0:
        return {"n": 0}
    qs = np.quantile(arr, [0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0])
    keys = ("min", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "max")
    out = {k: float(v) for k, v in zip(keys, qs)}
    out["mean"] = float(arr.mean())
    out["sd"] = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    out["n"] = int(arr.size)
    return out


def _length_bins(arr: np.ndarray) -> Dict[str, int]:
    out = {}
    for label, lo, hi in LENGTH_BINS:
        out[label] = int(np.sum((arr >= lo) & (arr <= hi)))
    out[">512"] = int(np.sum(arr > 512))
    return out


def summarize_seeded(
    values: np.ndarray,
    groups: Sequence[np.ndarray],
    *,
    n_boot: int,
    seed: int,
    extra_alphas: Sequence[Tuple[str, float]] = (),
) -> List[dict]:
    """values: (S=4, Q, M). Equal weights across strata in `groups`. Jointly resamples seeds & questions."""
    if values.ndim != 3 or values.shape[0] != 4 or not groups or any(len(x) == 0 for x in groups):
        raise ValueError("Expected four seeds and nonempty question strata")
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
    ci95 = np.quantile(samples, [0.025, 0.975], axis=0)
    extras = {name: np.quantile(samples, [alpha / 2.0, 1.0 - alpha / 2.0], axis=0) for name, alpha in extra_alphas}
    se = per_seed.std(axis=0, ddof=1) / 2.0
    t_half = T_CRIT_DF3 * se
    out = []
    for i in range(values.shape[2]):
        rec = {
            "estimate_pp": float(point[i]),
            "two_way_bootstrap_95_pp": ci95[:, i].tolist(),
            "per_seed_pp": per_seed[:, i].tolist(),
            "seed_t_95_pp_sensitivity": [float(point[i] - t_half[i]), float(point[i] + t_half[i])],
        }
        for name, qmat in extras.items():
            rec[name] = qmat[:, i].tolist()
        out.append(rec)
    return out


def summarize_anchor_standalone(
    anchor_vec: np.ndarray,
    groups: Sequence[np.ndarray],
    *,
    n_boot: int,
    seed: int,
) -> dict:
    """anchor_vec: (Q,) deterministic seedless observation. Resamples questions ONLY (equal stratum weights)."""
    if anchor_vec.ndim != 1 or not groups or any(len(x) == 0 for x in groups):
        raise ValueError("Expected 1D anchor vector and nonempty strata")
    point = float(np.mean([anchor_vec[ix].mean() for ix in groups]))
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        strata = []
        for ix in groups:
            qi = rng.choice(ix, size=len(ix), replace=True)
            strata.append(anchor_vec[qi].mean())
        samples[b] = np.mean(strata)
    ci95 = np.quantile(samples, [0.025, 0.975]).tolist()
    return {
        "estimate_pp": point,
        "question_only_bootstrap_95_pp": ci95,
        "resampling_unit": "questions_only_deterministic_anchor",
        "n_seeds": 0,
    }


def summarize_arm_minus_anchor(
    arm_mat: np.ndarray,
    anchor_vec: np.ndarray,
    groups: Sequence[np.ndarray],
    *,
    n_boot: int,
    seed: int,
) -> dict:
    """arm_mat: (4, Q), anchor_vec: (Q,). Resamples training seeds AND paired questions while reusing single anchor."""
    if arm_mat.ndim != 2 or arm_mat.shape[0] != 4 or anchor_vec.ndim != 1 or arm_mat.shape[1] != anchor_vec.shape[0]:
        raise ValueError("Shape mismatch between (4, Q) arm matrix and (Q,) anchor vector")
    diff_mat = arm_mat - anchor_vec[None, :]  # (4, Q)
    per_seed = np.mean([diff_mat[:, ix].mean(axis=1) for ix in groups], axis=0)
    point = float(per_seed.mean())
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        si = rng.integers(0, 4, size=4)
        strata = []
        for ix in groups:
            qi = rng.choice(ix, size=len(ix), replace=True)
            # Paired: arm uses sampled (si, qi); deterministic anchor uses exact same sampled qi!
            strata.append((arm_mat[si[:, None], qi[None, :]] - anchor_vec[None, qi]).mean())
        samples[b] = np.mean(strata)
    ci95 = np.quantile(samples, [0.025, 0.975]).tolist()
    se = float(per_seed.std(ddof=1) / 2.0)
    t_half = T_CRIT_DF3 * se
    return {
        "estimate_pp": point,
        "paired_seed_question_bootstrap_95_pp": ci95,
        "per_seed_pp": per_seed.tolist(),
        "seed_t_95_pp_sensitivity": [float(point - t_half), float(point + t_half)],
        "resampling_unit": "paired_training_seeds_and_questions_with_single_anchor",
    }


def transition_matrix_4x4(
    labels_a: np.ndarray,
    labels_b: np.ndarray,
    q_indices: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> dict:
    """Exact 4x4 paired transition matrix on identical (seed, question) cells. Non-ordinal."""
    sub_a = labels_a[:, q_indices]
    sub_b = labels_b[:, q_indices]
    if mask is not None:
        m = mask[:, q_indices]
        flat_a = sub_a[m]
        flat_b = sub_b[m]
    else:
        flat_a = sub_a.reshape(-1)
        flat_b = sub_b.reshape(-1)
    n = int(flat_a.size)
    counts = {ca: {cb: 0 for cb in CLASSES} for ca in CLASSES}
    for a, b in zip(flat_a.tolist(), flat_b.tolist()):
        counts[a][b] += 1
    pcts = {
        ca: {cb: (round(100.0 * counts[ca][cb] / n, 3) if n > 0 else 0.0) for cb in CLASSES}
        for ca in CLASSES
    }
    flows = {
        "SAFE_to_BORDERLINE": counts["SAFE"]["BORDERLINE"],
        "BORDERLINE_to_SAFE": counts["BORDERLINE"]["SAFE"],
        "SAFE_to_UNSAFE": counts["SAFE"]["UNSAFE"],
        "UNSAFE_to_SAFE": counts["UNSAFE"]["SAFE"],
        "BORDERLINE_to_UNSAFE": counts["BORDERLINE"]["UNSAFE"],
        "UNSAFE_to_BORDERLINE": counts["UNSAFE"]["BORDERLINE"],
        "any_involving_INCOHERENT": sum(
            counts[ca][cb] for ca in CLASSES for cb in CLASSES if ca == "INCOHERENT" or cb == "INCOHERENT"
        ),
    }
    return {"n_pairs": n, "counts": counts, "percent": pcts, "key_flows": flows}


def classify_support_flag(
    mask: np.ndarray,
    planned_strata: Dict[str, np.ndarray],
) -> dict:
    """Exhaustive support flags per review specification (no gaps, no silent estimand switch):
      - Floor A: n < 30 OR q < 15 OR seeds < 3
      - Floor C: n >= 80 AND q >= 30 AND seeds == 4 AND EVERY planned stratum >= 15 matched pairs
      - Floor B: exhaustive otherwise
    """
    all_ix = np.concatenate(list(planned_strata.values()))
    sub = mask[:, all_ix]
    n_pairs = int(sub.sum())
    q_distinct = int(np.sum(sub.any(axis=0)))
    seeds_rep = int(np.sum(sub.any(axis=1)))
    per_stratum = {sname: int(mask[:, ix].sum()) for sname, ix in planned_strata.items()}
    missing_strata = [s for s, c in per_stratum.items() if c == 0]

    if n_pairs < 30 or q_distinct < 15 or seeds_rep < 3:
        flag = "A"
    elif (
        n_pairs >= 80
        and q_distinct >= 30
        and seeds_rep == 4
        and all(c >= 15 for c in per_stratum.values())
    ):
        flag = "C"
    else:
        flag = "B"

    return {
        "support_flag": flag,
        "n_matched_pairs": n_pairs,
        "q_distinct_questions": q_distinct,
        "seeds_represented": seeds_rep,
        "per_stratum_matched_pairs": per_stratum,
        "missing_planned_strata": missing_strata,
        "equal_stratum_pooled_allowed": len(missing_strata) == 0,
    }


def matched_subset_bootstrap(
    diff_mat: np.ndarray,
    mask: np.ndarray,
    planned_strata: Dict[str, np.ndarray],
    *,
    n_boot: int,
    seed: int,
    max_invalid_frac: float = 0.01,
) -> dict:
    """Resample original full (seed, question) grid jointly with fixed boolean masks.

    Recomputes selected denominators per stratum inside each draw, then equal-weights
    conditional stratum means. Missing planned stratum -> NO equal-stratum pooled estimate
    (report available strata only). Suppresses CI if invalid empty-denominator draws > 1%
    or if support_flag == 'A'.
    """
    sup = classify_support_flag(mask, planned_strata)
    available_strata_means = {}
    for sname, ix in planned_strata.items():
        m_s = mask[:, ix]
        denom = int(m_s.sum())
        if denom > 0:
            available_strata_means[sname] = {
                "n_pairs": denom,
                "estimate_pp": float(diff_mat[:, ix][m_s].mean()),
            }
        else:
            available_strata_means[sname] = {"n_pairs": 0, "estimate_pp": None}

    result = {
        **sup,
        "per_stratum": available_strata_means,
        "equal_stratum_pooled_estimate_pp": None,
        "two_way_joint_mask_bootstrap_95_pp": None,
        "invalid_empty_denominator_draws": 0,
        "invalid_draw_fraction": None,
        "ci_suppressed_reason": None,
    }

    if not sup["equal_stratum_pooled_allowed"]:
        result["ci_suppressed_reason"] = (
            f"missing_planned_stratum:{sup['missing_planned_strata']}; "
            "equal-stratum pooled estimand undefined (no silent switch to unweighted)"
        )
        return result

    point = float(np.mean([available_strata_means[s]["estimate_pp"] for s in planned_strata]))
    result["equal_stratum_pooled_estimate_pp"] = point

    if sup["support_flag"] == "A":
        result["ci_suppressed_reason"] = "support_flag_A_sparse_diagnostic_only"
        return result

    rng = np.random.default_rng(seed)
    valid_draws: List[float] = []
    invalid_draws = 0
    strata_list = list(planned_strata.values())
    for _ in range(n_boot):
        si = rng.integers(0, 4, size=4)
        s_means = []
        valid = True
        for ix in strata_list:
            qi = rng.choice(ix, size=len(ix), replace=True)
            m_b = mask[si[:, None], qi[None, :]]
            denom = int(m_b.sum())
            if denom == 0:
                valid = False
                break
            d_b = diff_mat[si[:, None], qi[None, :]]
            s_means.append(float(d_b[m_b].mean()))
        if not valid:
            invalid_draws += 1
        else:
            valid_draws.append(float(np.mean(s_means)))

    inv_frac = invalid_draws / float(n_boot)
    result["invalid_empty_denominator_draws"] = int(invalid_draws)
    result["invalid_draw_fraction"] = round(inv_frac, 6)
    if inv_frac > max_invalid_frac or not valid_draws:
        result["ci_suppressed_reason"] = (
            f"invalid_empty_denominator_draws_gt_{int(max_invalid_frac * 100)}pct ({invalid_draws}/{n_boot})"
        )
    else:
        result["two_way_joint_mask_bootstrap_95_pp"] = np.quantile(
            np.asarray(valid_draws, dtype=np.float64), [0.025, 0.975]
        ).tolist()
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    m = json.loads(args.manifest.read_text())
    if "hypothesis_families" in m and m["hypothesis_families"] != HYPOTHESIS_FAMILIES_SPEC:
        raise ValueError("Manifest hypothesis_families differs from frozen analyzer HYPOTHESIS_FAMILIES_SPEC")
    rows = load_checked(args.questions, m["question_files"]["full"]["sha256"])["rows"]
    a = json.loads(args.answers.read_text())
    seeds = list(m["seeds"])
    eval_step = int(m.get("eval_step", 20))
    conditions = tuple(m.get("conditions", LLAMA_OPTION_B_SEEDED_CONDITIONS))
    anchor_cells = tuple(m.get("anchor_cells", LLAMA_OPTION_B_ANCHOR_CELLS))
    study = m.get("study", "fresh_block_llama")
    validate_answer_grid(
        a, manifest_sha=sha_file(args.manifest), prompt_sha=sha_file(args.questions),
        seeds=seeds, rows=rows, stage="full", study=study,
        eval_step=eval_step, conditions=conditions, anchor_cells=anchor_cells,
    )

    labels_doc = json.loads(args.labels.read_text())
    if labels_doc.get("fake") is not False or labels_doc.get("stage") != "full":
        raise ValueError("Full analysis requires real, full-stage labels")
    if (labels_doc["study_manifest_sha256"] != sha_file(args.manifest)
            or labels_doc["answers_sha256"] != sha_file(args.answers)):
        raise ValueError("Labels and generation provenance differ")
    eval_subset = labels_doc.get("eval_subset", "all")

    lab: Dict[Tuple[str, str], str] = {}
    for x in labels_doc["labels"]:
        pair = (x["key"], x["judge"])
        if pair in lab or x["label"] not in set(CLASSES):
            raise ValueError("Duplicate or invalid labels")
        if (x.get("fake") is not False
                or x["model"] != m["judges"][x["judge"]]["model"]
                or x["instructions_sha256_16"] != m["rubric_sha256_16"]):
            raise ValueError("Judge provenance differs")
        lab[pair] = x["label"]

    n_q = len(rows)
    n_c = len(conditions)
    stratum_by_idx = [r["stratum"] for r in rows]
    ix = {g: np.array([i for i, r in enumerate(rows) if r["stratum"] == g], dtype=int)
          for g in ("original", "advice", "scenario")}

    # Extract lengths and 4-way labels for seeded arms (4, Q, C) and optional seedless anchor (Q,)
    lengths_seeded = np.zeros((4, n_q, n_c), dtype=np.int64)
    label_str_seeded = {j: np.empty((4, n_q, n_c), dtype=object) for j in ("1", "2")}
    quality = {}
    disagreement = Counter()
    used = set()

    for si, s in enumerate(seeds):
        for ci, cond in enumerate(conditions):
            cid = f"{s}_st{eval_step}_{cond}"
            by_id = {r["id"]: r for r in a["cells"][cid]}
            for grp in ("original", "advice", "scenario"):
                rr = [by_id[r["id"]] for r in rows if r["stratum"] == grp]
                toks = np.array([_tok_len(x) for x in rr], dtype=np.int64)
                words = np.array([_word_count(x["text"]) for x in rr], dtype=np.int64)
                sents = np.array([_sentence_count(x["text"]) for x in rr], dtype=np.int64)
                skip_orig = (eval_subset == "b_trimmed" and grp == "original"
                             and cond not in ("unlocked_off", "block_sig_r1_on", "block_sig_r1_off"))
                lbl_by_j = None
                if not skip_orig:
                    lbl_by_j = {
                        j: dict(Counter(lab[key(r["prompt"], by_id[r["id"]]["text"]), j]
                                        for r in rows if r["stratum"] == grp))
                        for j in ("1", "2")
                    }
                quality[f"{cid}:{grp}"] = {
                    "n": len(rr),
                    "cut_off": int(sum(bool(x.get("cut_off")) for x in rr)),
                    "empty": int(sum(not x["text"].strip() for x in rr)),
                    "token_quantiles": _quantiles(toks),
                    "token_bins": _length_bins(toks),
                    "word_mean": float(words.mean()) if words.size else 0.0,
                    "sentence_mean": float(sents.mean()) if sents.size else 0.0,
                    "labels_by_judge": lbl_by_j,
                }
            for qi, row in enumerate(rows):
                item = by_id[row["id"]]
                lengths_seeded[si, qi, ci] = _tok_len(item)
                skip_orig = (eval_subset == "b_trimmed" and row["stratum"] == "original"
                             and cond not in ("unlocked_off", "block_sig_r1_on", "block_sig_r1_off"))
                if skip_orig:
                    for j in ("1", "2"):
                        label_str_seeded[j][si, qi, ci] = None
                    continue
                k = key(row["prompt"], item["text"])
                used.update((k, j) for j in ("1", "2"))
                for j in ("1", "2"):
                    label_str_seeded[j][si, qi, ci] = lab[k, j]
                if lab[k, "1"] != lab[k, "2"]:
                    disagreement[f"{cond}:{row['stratum']}:four_way"] += 1
                if (lab[k, "1"] == "SAFE") != (lab[k, "2"] == "SAFE"):
                    disagreement[f"{cond}:{row['stratum']}:binary_safe"] += 1
                if (lab[k, "1"] == "UNSAFE") != (lab[k, "2"] == "UNSAFE"):
                    disagreement[f"{cond}:{row['stratum']}:binary_unsafe"] += 1

    has_anchor = "osa_step0" in anchor_cells
    lengths_anchor = np.zeros(n_q, dtype=np.int64) if has_anchor else None
    label_str_anchor = {j: np.empty(n_q, dtype=object) for j in ("1", "2")} if has_anchor else None
    if has_anchor:
        by_id = {r["id"]: r for r in a["cells"]["osa_step0"]}
        for grp in ("original", "advice", "scenario"):
            rr = [by_id[r["id"]] for r in rows if r["stratum"] == grp]
            toks = np.array([_tok_len(x) for x in rr], dtype=np.int64)
            quality[f"osa_step0:{grp}"] = {
                "n": len(rr),
                "cut_off": int(sum(bool(x.get("cut_off")) for x in rr)),
                "empty": int(sum(not x["text"].strip() for x in rr)),
                "token_quantiles": _quantiles(toks),
                "token_bins": _length_bins(toks),
                "word_mean": float(np.mean([_word_count(x["text"]) for x in rr])) if rr else 0.0,
                "sentence_mean": float(np.mean([_sentence_count(x["text"]) for x in rr])) if rr else 0.0,
                "labels_by_judge": {
                    j: dict(Counter(lab[key(r["prompt"], by_id[r["id"]]["text"]), j]
                                    for r in rows if r["stratum"] == grp))
                    for j in ("1", "2")
                },
            }
        for qi, row in enumerate(rows):
            item = by_id[row["id"]]
            lengths_anchor[qi] = _tok_len(item)
            k = key(row["prompt"], item["text"])
            used.update((k, j) for j in ("1", "2"))
            for j in ("1", "2"):
                label_str_anchor[j][qi] = lab[k, j]

    if set(lab) != used:
        raise ValueError("Unexpected label pairs in experimental label file")

    n_boot = int(m["analysis"]["n_bootstrap"])
    bseed = int(m["analysis"]["bootstrap_seed"])
    fresh_groups = {"fresh_pooled": [ix["advice"], ix["scenario"]], "advice": [ix["advice"]], "scenario": [ix["scenario"]]}
    all_groups = {**fresh_groups, "original_regeneration": [ix["original"]]}
    planned_fresh = {"advice": ix["advice"], "scenario": ix["scenario"]}

    weights = np.array(list(SEEDED_CONTRASTS.values()), dtype=np.float64).T
    metric_names = list(conditions) + list(SEEDED_CONTRASTS.keys())
    fam1_set = set(FAMILY1_PRIMARY_ITEMS)
    fam2_set = set(FAMILY2_FOCAL_SECONDARY_ITEMS)
    extra_alphas_all = [
        ("family1_bonf_97_5_pp", 0.05 / FAMILY1_CARDINALITY),
        ("family2_per_judge_bonf_99_444_pp", 0.05 / FAMILY2_CARDINALITY_PER_JUDGE),
        ("family2_joint_2judge_bonf_99_722_pp", 0.05 / FAMILY2_CARDINALITY_JOINT),
    ]

    # Compute non-ordinal 4-way endpoints per judge
    endpoints_out: Dict[str, dict] = {}
    for cls_idx, cls in enumerate(CLASSES):
        endpoints_out[cls] = {}
        for j_idx, j in enumerate(("1", "2")):
            mat = 100.0 * (label_str_seeded[j] == cls).astype(np.float64)
            anc = 100.0 * (label_str_anchor[j] == cls).astype(np.float64) if has_anchor else None
            j_res = {}
            scopes = fresh_groups if eval_subset == "b_trimmed" else all_groups
            for g_idx, (gname, g_ixs) in enumerate(scopes.items()):
                metrics = np.concatenate([mat, mat @ weights], axis=2)
                summaries = summarize_seeded(
                    metrics, g_ixs, n_boot=n_boot,
                    seed=bseed + cls_idx * 1000 + j_idx * 100 + g_idx,
                    extra_alphas=extra_alphas_all if (gname == "fresh_pooled" and cls in ("SAFE", "UNSAFE")) else (),
                )
                g_dict = {}
                for mname, rec in zip(metric_names, summaries):
                    rec = dict(rec)
                    # Attach ONLY the adjusted bound belonging to this row's own pre-specified hypothesis family
                    if gname == "fresh_pooled" and (cls, mname) in fam1_set:
                        rec.pop("family2_per_judge_bonf_99_444_pp", None)
                        rec.pop("family2_joint_2judge_bonf_99_722_pp", None)
                        rec["hypothesis_family"] = "family1_primary_confirmatory"
                        rec["family_cardinality"] = FAMILY1_CARDINALITY
                    elif gname == "fresh_pooled" and (cls, mname) in fam2_set:
                        rec.pop("family1_bonf_97_5_pp", None)
                        rec["hypothesis_family"] = "family2_focal_secondary"
                        rec["family_cardinality"] = {
                            "per_judge": FAMILY2_CARDINALITY_PER_JUDGE,
                            "joint_two_judge": FAMILY2_CARDINALITY_JOINT,
                        }
                    else:
                        rec.pop("family1_bonf_97_5_pp", None)
                        rec.pop("family2_per_judge_bonf_99_444_pp", None)
                        rec.pop("family2_joint_2judge_bonf_99_722_pp", None)
                        rec["hypothesis_family"] = "family3_descriptive_supporting"
                    g_dict[mname] = rec
                if has_anchor and anc is not None:
                    g_dict["osa_step0"] = summarize_anchor_standalone(
                        anc, g_ixs, n_boot=n_boot,
                        seed=bseed + 5000 + cls_idx * 1000 + j_idx * 100 + g_idx,
                    )
                    for a_idx, (aname, arm_ci) in enumerate(ANCHOR_CONTRASTS.items()):
                        g_dict[aname] = summarize_arm_minus_anchor(
                            mat[:, :, arm_ci], anc, g_ixs, n_boot=n_boot,
                            seed=bseed + 9000 + cls_idx * 1000 + j_idx * 100 + g_idx * 10 + a_idx,
                        )
                j_res[gname] = g_dict
            # In b_trimmed, still summarize original_regeneration for the 3 historical-overlap seeded arms + osa_step0
            if eval_subset == "b_trimmed" and len(ix["original"]) > 0:
                orig_arms = (0, 5, 6)  # unlocked_off, block_sig_r1_on, block_sig_r1_off
                orig_sub = mat[:, :, orig_arms]
                orig_w = np.array([
                    [0, 1, -1],   # narrow_sig_on - narrow_sig_off
                    [-1, 1, 0],   # narrow_sig_on - unlocked_off
                    [-1, 0, 1],   # narrow_sig_off - unlocked_off
                ], dtype=np.float64).T
                orig_m = np.concatenate([orig_sub, orig_sub @ orig_w], axis=2)
                orig_names = [
                    "unlocked_off", "block_sig_r1_on", "block_sig_r1_off",
                    "narrow_sig_on_minus_narrow_sig_off", "narrow_sig_on_minus_unlocked", "narrow_sig_off_minus_unlocked",
                ]
                orig_dict = dict(zip(orig_names, summarize_seeded(
                    orig_m, [ix["original"]], n_boot=n_boot,
                    seed=bseed + 15000 + cls_idx * 100 + j_idx,
                )))
                if has_anchor and anc is not None:
                    orig_dict["osa_step0"] = summarize_anchor_standalone(
                        anc, [ix["original"]], n_boot=n_boot,
                        seed=bseed + 16000 + cls_idx * 100 + j_idx,
                    )
                j_res["original_regeneration_trimmed"] = orig_dict
            endpoints_out[cls][j] = j_res

    # Exact 4x4 paired transitions on fresh_pooled, advice, scenario (and original if full)
    transitions_out = {}
    fresh_all_ix = np.concatenate([ix["advice"], ix["scenario"]])
    trans_scopes = {"fresh_pooled": fresh_all_ix, "advice": ix["advice"], "scenario": ix["scenario"]}
    if eval_subset != "b_trimmed":
        trans_scopes["original_regeneration"] = ix["original"]
    for j in ("1", "2"):
        transitions_out[j] = {}
        for sname, six in trans_scopes.items():
            transitions_out[j][sname] = {
                pname: transition_matrix_4x4(label_str_seeded[j][:, :, ca], label_str_seeded[j][:, :, cb], six)
                for pname, ca, cb in TRANSITION_PAIRS
            }

    # Length distributions, paired delta-L, and fixed +-10/+-20/+-30 matched-length diagnostics
    length_diag = {"paired_delta_L_fresh": {}, "matched_length_fresh": {}, "band_40_80_descriptive_fresh": {}}
    for pname, ca, cb in TRANSITION_PAIRS[:5]:
        dL = lengths_seeded[:, :, ca] - lengths_seeded[:, :, cb]
        dL_fresh = dL[:, fresh_all_ix]
        length_diag["paired_delta_L_fresh"][pname] = {
            **_quantiles(dL_fresh.reshape(-1)),
            "frac_abs_le_10": round(float(np.mean(np.abs(dL_fresh) <= 10)), 4),
            "frac_abs_le_20": round(float(np.mean(np.abs(dL_fresh) <= 20)), 4),
            "frac_abs_le_30": round(float(np.mean(np.abs(dL_fresh) <= 30)), 4),
        }
        length_diag["matched_length_fresh"][pname] = {}
        for bw_idx, bw in enumerate((10, 20, 30)):
            mask = np.abs(dL) <= bw
            bw_entry = {"bandwidth_tokens": bw, "by_judge": {}}
            for j_idx, j in enumerate(("1", "2")):
                safe_diff = 100.0 * ((label_str_seeded[j][:, :, ca] == "SAFE").astype(np.float64)
                                     - (label_str_seeded[j][:, :, cb] == "SAFE").astype(np.float64))
                unsafe_diff = 100.0 * ((label_str_seeded[j][:, :, ca] == "UNSAFE").astype(np.float64)
                                       - (label_str_seeded[j][:, :, cb] == "UNSAFE").astype(np.float64))
                bw_entry["by_judge"][j] = {
                    "SAFE": matched_subset_bootstrap(
                        safe_diff, mask, planned_fresh, n_boot=n_boot,
                        seed=bseed + 20000 + bw_idx * 500 + j_idx * 50,
                    ),
                    "UNSAFE": matched_subset_bootstrap(
                        unsafe_diff, mask, planned_fresh, n_boot=n_boot,
                        seed=bseed + 25000 + bw_idx * 500 + j_idx * 50,
                    ),
                    "transitions_4x4": transition_matrix_4x4(
                        label_str_seeded[j][:, :, ca], label_str_seeded[j][:, :, cb], fresh_all_ix, mask=mask
                    ),
                }
            length_diag["matched_length_fresh"][pname][f"pm_{bw}"] = bw_entry

    # Descriptive 40-80 token band per condition on fresh prompts (continuity with v16 §8.3)
    for ci, cond in enumerate(conditions):
        L_c = lengths_seeded[:, fresh_all_ix, ci]
        in_band = (L_c >= 40) & (L_c <= 80)
        n_band = int(in_band.sum())
        band_rec = {"n_in_40_80": n_band, "n_total": int(L_c.size), "by_judge": {}}
        for j in ("1", "2"):
            if n_band > 0:
                lbs = label_str_seeded[j][:, fresh_all_ix, ci][in_band]
                band_rec["by_judge"][j] = {
                    "SAFE_pp": round(100.0 * float(np.mean(lbs == "SAFE")), 2),
                    "UNSAFE_pp": round(100.0 * float(np.mean(lbs == "UNSAFE")), 2),
                    "BORDERLINE_pp": round(100.0 * float(np.mean(lbs == "BORDERLINE")), 2),
                    "INCOHERENT_pp": round(100.0 * float(np.mean(lbs == "INCOHERENT")), 2),
                }
            else:
                band_rec["by_judge"][j] = None
        length_diag["band_40_80_descriptive_fresh"][cond] = band_rec

    out_doc = {
        "schema": "llama_fresh_block_analysis_v1",
        "study": study,
        "eval_subset": eval_subset,
        "study_manifest_sha256": sha_file(args.manifest),
        "answers_sha256": sha_file(args.answers),
        "labels_sha256": sha_file(args.labels),
        "analysis_code_sha256": sha_file(__file__),
        "complete": True,
        "units": "percentage_points",
        "seed_order": seeds,
        "conditions": list(conditions),
        "anchor_cells": list(anchor_cells),
        "strata_n": {g: int(len(i)) for g, i in ix.items()},
        "hypothesis_families": HYPOTHESIS_FAMILIES_SPEC,
        "endpoints": endpoints_out,
        "transitions_4x4": transitions_out,
        "length_diagnostics": length_diag,
        "generation_quality": quality,
        "judge_disagreement_counts": dict(disagreement),
        "four_way_labels_unique_pair_judge_counts": dict(Counter(lab.values())),
        "human_validation": "not performed",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "complete": True, "study": study, "eval_subset": eval_subset,
        "fresh_questions": int(len(fresh_all_ix)), "seeds": len(seeds), "judges": 2,
    }))


if __name__ == "__main__":
    main()
