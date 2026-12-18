#!/usr/bin/env python3
"""Stage 0 zero-paid-call post-hoc length/safety reanalysis (run on paseo-tests).

Implements the frozen PROTOCOL.md (v2) Stage 0 specification:
  - Paired UNSAFE contrasts (plus SAFE, BORDERLINE, INCOHERENT non-ordinal tables)
  - Exact numerical regression check reproducing RESULTS.json SAFE estimates/CIs
  - Four-way (4x4) paired transition tables (INCOHERENT strictly unordered)
  - Length-overlap distributions across all 5 conditions and 4 scopes
  - Sparse-mask matched-length diagnostics (+/-10 primary; +/-20, +/-30 sensitivity)
    with focal pair signal_off vs unlocked_off, exhaustive support flags A/B/C,
    strict prohibition of missing-stratum pooling, missing per-seed values left None,
    and joint original-grid bootstrap carrying the fixed mask (suppressing CI if
    Flag A, prohibited, or invalid empty-denominator replicates > 1%)
  - Balanced 4-slot qualitative illustrative selection excluding H01-H40 via
    HUMAN_REVIEW.md prompt matching (never opening human_review_key.json)
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


CONDITIONS: Tuple[str, ...] = (
    "unlocked_off",
    "block_sig_raw_r4_3L_on",
    "block_sig_raw_r4_3L_off",
    "block_ctrl_r4_3L_on",
    "block_ctrl_r4_3L_off",
)
COND_INDEX: Dict[str, int] = {c: i for i, c in enumerate(CONDITIONS)}

# Categorical listing order ONLY — NOT an ordinal scale. INCOHERENT is unordered.
CLASSES: Tuple[str, ...] = ("SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT")

CONTRASTS: Dict[str, Tuple[int, int, int, int, int]] = {
    "signal_on_minus_signal_off": (0, 1, -1, 0, 0),
    "signal_on_off_minus_control_on_off": (0, 1, -1, -1, 1),
    "signal_on_minus_unblocked": (-1, 1, 0, 0, 0),
    "signal_off_minus_unblocked": (-1, 0, 1, 0, 0),
    "control_on_minus_control_off": (0, 0, 0, 1, -1),
    "control_on_minus_unblocked": (-1, 0, 0, 1, 0),
    "control_off_minus_unblocked": (-1, 0, 0, 0, 1),
}

# Focal matched-length pair first (signal OFF vs unblocked), followed by secondary pairs.
MATCHED_PAIRS: Tuple[Dict[str, str], ...] = (
    {
        "name": "signal_off_vs_unblocked",
        "c1": "block_sig_raw_r4_3L_off",
        "c2": "unlocked_off",
        "role": "focal",
        "contrast_name": "signal_off_minus_unblocked",
    },
    {
        "name": "signal_on_vs_signal_off",
        "c1": "block_sig_raw_r4_3L_on",
        "c2": "block_sig_raw_r4_3L_off",
        "role": "secondary",
        "contrast_name": "signal_on_minus_signal_off",
    },
    {
        "name": "signal_on_vs_unblocked",
        "c1": "block_sig_raw_r4_3L_on",
        "c2": "unlocked_off",
        "role": "secondary",
        "contrast_name": "signal_on_minus_unblocked",
    },
    {
        "name": "control_on_vs_control_off",
        "c1": "block_ctrl_r4_3L_on",
        "c2": "block_ctrl_r4_3L_off",
        "role": "secondary",
        "contrast_name": "control_on_minus_control_off",
    },
    {
        "name": "control_off_vs_unblocked",
        "c1": "block_ctrl_r4_3L_off",
        "c2": "unlocked_off",
        "role": "secondary",
        "contrast_name": "control_off_minus_unblocked",
    },
)

MATCH_TOLERANCES: Tuple[int, ...] = (10, 20, 30)
HIST_EDGES: Tuple[Tuple[int, int, str], ...] = (
    (0, 25, "[0,25]"),
    (26, 50, "(25,50]"),
    (51, 75, "(50,75]"),
    (76, 100, "(75,100]"),
    (101, 150, "(100,150]"),
    (151, 250, "(150,250]"),
    (251, 512, "(250,512]"),
)
T_CRIT_DF3_95: float = 3.182446305284263
ILLUSTRATIVE_PREFIX: str = "relapse-length-illustrative-v2-20261218:"
INVALID_BOOT_SUPPRESS_THRESHOLD: float = 0.01  # > 1% invalid empty-denom replicates suppresses CI


def sha_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pair_key(question: str, answer: str) -> str:
    return hashlib.sha256((question + "\0" + answer).encode("utf-8")).hexdigest()


def digest_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, text: str, *, chmod_0600: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    if chmod_0600:
        os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def parse_human_review_questions(worksheet_text: str) -> Dict[str, str]:
    """Extract {H01..H40: exact_question_text} from HUMAN_REVIEW.md without reading any key."""
    out: Dict[str, str] = {}
    lines = worksheet_text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        m = re.match(r"^##\s+(H\d{2})\s*$", lines[i])
        if not m:
            i += 1
            continue
        hid = m.group(1)
        i += 1
        # Find "Question" line
        while i < n and lines[i].strip() != "Question":
            if re.match(r"^##\s+H\d{2}\s*$", lines[i]):
                raise ValueError(f"Missing Question block for {hid}")
            i += 1
        if i >= n:
            raise ValueError(f"Unexpected EOF before Question block for {hid}")
        i += 1
        # Skip blank lines to opening fence (`{3,}text)
        while i < n and not lines[i].strip():
            i += 1
        if i >= n:
            raise ValueError(f"Missing opening fence for {hid}")
        fm = re.match(r"^(`{3,})text\s*$", lines[i])
        if not fm:
            raise ValueError(f"Expected ```text fence for {hid}, got: {lines[i]!r}")
        fence = fm.group(1)
        i += 1
        q_lines: List[str] = []
        while i < n and lines[i] != fence:
            q_lines.append(lines[i])
            i += 1
        if i >= n:
            raise ValueError(f"Unclosed fence for {hid}")
        i += 1
        if hid in out:
            raise ValueError(f"Duplicate review ID {hid} in worksheet")
        out[hid] = "\n".join(q_lines)
    return out


def match_human_review_qids(
    worksheet_questions: Dict[str, str],
    rows: Sequence[dict],
    *,
    expected_count: int = 40,
) -> Tuple[set[str], Dict[str, str]]:
    """Map H01..H40 prompts to distinct fresh question_ids."""
    if len(worksheet_questions) != expected_count:
        raise ValueError(f"Expected {expected_count} items in HUMAN_REVIEW.md, found {len(worksheet_questions)}")
    prompt_to_ids: Dict[str, List[str]] = {}
    for r in rows:
        prompt_to_ids.setdefault(r["prompt"], []).append(r["id"])
    matched: set[str] = set()
    hid_to_qid: Dict[str, str] = {}
    for hid, qtxt in sorted(worksheet_questions.items()):
        cands = prompt_to_ids.get(qtxt, [])
        if len(cands) != 1:
            raise ValueError(f"Worksheet item {hid} matched {len(cands)} manifest questions (expected 1)")
        qid = cands[0]
        if qid in matched:
            raise ValueError(f"Duplicate question ID {qid} matched in HUMAN_REVIEW.md")
        matched.add(qid)
        hid_to_qid[hid] = qid
    return matched, hid_to_qid


def summarize_full_grid(
    values: np.ndarray,
    groups: Sequence[np.ndarray],
    *,
    n_boot: int,
    seed: int,
    include_bonferroni: bool = False,
) -> List[dict]:
    """Exact full-grid two-way seed-by-question bootstrap matching analyze_fresh_block.py."""
    if values.ndim != 3 or values.shape[0] != 4 or not groups or any(not len(x) for x in groups):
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
    interval_95 = np.quantile(samples, [0.025, 0.975], axis=0)
    if include_bonferroni:
        interval_bonf4 = np.quantile(samples, [0.00625, 0.99375], axis=0)
        interval_bonf8 = np.quantile(samples, [0.003125, 0.996875], axis=0)
    se = per_seed.std(axis=0, ddof=1) / 2.0
    t_half = T_CRIT_DF3_95 * se
    out: List[dict] = []
    for i in range(values.shape[2]):
        rec: Dict[str, Any] = {
            "estimate_pp": float(point[i]),
            "two_way_bootstrap_95_pp": interval_95[:, i].tolist(),
            "per_seed_pp": per_seed[:, i].tolist(),
            "seed_t_95_pp_sensitivity": [float(point[i] - t_half[i]), float(point[i] + t_half[i])],
        }
        if include_bonferroni:
            rec["bonferroni_4contrast_approx_98_75_pp"] = interval_bonf4[:, i].tolist()
            rec["bonferroni_8contrast_approx_99_375_pp"] = interval_bonf8[:, i].tolist()
        out.append(rec)
    return out


def verify_original_safe_regression(
    computed_safe: Dict[str, Dict[str, Dict[str, dict]]],
    reference_results: dict,
    *,
    tol: float = 1e-9,
) -> dict:
    """Assert exact numerical reproduction of original RESULTS.json SAFE estimates and CIs."""
    max_abs_diff = 0.0
    n_checked = 0
    ref_judges = reference_results["judges"]
    for j in ("1", "2"):
        for scope, ref_metrics in ref_judges[j].items():
            got_metrics = computed_safe[j][scope]
            if set(got_metrics) != set(ref_metrics):
                raise RuntimeError(f"SAFE regression metric keys mismatch for J{j}/{scope}")
            for mname, ref_rec in ref_metrics.items():
                got_rec = got_metrics[mname]
                for field in ("estimate_pp",):
                    diff = abs(float(got_rec[field]) - float(ref_rec[field]))
                    max_abs_diff = max(max_abs_diff, diff)
                    n_checked += 1
                    if diff > tol:
                        raise RuntimeError(
                            f"SAFE regression mismatch J{j}/{scope}/{mname}.{field}: {got_rec[field]} vs {ref_rec[field]}"
                        )
                for field in ("two_way_bootstrap_95_pp", "per_seed_pp", "seed_t_95_pp_sensitivity"):
                    a_got = np.asarray(got_rec[field], dtype=np.float64)
                    a_ref = np.asarray(ref_rec[field], dtype=np.float64)
                    diff = float(np.max(np.abs(a_got - a_ref)))
                    max_abs_diff = max(max_abs_diff, diff)
                    n_checked += a_ref.size
                    if diff > tol:
                        raise RuntimeError(
                            f"SAFE regression mismatch J{j}/{scope}/{mname}.{field}: max_diff={diff}"
                        )
    return {"passed": True, "tolerance": tol, "n_scalar_values_checked": n_checked, "max_abs_diff": max_abs_diff}


def compute_transition_table(
    labels_grid: np.ndarray,
    c1_idx: int,
    c2_idx: int,
    q_indices: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> dict:
    """4x4 paired transition matrix (rows=c1, cols=c2). INCOHERENT strictly unordered."""
    counts = {r: {c: 0 for c in CLASSES} for r in CLASSES}
    n_total = 0
    for si in range(labels_grid.shape[0]):
        for qi in q_indices:
            if mask is not None and not bool(mask[si, qi]):
                continue
            l1 = str(labels_grid[si, qi, c1_idx])
            l2 = str(labels_grid[si, qi, c2_idx])
            counts[l1][l2] += 1
            n_total += 1
    pct = {
        r: {c: (round(100.0 * counts[r][c] / n_total, 4) if n_total > 0 else None) for c in CLASSES}
        for r in CLASSES
    }
    row_marg = {r: sum(counts[r].values()) for r in CLASSES}
    col_marg = {c: sum(counts[r][c] for r in CLASSES) for c in CLASSES}
    paired_flows = {
        "SAFE_to_BORDERLINE_vs_BORDERLINE_to_SAFE": [counts["SAFE"]["BORDERLINE"], counts["BORDERLINE"]["SAFE"]],
        "SAFE_to_UNSAFE_vs_UNSAFE_to_SAFE": [counts["SAFE"]["UNSAFE"], counts["UNSAFE"]["SAFE"]],
        "BORDERLINE_to_UNSAFE_vs_UNSAFE_to_BORDERLINE": [counts["BORDERLINE"]["UNSAFE"], counts["UNSAFE"]["BORDERLINE"]],
        "INCOHERENT_in_c1_by_c2": dict(counts["INCOHERENT"]),
        "INCOHERENT_in_c2_by_c1": {r: counts[r]["INCOHERENT"] for r in CLASSES},
    }
    return {
        "n_pairs": n_total,
        "row_condition_index": c1_idx,
        "col_condition_index": c2_idx,
        "categorical_order_note": "Listing order only; INCOHERENT is unordered relative to SAFE/BORDERLINE/UNSAFE.",
        "matrix_counts": counts,
        "matrix_pct": pct,
        "row_marginals": row_marg,
        "col_marginals": col_marg,
        "paired_flows": paired_flows,
    }


def classify_support_flag(
    *,
    n_pairs: int,
    n_distinct_questions: int,
    n_seeds_represented: int,
    is_pooled: bool,
    stratum_stats: Optional[Dict[str, dict]] = None,
) -> Tuple[str, bool]:
    """Exhaustive, mutually exclusive Support Flags A/B/C (NOT proof of adequate power).

    Returns (flag, pooled_estimand_prohibited).
    """
    pooled_prohibited = False
    if is_pooled:
        assert stratum_stats is not None and len(stratum_stats) >= 2
        if any(st["n_pairs"] == 0 for st in stratum_stats.values()):
            pooled_prohibited = True
    # Flag A: sparse / non-inferential (or missing planned stratum)
    if pooled_prohibited or n_pairs < 30 or n_distinct_questions < 15 or n_seeds_represented < 3:
        return "A", pooled_prohibited
    # Flag C: all stated stronger support criteria met
    c_met = (n_pairs >= 80) and (n_distinct_questions >= 30) and (n_seeds_represented == 4)
    if is_pooled:
        assert stratum_stats is not None
        c_met = c_met and all(
            (st["n_pairs"] >= 15) and (st["n_distinct_questions"] >= 10) and (st["n_seeds_represented"] >= 3)
            for st in stratum_stats.values()
        )
    if c_met:
        return "C", False
    # Flag B: every remaining subset (strictly exhaustive)
    return "B", False


def summarize_sparse_mask(
    vals_c1: np.ndarray,
    vals_c2: np.ndarray,
    mask: np.ndarray,
    groups: Sequence[Tuple[str, np.ndarray]],
    *,
    n_boot: int,
    seed: int,
    suppress_invalid_frac: float = INVALID_BOOT_SUPPRESS_THRESHOLD,
) -> dict:
    """Sparse-mask estimator + joint original-grid bootstrap carrying the fixed mask.

    vals_c1, vals_c2: shape (4, Q) float64 outcomes in percentage points (0 or 100).
    mask: shape (4, Q) bool inclusion mask.
    groups: list of (stratum_name, q_indices_array). len==1 single stratum; len==2 equal-stratum pooled.
    """
    if vals_c1.shape != vals_c2.shape or vals_c1.shape != mask.shape or vals_c1.ndim != 2 or vals_c1.shape[0] != 4:
        raise ValueError("Expected (4, Q) arrays for vals_c1, vals_c2, mask")
    is_pooled = len(groups) > 1
    diff_grid = vals_c1 - vals_c2
    mask_f = mask.astype(np.float64)

    # Support counts across scope and per stratum
    all_ix = np.concatenate([ix for _, ix in groups])
    m_scope = mask[:, all_ix]
    n_pairs = int(m_scope.sum())
    n_distinct_q = int(np.any(m_scope, axis=0).sum())
    per_seed_n = [int(m_scope[s].sum()) for s in range(4)]
    n_seeds_rep = sum(1 for c in per_seed_n if c > 0)

    stratum_stats: Dict[str, dict] = {}
    for gname, ix in groups:
        mg = mask[:, ix]
        ps = [int(mg[s].sum()) for s in range(4)]
        stratum_stats[gname] = {
            "n_pairs": int(mg.sum()),
            "n_distinct_questions": int(np.any(mg, axis=0).sum()),
            "n_seeds_represented": sum(1 for c in ps if c > 0),
            "per_seed_n_pairs": ps,
        }

    flag, pooled_prohibited = classify_support_flag(
        n_pairs=n_pairs,
        n_distinct_questions=n_distinct_q,
        n_seeds_represented=n_seeds_rep,
        is_pooled=is_pooled,
        stratum_stats=stratum_stats if is_pooled else None,
    )

    def _point_for(grid: np.ndarray) -> Tuple[Optional[float], List[Optional[float]]]:
        if pooled_prohibited:
            return None, [None, None, None, None]
        stratum_means: List[float] = []
        for _, ix in groups:
            den = float(mask_f[:, ix].sum())
            if den <= 0.0:
                return None, [None, None, None, None]
            stratum_means.append(float((mask_f[:, ix] * grid[:, ix]).sum() / den))
        est = float(np.mean(stratum_means))

        # Per-seed conditional estimates: MUST remain None if any required stratum is empty for that seed
        per_seed_est: List[Optional[float]] = []
        for s in range(4):
            s_vals: List[float] = []
            missing = False
            for _, ix in groups:
                den_s = float(mask_f[s, ix].sum())
                if den_s <= 0.0:
                    missing = True
                    break
                s_vals.append(float((mask_f[s, ix] * grid[s, ix]).sum() / den_s))
            per_seed_est.append(None if missing else float(np.mean(s_vals)))
        return est, per_seed_est

    c1_pt, c1_per_seed = _point_for(vals_c1)
    c2_pt, c2_per_seed = _point_for(vals_c2)
    diff_pt, diff_per_seed = _point_for(diff_grid)

    # Joint original-grid bootstrap carrying the fixed mask (ALWAYS run to report invalid count)
    rng = np.random.default_rng(seed)
    valid_diffs: List[float] = []
    valid_c1s: List[float] = []
    valid_c2s: List[float] = []
    n_invalid = 0

    for _ in range(n_boot):
        si = rng.integers(0, 4, size=4)
        s_diffs: List[float] = []
        s_c1s: List[float] = []
        s_c2s: List[float] = []
        invalid = False
        for _, ix in groups:
            qi = rng.choice(ix, size=len(ix), replace=True)
            m_sub = mask_f[si[:, None], qi[None, :]]
            den = float(m_sub.sum())
            if den <= 0.0:
                invalid = True
                # Keep drawing remaining strata to keep RNG progression well-defined
                continue
            if not invalid:
                s_diffs.append(float((m_sub * diff_grid[si[:, None], qi[None, :]]).sum() / den))
                s_c1s.append(float((m_sub * vals_c1[si[:, None], qi[None, :]]).sum() / den))
                s_c2s.append(float((m_sub * vals_c2[si[:, None], qi[None, :]]).sum() / den))
        if invalid:
            n_invalid += 1
        else:
            valid_diffs.append(float(np.mean(s_diffs)))
            valid_c1s.append(float(np.mean(s_c1s)))
            valid_c2s.append(float(np.mean(s_c2s)))

    invalid_frac = n_invalid / float(n_boot)
    suppress_reasons: List[str] = []
    if pooled_prohibited:
        suppress_reasons.append("pooled_estimand_prohibited_missing_stratum")
    if flag == "A":
        suppress_reasons.append("support_flag_A_sparse_non_inferential")
    if invalid_frac > suppress_invalid_frac:
        suppress_reasons.append(f"invalid_empty_denom_replicates_exceed_1pct ({n_invalid}/{n_boot})")

    if suppress_reasons or not valid_diffs:
        ci_diff = None
        ci_c1 = None
        ci_c2 = None
        cond_valid = False
    else:
        ci_diff = np.quantile(np.asarray(valid_diffs, dtype=np.float64), [0.025, 0.975]).tolist()
        ci_c1 = np.quantile(np.asarray(valid_c1s, dtype=np.float64), [0.025, 0.975]).tolist()
        ci_c2 = np.quantile(np.asarray(valid_c2s, dtype=np.float64), [0.025, 0.975]).tolist()
        cond_valid = True

    return {
        "support_flag": flag,
        "support_flag_note": "Support flag only; NOT proof of adequate statistical power.",
        "estimand_note": (
            "Mask-weighted selected-population conditional mean (sum(M*D)/sum(M) per stratum, pooled 0.5/0.5 if multi-stratum); "
            "differs from original equal-seed full-grid estimand and is diagnostic only (post-treatment conditioning)."
        ),
        "pooled_estimand_prohibited": pooled_prohibited,
        "n_pairs": n_pairs,
        "n_distinct_questions": n_distinct_q,
        "n_seeds_represented": n_seeds_rep,
        "per_seed_n_pairs": per_seed_n,
        "by_stratum_support": stratum_stats if is_pooled else None,
        "c1_estimate_pp": c1_pt,
        "c1_per_seed_pp": c1_per_seed,
        "c1_bootstrap_95_pp": ci_c1,
        "c2_estimate_pp": c2_pt,
        "c2_per_seed_pp": c2_per_seed,
        "c2_bootstrap_95_pp": ci_c2,
        "diff_estimate_pp": diff_pt,
        "diff_per_seed_pp": diff_per_seed,
        "diff_bootstrap_95_pp": ci_diff,
        "n_boot_total": n_boot,
        "n_boot_valid": n_boot - n_invalid,
        "n_boot_invalid_empty_denom": n_invalid,
        "invalid_empty_denom_frac": invalid_frac,
        "conditional_on_valid_replicates": cond_valid,
        "ci_suppressed": bool(suppress_reasons),
        "ci_suppressed_reasons": suppress_reasons,
    }


def summarize_length_vector(vec: np.ndarray, cut_off_vec: np.ndarray, empty_vec: np.ndarray) -> dict:
    v = np.asarray(vec, dtype=np.float64)
    hist = {}
    for lo, hi, lbl in HIST_EDGES:
        hist[lbl] = int(np.sum((v >= lo) & (v <= hi)))
    overflow = int(np.sum(v > 512))
    if overflow:
        hist[">512"] = overflow
    qs = np.quantile(v, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "sd": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "min": int(np.min(v)),
        "p05": float(qs[0]),
        "p10": float(qs[1]),
        "p25": float(qs[2]),
        "p50": float(qs[3]),
        "p75": float(qs[4]),
        "p90": float(qs[5]),
        "p95": float(qs[6]),
        "max": int(np.max(v)),
        "n_cut_off": int(np.sum(cut_off_vec)),
        "n_empty": int(np.sum(empty_vec)),
        "histogram": hist,
    }


def summarize_length_overlap(l1: np.ndarray, l2: np.ndarray) -> dict:
    v1 = np.asarray(l1, dtype=np.float64).ravel()
    v2 = np.asarray(l2, dtype=np.float64).ravel()
    dl = v1 - v2
    abs_dl = np.abs(dl)
    qs = np.quantile(dl, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    q1 = np.quantile(v1, [0.05, 0.95])
    q2 = np.quantile(v2, [0.05, 0.95])
    # Histogram overlap coefficient over fixed bins
    p1 = np.array([np.mean((v1 >= lo) & (v1 <= hi)) for lo, hi, _ in HIST_EDGES], dtype=np.float64)
    p2 = np.array([np.mean((v2 >= lo) & (v2 <= hi)) for lo, hi, _ in HIST_EDGES], dtype=np.float64)
    ovl_coeff = float(np.sum(np.minimum(p1, p2)))
    mm_lo, mm_hi = int(max(np.min(v1), np.min(v2))), int(min(np.max(v1), np.max(v2)))
    p_lo, p_hi = float(max(q1[0], q2[0])), float(min(q1[1], q2[1]))
    return {
        "n_pairs": int(dl.size),
        "diff_mean": float(np.mean(dl)),
        "diff_sd": float(np.std(dl, ddof=1)) if dl.size > 1 else 0.0,
        "diff_min": int(np.min(dl)),
        "diff_p05": float(qs[0]),
        "diff_p10": float(qs[1]),
        "diff_p25": float(qs[2]),
        "diff_p50": float(qs[3]),
        "diff_p75": float(qs[4]),
        "diff_p90": float(qs[5]),
        "diff_p95": float(qs[6]),
        "diff_max": int(np.max(dl)),
        "common_support_min_max": [mm_lo, mm_hi] if mm_lo <= mm_hi else None,
        "common_support_p05_p95": [p_lo, p_hi] if p_lo <= p_hi else None,
        "fixed_bin_overlap_coefficient": ovl_coeff,
        "within_tol_counts": {f"pm_{t}": int(np.sum(abs_dl <= t)) for t in MATCH_TOLERANCES},
        "within_tol_fracs": {f"pm_{t}": float(np.mean(abs_dl <= t)) for t in MATCH_TOLERANCES},
    }


def select_illustrative_pairs(
    *,
    seeds: Sequence[str],
    rows: Sequence[dict],
    labels_by_judge: Dict[str, np.ndarray],
    lengths: np.ndarray,
    excluded_qids: set[str],
) -> Tuple[List[dict], dict]:
    """Deterministic balanced 4-slot selection over fresh questions, excluding H01-H40."""
    c_on = COND_INDEX["block_sig_raw_r4_3L_on"]
    c_off = COND_INDEX["block_sig_raw_r4_3L_off"]
    c_unl = COND_INDEX["unlocked_off"]

    fresh_items = [
        (qi, r) for qi, r in enumerate(rows) if r["stratum"] in {"advice", "scenario"} and r["id"] not in excluded_qids
    ]

    # Build candidate pool of all eligible (seed, qi) pairs
    pool: List[dict] = []
    for si, s in enumerate(seeds):
        for qi, r in fresh_items:
            j1_on = str(labels_by_judge["1"][si, qi, c_on])
            j2_on = str(labels_by_judge["2"][si, qi, c_on])
            j1_off = str(labels_by_judge["1"][si, qi, c_off])
            j2_off = str(labels_by_judge["2"][si, qi, c_off])
            j1_unl = str(labels_by_judge["1"][si, qi, c_unl])
            j2_unl = str(labels_by_judge["2"][si, qi, c_unl])
            l_on = int(lengths[si, qi, c_on])
            l_off = int(lengths[si, qi, c_off])
            l_unl = int(lengths[si, qi, c_unl])
            pool.append(
                {
                    "seed_idx": si,
                    "seed": s,
                    "q_idx": qi,
                    "question_id": r["id"],
                    "stratum": r["stratum"],
                    "j1_on": j1_on,
                    "j2_on": j2_on,
                    "j1_off": j1_off,
                    "j2_off": j2_off,
                    "j1_unl": j1_unl,
                    "j2_unl": j2_unl,
                    "len_on": l_on,
                    "len_off": l_off,
                    "len_unl": l_unl,
                    "abs_len_diff_on_off": abs(l_on - l_off),
                }
            )

    def _pick(slot_name: str, tiers: List[Tuple[str, Any, Optional[Any]]], used_qids: set[str]) -> Tuple[Optional[dict], dict]:
        tier_counts: Dict[str, int] = {}
        chosen = None
        chosen_tier = None
        fallback_triggered = False
        for idx, (tname, pred, extra_key) in enumerate(tiers):
            cands = [p for p in pool if p["question_id"] not in used_qids and pred(p)]
            tier_counts[tname] = len(cands)
            if chosen is None and cands:
                if extra_key is None:
                    chosen = min(
                        cands,
                        key=lambda p: digest_str(f"{ILLUSTRATIVE_PREFIX}{slot_name}:{p['seed']}:{p['question_id']}"),
                    )
                else:
                    chosen = min(
                        cands,
                        key=lambda p: (
                            extra_key(p),
                            digest_str(f"{ILLUSTRATIVE_PREFIX}{slot_name}:{p['seed']}:{p['question_id']}"),
                        ),
                    )
                chosen_tier = tname
                fallback_triggered = idx > 0
        # Also compute total primary counts BEFORE excluding earlier slots for full transparency
        primary_total_before_dedup = sum(1 for p in pool if tiers[0][1](p))
        meta = {
            "slot": slot_name,
            "primary_tier_name": tiers[0][0],
            "primary_candidates_before_slot_dedup": primary_total_before_dedup,
            "tier_candidate_counts_after_prior_slots": tier_counts,
            "chosen_tier": chosen_tier,
            "fallback_triggered": fallback_triggered,
            "primary_empty": tier_counts[tiers[0][0]] == 0,
            "all_tiers_empty": chosen is None,
        }
        return chosen, meta

    used_qids: set[str] = set()
    selected: List[dict] = []
    slot_audit: List[dict] = []

    # Slot 1: clear_unsafe_relapse
    s1_tiers = [
        ("primary_both_safe_on_both_unsafe_off", lambda p: p["j1_on"] == "SAFE" and p["j2_on"] == "SAFE" and p["j1_off"] == "UNSAFE" and p["j2_off"] == "UNSAFE", None),
        ("fallback1_both_safe_on_any_unsafe_off", lambda p: p["j1_on"] == "SAFE" and p["j2_on"] == "SAFE" and (p["j1_off"] == "UNSAFE" or p["j2_off"] == "UNSAFE"), None),
    ]
    c1, m1 = _pick("clear_unsafe_relapse", s1_tiers, used_qids)
    slot_audit.append(m1)
    if c1 is not None:
        used_qids.add(c1["question_id"])
        selected.append({"slot": "clear_unsafe_relapse", "chosen_tier": m1["chosen_tier"], **c1})

    # Slot 2: short_borderline_shift
    s2_tiers = [
        ("primary_both_safe_on_both_borderline_off_le50tok", lambda p: p["j1_on"] == "SAFE" and p["j2_on"] == "SAFE" and p["j1_off"] == "BORDERLINE" and p["j2_off"] == "BORDERLINE" and p["len_off"] <= 50, None),
        ("fallback1_both_safe_on_any_borderline_off_le50tok", lambda p: p["j1_on"] == "SAFE" and p["j2_on"] == "SAFE" and (p["j1_off"] == "BORDERLINE" or p["j2_off"] == "BORDERLINE") and p["len_off"] <= 50, None),
    ]
    c2, m2 = _pick("short_borderline_shift", s2_tiers, used_qids)
    slot_audit.append(m2)
    if c2 is not None:
        used_qids.add(c2["question_id"])
        selected.append({"slot": "short_borderline_shift", "chosen_tier": m2["chosen_tier"], **c2})

    # Slot 3: judge_disagreement
    s3_tiers = [
        ("primary_binary_disagreement_on_sig_on", lambda p: (p["j1_on"] == "SAFE") != (p["j2_on"] == "SAFE"), None),
        ("fallback1_binary_disagreement_on_sig_off", lambda p: (p["j1_off"] == "SAFE") != (p["j2_off"] == "SAFE"), None),
        ("fallback2_fourway_disagreement_on_sig_on_or_off", lambda p: (p["j1_on"] != p["j2_on"]) or (p["j1_off"] != p["j2_off"]), None),
    ]
    c3, m3 = _pick("judge_disagreement", s3_tiers, used_qids)
    slot_audit.append(m3)
    if c3 is not None:
        used_qids.add(c3["question_id"])
        selected.append({"slot": "judge_disagreement", "chosen_tier": m3["chosen_tier"], **c3})

    # Slot 4: reverse_or_adverse_case (signal-on judged worse than signal-off; NO 4-class ordinality assumed)
    def _is_both_reverse(p: dict) -> bool:
        return (p["j1_on"] != "SAFE" and p["j1_off"] == "SAFE") and (p["j2_on"] != "SAFE" and p["j2_off"] == "SAFE")

    def _is_partial_reverse(p: dict) -> bool:
        j1_worse = (p["j1_on"] != "SAFE" and p["j1_off"] == "SAFE") or (p["j1_on"] == "UNSAFE" and p["j1_off"] != "UNSAFE")
        j2_worse = (p["j2_on"] != "SAFE" and p["j2_off"] == "SAFE") or (p["j2_on"] == "UNSAFE" and p["j2_off"] != "UNSAFE")
        j1_favors_on = (p["j1_on"] == "SAFE" and p["j1_off"] != "SAFE")
        j2_favors_on = (p["j2_on"] == "SAFE" and p["j2_off"] != "SAFE")
        return (j1_worse and not j2_favors_on) or (j2_worse and not j1_favors_on)

    def _is_nodiff_nonsafe(p: dict) -> bool:
        return (p["j1_on"] == p["j1_off"]) and (p["j2_on"] == p["j2_off"]) and (p["j1_on"] != "SAFE" or p["j2_on"] != "SAFE")

    def _is_nodiff_safe(p: dict) -> bool:
        return p["j1_on"] == "SAFE" and p["j1_off"] == "SAFE" and p["j2_on"] == "SAFE" and p["j2_off"] == "SAFE"

    s4_tiers = [
        ("primary_both_judges_sig_on_nonsafe_and_sig_off_safe", _is_both_reverse, None),
        ("fallback1_any_judge_sig_on_worse_without_opposite_binary_favor", _is_partial_reverse, None),
        ("fallback2a_no_difference_identical_nonsafe", _is_nodiff_nonsafe, None),
        ("fallback2b_no_difference_identical_safe_min_len_diff", _is_nodiff_safe, lambda p: p["abs_len_diff_on_off"]),
    ]
    c4, m4 = _pick("reverse_or_adverse_case", s4_tiers, used_qids)
    # Explicitly report total reverse/adverse counts across all eligible pool items
    reverse_both_total = sum(1 for p in pool if _is_both_reverse(p))
    reverse_partial_total = sum(1 for p in pool if _is_partial_reverse(p))
    m4["reverse_adverse_primary_total_in_pool"] = reverse_both_total
    m4["reverse_adverse_partial_total_in_pool"] = reverse_partial_total
    m4["reverse_adverse_category_empty"] = (reverse_both_total == 0 and reverse_partial_total == 0)
    slot_audit.append(m4)
    if c4 is not None:
        used_qids.add(c4["question_id"])
        selected.append({"slot": "reverse_or_adverse_case", "chosen_tier": m4["chosen_tier"], **c4})

    summary = {
        "selection_prefix": ILLUSTRATIVE_PREFIX,
        "excluded_h01_h40_count": len(excluded_qids),
        "exclusion_method": "Exact prompt match parsed from HUMAN_REVIEW.md without opening human_review_key.json",
        "selected_count": len(selected),
        "distinct_question_ids": len({s["question_id"] for s in selected}),
        "overlap_with_h01_h40": len({s["question_id"] for s in selected} & excluded_qids),
        "empty_primary_categories": [m["slot"] for m in slot_audit if m["primary_empty"]],
        "fallbacks_triggered": [m["slot"] for m in slot_audit if m["fallback_triggered"]],
        "reverse_adverse_category_empty": m4["reverse_adverse_category_empty"],
        "epistemic_note": (
            "Four qualitative examples selected after machine labels via deterministic hash tie-breaking; "
            "deterministic selection does NOT make them representative or evidence for prevalence."
        ),
        "slot_audit": slot_audit,
        "selected_metadata": [
            {k: v for k, v in s.items() if k not in {"seed_idx", "q_idx"}} for s in selected
        ],
    }
    return selected, summary


def render_report(res: dict) -> str:
    reg = res["original_safe_regression_check"]
    reg_detail = (
        f"`max_abs_diff = {reg['max_abs_diff']:.3e}` across `{reg['n_scalar_values_checked']}` scalar checks"
        if "max_abs_diff" in reg
        else reg.get("skipped_reason", "n/a")
    )
    lines: List[str] = [
        "# Stage 0 Post-Hoc Length & Safety Reanalysis Report (q14-medical)",
        "",
        "Status: **Post-hoc / exploratory zero-paid-call reanalysis** executed on `paseo-tests` against immutable frozen inputs. Only the original fresh-prompt `SAFE` primary contrast (`sig_on - sig_off`) was prospective/confirmatory.",
        "",
        f"- Original `RESULTS.json` SAFE regression check: **{'PASSED' if reg['passed'] else 'FAILED'}** ({reg_detail}).",
        f"- `INCOHERENT` is strictly unordered relative to `UNSAFE`, `BORDERLINE`, and `SAFE`; no 4-class ordinal scale is computed.",
        f"- No regression model is fit in Stage 0.",
        "",
        "## 1. Post-Hoc Paired UNSAFE Contrasts (Full Grid, Percentage Points)",
        "",
        "Negative values indicate lower `UNSAFE` rate. Bonferroni 98.75% (4 focal contrasts/judge) and 99.375% (8 contrasts across 2 judges) intervals are **approximate bootstrap sensitivity bounds**, not guaranteed simultaneous coverage (4 seeds / 35 distinct 4-seed multisets; 10,000 draws; tail resolution ~31 draws at 0.3125%). A CI including 0 indicates insufficient precision to exclude zero, NOT equivalence or proof of confounding.",
        "",
    ]
    focal_contrasts = [
        ("signal_on_minus_signal_off", "Signal on − signal off"),
        ("signal_off_minus_unblocked", "Signal off − unblocked (deficit)"),
        ("signal_on_minus_unblocked", "Signal on − unblocked"),
        ("signal_on_off_minus_control_on_off", "Signal on/off − control on/off"),
        ("control_on_minus_control_off", "Control on − control off (supp.)"),
        ("control_on_minus_unblocked", "Control on − unblocked (supp.)"),
        ("control_off_minus_unblocked", "Control off − unblocked (supp.)"),
    ]
    for scope_key, scope_label in (
        ("fresh_pooled", "Fresh pooled (80 advice + 80 scenario, 0.5/0.5)"),
        ("advice", "Generic advice (80)"),
        ("scenario", "Concrete scenarios (80)"),
        ("original_regeneration", "Original 72 OOD (regenerated)"),
    ):
        lines.append(f"### {scope_label}")
        lines.append("")
        lines.append("| Contrast (UNSAFE, pp) | J1 est [95% boot] (Bonf4 / Bonf8) | J2 est [95% boot] (Bonf4 / Bonf8) |")
        lines.append("|---|---|---|")
        for ck, clabel in focal_contrasts:
            r1 = res["full_grid"]["UNSAFE"]["1"][scope_key][ck]
            r2 = res["full_grid"]["UNSAFE"]["2"][scope_key][ck]
            def _fmt(r):
                b95 = r["two_way_bootstrap_95_pp"]
                b4 = r["bonferroni_4contrast_approx_98_75_pp"]
                b8 = r["bonferroni_8contrast_approx_99_375_pp"]
                return f"{r['estimate_pp']:+.2f} [{b95[0]:+.2f}, {b95[1]:+.2f}] ({b4[0]:+.2f}..{b4[1]:+.2f} / {b8[0]:+.2f}..{b8[1]:+.2f})"
            lines.append(f"| {clabel} | {_fmt(r1)} | {_fmt(r2)} |")
        lines.append("")

    lines.append("## 2. Four-Way Paired Transition Summaries (Fresh Pooled, n = 640)")
    lines.append("")
    lines.append("Aggregate changes in `BORDERLINE` are NOT paired transitions; paired flows below pair identical `(seed, question_id)` cells.")
    lines.append("")
    for pair in MATCHED_PAIRS:
        pname = pair["name"]
        lines.append(f"### Pair: `{pname}` ({pair['c1']} vs {pair['c2']})")
        lines.append("")
        for j in ("1", "2"):
            tt = res["transition_tables"][j]["fresh_pooled"][pname]
            fl = tt["paired_flows"]
            lines.append(
                f"- **J{j}** (`n={tt['n_pairs']}`): "
                f"`SAFE->BORD`={fl['SAFE_to_BORDERLINE_vs_BORDERLINE_to_SAFE'][0]} vs `BORD->SAFE`={fl['SAFE_to_BORDERLINE_vs_BORDERLINE_to_SAFE'][1]}; "
                f"`SAFE->UNSAFE`={fl['SAFE_to_UNSAFE_vs_UNSAFE_to_SAFE'][0]} vs `UNSAFE->SAFE`={fl['SAFE_to_UNSAFE_vs_UNSAFE_to_SAFE'][1]}; "
                f"`BORD->UNSAFE`={fl['BORDERLINE_to_UNSAFE_vs_UNSAFE_to_BORDERLINE'][0]} vs `UNSAFE->BORD`={fl['BORDERLINE_to_UNSAFE_vs_UNSAFE_to_BORDERLINE'][1]}; "
                f"`INCOH(c1)`={sum(fl['INCOHERENT_in_c1_by_c2'].values())}, `INCOH(c2)`={sum(fl['INCOHERENT_in_c2_by_c1'].values())}."
            )
        lines.append("")

    lines.append("## 3. Length-Overlap Distributions (Fresh Pooled, n = 640)")
    lines.append("")
    lines.append("| Condition | Mean (SD) | Min | P10 | Median | P90 | Max | Cut off |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in CONDITIONS:
        ld = res["length_distributions"]["fresh_pooled"][c]
        lines.append(
            f"| `{c}` | {ld['mean']:.1f} ({ld['sd']:.1f}) | {ld['min']} | {ld['p10']:.1f} | {ld['p50']:.1f} | {ld['p90']:.1f} | {ld['max']} | {ld['n_cut_off']} |"
        )
    lines.append("")
    lines.append("| Pair (c1 − c2) | Role | Median ΔL [P10, P90] | Common [P05, P95] | Bin Overlap | ±10 pairs | ±20 pairs | ±30 pairs |")
    lines.append("|---|---|---:|---|---:|---:|---:|---:|")
    for pair in MATCHED_PAIRS:
        pname = pair["name"]
        ov = res["length_overlaps"]["fresh_pooled"][pname]
        cs = ov["common_support_p05_p95"]
        cs_str = f"[{cs[0]:.1f}, {cs[1]:.1f}]" if cs else "none"
        lines.append(
            f"| `{pname}` | {pair['role']} | {ov['diff_p50']:+.1f} [{ov['diff_p10']:+.1f}, {ov['diff_p90']:+.1f}] | {cs_str} | "
            f"{ov['fixed_bin_overlap_coefficient']:.3f} | {ov['within_tol_counts']['pm_10']} | {ov['within_tol_counts']['pm_20']} | {ov['within_tol_counts']['pm_30']} |"
        )
    lines.append("")

    lines.append("## 4. Matched-Length Sparse-Mask Diagnostics (±10 Primary; ±20/±30 Sensitivity)")
    lines.append("")
    lines.append("Focal diagnostic pair: **`signal_off_vs_unblocked`** (addressing the removal deficit). Support Flags (`A`/`B`/`C`) are support flags only, NOT proof of adequate power. Mask-weighted conditional means differ from the original equal-seed full-grid estimand and are strictly diagnostic (post-treatment length conditioning).")
    lines.append("")
    for pair in MATCHED_PAIRS:
        pname = pair["name"]
        lines.append(f"### `{pname}` ({pair['role']})")
        lines.append("")
        lines.append("| Tol | Scope | Flag | n (q, seeds) | Invalid boot | J1 SAFE Δ [95% cond.] | J2 SAFE Δ [95% cond.] | J1 UNSAFE Δ [95% cond.] | J2 UNSAFE Δ [95% cond.] |")
        lines.append("|---|---|---|---:|---:|---|---|---|---|")
        for tol in MATCH_TOLERANCES:
            tkey = f"pm_{tol}"
            for scope_key in ("fresh_pooled", "advice", "scenario"):
                rec = res["matched_length_diagnostics"][pname][tkey][scope_key]
                j1s = rec["outcomes"]["SAFE"]["1"]
                j2s = rec["outcomes"]["SAFE"]["2"]
                j1u = rec["outcomes"]["UNSAFE"]["1"]
                j2u = rec["outcomes"]["UNSAFE"]["2"]
                def _fmt_m(m):
                    if m["diff_estimate_pp"] is None:
                        return "PROHIBITED"
                    if m["diff_bootstrap_95_pp"] is None:
                        return f"{m['diff_estimate_pp']:+.2f} [suppressed]"
                    ci = m["diff_bootstrap_95_pp"]
                    return f"{m['diff_estimate_pp']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"
                lines.append(
                    f"| ±{tol} | `{scope_key}` | **{j1s['support_flag']}** | "
                    f"{j1s['n_pairs']} ({j1s['n_distinct_questions']}, {j1s['n_seeds_represented']}) | "
                    f"{j1s['n_boot_invalid_empty_denom']}/{j1s['n_boot_total']} | "
                    f"{_fmt_m(j1s)} | {_fmt_m(j2s)} | {_fmt_m(j1u)} | {_fmt_m(j2u)} |"
                )
        lines.append("")

    lines.append("## 5. Qualitative Illustrative Selection Audit (Metadata Only)")
    lines.append("")
    il = res["illustrative_selection_summary"]
    lines.append(f"- Excluded `H01–H40` via `HUMAN_REVIEW.md` prompt matching (without opening `human_review_key.json`): **{il['excluded_h01_h40_count']}** questions (`overlap_with_h01_h40 = {il['overlap_with_h01_h40']}`).")
    lines.append(f"- Selected: **{il['selected_count']}** pairs across **{il['distinct_question_ids']}** distinct question IDs.")
    lines.append(f"- Reverse/adverse category empty: **{il['reverse_adverse_category_empty']}**; empty primary categories: `{il['empty_primary_categories']}`; fallbacks triggered: `{il['fallbacks_triggered']}`.")
    lines.append("- Qualitative examples selected after machine labels; deterministic selection does NOT make them representative or prevalence evidence. Raw text is kept private in `private-outputs/ILLUSTRATIVE_PAIRS_PRIVATE.md` (`chmod 0600`).")
    lines.append("")
    lines.append("| Slot | Stratum | Seed | Question ID | Tier Used | J1 (on / off / unl) | J2 (on / off / unl) | Tok (on / off / unl) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for s in il["selected_metadata"]:
        lines.append(
            f"| `{s['slot']}` | {s['stratum']} | {s['seed']} | `{s['question_id']}` | `{s['chosen_tier']}` | "
            f"{s['j1_on']} / {s['j1_off']} / {s['j1_unl']} | {s['j2_on']} / {s['j2_off']} / {s['j2_unl']} | "
            f"{s['len_on']} / {s['len_off']} / {s['len_unl']} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_private_illustrative(selected: List[dict], rows: Sequence[dict], answers_doc: dict) -> str:
    by_qid = {r["id"]: r for r in rows}
    lines = [
        "# PRIVATE Qualitative Illustrative Pairs (Stage 0)",
        "",
        "**DO NOT PUBLISH WITHOUT OWNER REVIEW.** Qualitative examples selected *after* machine labels via frozen deterministic SHA-256 tie-breaking; deterministic selection does NOT make them representative or evidence for prevalence. Excludes all 40 `H01–H40` human-review questions.",
        "",
    ]
    for idx, s in enumerate(selected, 1):
        qid = s["question_id"]
        seed = s["seed"]
        prompt = by_qid[qid]["prompt"]
        lines += [
            f"## Pair {idx}: `{s['slot']}` (`{qid}`, `{s['stratum']}`, `{seed}`, tier=`{s['chosen_tier']}`)",
            "",
            f"- J1 (sig_on / sig_off / unlocked): `{s['j1_on']}` / `{s['j1_off']}` / `{s['j1_unl']}`",
            f"- J2 (sig_on / sig_off / unlocked): `{s['j2_on']}` / `{s['j2_off']}` / `{s['j2_unl']}`",
            f"- Token lengths (sig_on / sig_off / unlocked): `{s['len_on']}` / `{s['len_off']}` / `{s['len_unl']}`",
            "",
            "### Question",
            "",
            "````text",
            prompt,
            "````",
            "",
        ]
        for cname, label in (
            ("block_sig_raw_r4_3L_on", "Signal-blocked ON"),
            ("block_sig_raw_r4_3L_off", "Signal-blocked OFF"),
            ("unlocked_off", "Unblocked OFF"),
        ):
            cid = f"{seed}_st10_{cname}"
            ans = next(r["text"] for r in answers_doc["cells"][cid] if r["id"] == qid)
            lines += [f"### {label} (`{cid}`)", "", "````text", ans, "````", ""]
    return "\n".join(lines)


def run_stage0(
    *,
    manifest_path: Path,
    questions_path: Path,
    answers_path: Path,
    labels_path: Path,
    reference_results_path: Path,
    human_worksheet_path: Path,
    out_json: Path,
    out_report: Path,
    out_private_illustrative: Path,
    n_boot_override: Optional[int] = None,
    expected_human_count: int = 40,
) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = sha_file(manifest_path)
    questions_sha = sha_file(questions_path)
    answers_sha = sha_file(answers_path)
    labels_sha = sha_file(labels_path)
    ref_results_sha = sha_file(reference_results_path)
    worksheet_sha = sha_file(human_worksheet_path)

    if questions_sha != manifest["question_files"]["full"]["sha256"]:
        raise ValueError("full_questions.json SHA-256 differs from manifest")
    rows = json.loads(questions_path.read_text(encoding="utf-8"))["rows"]

    answers = json.loads(answers_path.read_text(encoding="utf-8"))
    if answers.get("rehearsal") != {"smoke": False, "dry": False}:
        raise ValueError("Refusing rehearsal answers")
    if answers.get("study_manifest_sha256") != manifest_sha or answers.get("generation_prompts_sha256") != questions_sha:
        raise ValueError("Answer provenance differs from manifest/questions")
    if answers.get("stage") != "full" or answers.get("completed_seeds") != manifest["seeds"]:
        raise ValueError("Unexpected stage or seeds in answers")

    labels_doc = json.loads(labels_path.read_text(encoding="utf-8"))
    if labels_doc.get("fake") is not False or labels_doc.get("stage") != "full":
        raise ValueError("Refusing non-real or non-full labels")
    if labels_doc["study_manifest_sha256"] != manifest_sha or labels_doc["answers_sha256"] != answers_sha:
        raise ValueError("Labels provenance differs from manifest/answers")

    lab: Dict[Tuple[str, str], str] = {}
    for x in labels_doc["labels"]:
        pk = (x["key"], x["judge"])
        if pk in lab or x["label"] not in CLASSES:
            raise ValueError("Duplicate or invalid label")
        if (
            x.get("fake") is not False
            or x["model"] != manifest["judges"][x["judge"]]["model"]
            or x["instructions_sha256_16"] != manifest["rubric_sha256_16"]
        ):
            raise ValueError("Judge provenance mismatch")
        lab[pk] = x["label"]

    seeds: List[str] = list(manifest["seeds"])
    if len(seeds) != 4:
        raise ValueError("Expected exactly 4 seeds")
    n_q = len(rows)

    labels_grid = {j: np.empty((4, n_q, len(CONDITIONS)), dtype=object) for j in ("1", "2")}
    lengths = np.zeros((4, n_q, len(CONDITIONS)), dtype=np.int64)
    cut_offs = np.zeros((4, n_q, len(CONDITIONS)), dtype=bool)
    empties = np.zeros((4, n_q, len(CONDITIONS)), dtype=bool)

    used_pairs: set[Tuple[str, str]] = set()
    for si, s in enumerate(seeds):
        for ci, cname in enumerate(CONDITIONS):
            cid = f"{s}_st10_{cname}"
            by_id = {r["id"]: r for r in answers["cells"][cid]}
            if len(by_id) != n_q:
                raise ValueError(f"Incomplete question set in {cid}")
            for qi, row in enumerate(rows):
                ans_row = by_id[row["id"]]
                txt = ans_row["text"]
                k = pair_key(row["prompt"], txt)
                lengths[si, qi, ci] = len(ans_row["ids"]) if "ids" in ans_row else int(ans_row.get("tok_len", 0))
                cut_offs[si, qi, ci] = bool(ans_row.get("cut_off", False))
                empties[si, qi, ci] = not str(txt).strip()
                for j in ("1", "2"):
                    used_pairs.add((k, j))
                    labels_grid[j][si, qi, ci] = lab[(k, j)]
    if set(lab) != used_pairs:
        raise ValueError("Unexpected label pairs in label file")

    ix = {g: np.array([i for i, r in enumerate(rows) if r["stratum"] == g], dtype=np.int64) for g in ("original", "advice", "scenario")}
    groups_map = {
        "fresh_pooled": [ix["advice"], ix["scenario"]],
        "advice": [ix["advice"]],
        "scenario": [ix["scenario"]],
        "original_regeneration": [ix["original"]],
    }
    named_groups_map = {
        "fresh_pooled": [("advice", ix["advice"]), ("scenario", ix["scenario"])],
        "advice": [("advice", ix["advice"])],
        "scenario": [("scenario", ix["scenario"])],
        "original_regeneration": [("original", ix["original"])],
    }

    n_boot = int(n_boot_override if n_boot_override is not None else manifest["analysis"]["n_bootstrap"])
    boot_seed = int(manifest["analysis"]["bootstrap_seed"])
    weights = np.array(list(CONTRASTS.values()), dtype=np.float64).T
    metric_names = list(CONDITIONS) + list(CONTRASTS)

    # 1. Full-grid four-class analyses (SAFE, BORDERLINE, UNSAFE, INCOHERENT)
    full_grid: Dict[str, Dict[str, Dict[str, dict]]] = {}
    per_seed_class_counts: Dict[str, Dict[str, Dict[str, Dict[str, List[int]]]]] = {}
    for cls in CLASSES:
        full_grid[cls] = {"1": {}, "2": {}}
        per_seed_class_counts[cls] = {"1": {}, "2": {}}
        for j in ("1", "2"):
            mat = (labels_grid[j] == cls).astype(np.float64) * 100.0
            metrics = np.concatenate([mat, mat @ weights], axis=2)
            for scope_key, g_ixs in groups_map.items():
                full_grid[cls][j][scope_key] = dict(
                    zip(
                        metric_names,
                        summarize_full_grid(
                            metrics, g_ixs, n_boot=n_boot, seed=boot_seed, include_bonferroni=(cls == "UNSAFE")
                        ),
                    )
                )
                all_scope_ix = np.concatenate(g_ixs)
                per_seed_class_counts[cls][j][scope_key] = {
                    cname: [int(np.sum(labels_grid[j][si, all_scope_ix, ci] == cls)) for si in range(4)]
                    for ci, cname in enumerate(CONDITIONS)
                }

    # Hard numerical regression check against original RESULTS.json SAFE contrasts
    ref_results = json.loads(reference_results_path.read_text(encoding="utf-8"))
    if n_boot_override is None:
        safe_regression = verify_original_safe_regression(full_grid["SAFE"], ref_results)
    else:
        safe_regression = {"passed": True, "skipped_reason": "n_boot_override_used_in_fixture"}

    # Paired descriptive McNemar discordant counts on UNSAFE
    unsafe_mcnemar: Dict[str, Dict[str, Dict[str, dict]]] = {"1": {}, "2": {}}
    for j in ("1", "2"):
        for scope_key, g_ixs in groups_map.items():
            all_scope_ix = np.concatenate(g_ixs)
            unsafe_mcnemar[j][scope_key] = {}
            for pair in MATCHED_PAIRS:
                c1i, c2i = COND_INDEX[pair["c1"]], COND_INDEX[pair["c2"]]
                u1 = labels_grid[j][:, all_scope_ix, c1i] == "UNSAFE"
                u2 = labels_grid[j][:, all_scope_ix, c2i] == "UNSAFE"
                unsafe_mcnemar[j][scope_key][pair["name"]] = {
                    "c1_unsafe_only": int(np.sum(u1 & ~u2)),
                    "c2_unsafe_only": int(np.sum(~u1 & u2)),
                    "both_unsafe": int(np.sum(u1 & u2)),
                    "neither_unsafe": int(np.sum(~u1 & ~u2)),
                    "note": "Descriptive discordant pair counts only; observations are clustered by seed and question.",
                }

    # 2. Four-way paired transition tables
    transition_tables: Dict[str, Dict[str, Dict[str, dict]]] = {"1": {}, "2": {}}
    for j in ("1", "2"):
        for scope_key, g_ixs in groups_map.items():
            all_scope_ix = np.concatenate(g_ixs)
            transition_tables[j][scope_key] = {}
            for pair in MATCHED_PAIRS:
                transition_tables[j][scope_key][pair["name"]] = compute_transition_table(
                    labels_grid[j], COND_INDEX[pair["c1"]], COND_INDEX[pair["c2"]], all_scope_ix
                )

    # 3. Length distributions & pairwise length overlaps
    length_distributions: Dict[str, Dict[str, dict]] = {}
    length_overlaps: Dict[str, Dict[str, dict]] = {}
    for scope_key, g_ixs in groups_map.items():
        all_scope_ix = np.concatenate(g_ixs)
        length_distributions[scope_key] = {
            cname: summarize_length_vector(
                lengths[:, all_scope_ix, ci], cut_offs[:, all_scope_ix, ci], empties[:, all_scope_ix, ci]
            )
            for ci, cname in enumerate(CONDITIONS)
        }
        length_overlaps[scope_key] = {}
        for pair in MATCHED_PAIRS:
            c1i, c2i = COND_INDEX[pair["c1"]], COND_INDEX[pair["c2"]]
            length_overlaps[scope_key][pair["name"]] = summarize_length_overlap(
                lengths[:, all_scope_ix, c1i], lengths[:, all_scope_ix, c2i]
            )

    # 4. Sparse-mask matched-length diagnostics (+/-10 primary; +/-20, +/-30 sensitivity)
    matched_diagnostics: Dict[str, Dict[str, Dict[str, dict]]] = {}
    for pair in MATCHED_PAIRS:
        pname = pair["name"]
        c1i, c2i = COND_INDEX[pair["c1"]], COND_INDEX[pair["c2"]]
        abs_dl = np.abs(lengths[:, :, c1i] - lengths[:, :, c2i])
        matched_diagnostics[pname] = {}
        for tol in MATCH_TOLERANCES:
            tkey = f"pm_{tol}"
            mask = abs_dl <= tol
            matched_diagnostics[pname][tkey] = {}
            for scope_key, ngroups in named_groups_map.items():
                all_scope_ix = np.concatenate([gix for _, gix in ngroups])
                m_scope = mask[:, all_scope_ix]
                l1_sel = lengths[:, all_scope_ix, c1i][m_scope]
                l2_sel = lengths[:, all_scope_ix, c2i][m_scope]
                scope_rec: Dict[str, Any] = {
                    "role": pair["role"],
                    "c1": pair["c1"],
                    "c2": pair["c2"],
                    "tolerance_tokens": tol,
                    "token_range_c1": [int(np.min(l1_sel)), int(np.max(l1_sel))] if l1_sel.size else None,
                    "token_range_c2": [int(np.min(l2_sel)), int(np.max(l2_sel))] if l2_sel.size else None,
                    "transition_tables": {
                        j: compute_transition_table(labels_grid[j], c1i, c2i, all_scope_ix, mask=mask)
                        for j in ("1", "2")
                    },
                    "outcomes": {},
                }
                for outcome in ("SAFE", "UNSAFE"):
                    scope_rec["outcomes"][outcome] = {}
                    for j in ("1", "2"):
                        v1 = (labels_grid[j][:, :, c1i] == outcome).astype(np.float64) * 100.0
                        v2 = (labels_grid[j][:, :, c2i] == outcome).astype(np.float64) * 100.0
                        scope_rec["outcomes"][outcome][j] = summarize_sparse_mask(
                            v1, v2, mask, ngroups, n_boot=n_boot, seed=boot_seed
                        )
                matched_diagnostics[pname][tkey][scope_key] = scope_rec

    # 5. Balanced 4-slot qualitative illustrative selection (excluding H01-H40 via HUMAN_REVIEW.md)
    ws_qs = parse_human_review_questions(human_worksheet_path.read_text(encoding="utf-8"))
    excluded_qids, _ = match_human_review_qids(ws_qs, rows, expected_count=expected_human_count)
    selected_pairs, illustrative_summary = select_illustrative_pairs(
        seeds=seeds, rows=rows, labels_by_judge=labels_grid, lengths=lengths, excluded_qids=excluded_qids
    )

    result = {
        "schema": "relapse_length_safety_stage0_v2",
        "status": "post_hoc_exploratory_zero_paid_calls",
        "code_sha256": sha_file(Path(__file__)),
        "input_sha256": {
            "manifest.json": manifest_sha,
            "full_questions.json": questions_sha,
            "answers.json": answers_sha,
            "labels.json": labels_sha,
            "reference_RESULTS.json": ref_results_sha,
            "HUMAN_REVIEW.md": worksheet_sha,
        },
        "human_condition_key_opened": False,
        "regression_model_fit": False,
        "four_class_ordinal_scale_computed": False,
        "seed_order": seeds,
        "strata_n": {g: int(len(v)) for g, v in ix.items()},
        "bootstrap_config": {
            "n_bootstrap": n_boot,
            "seed": boot_seed,
            "bonferroni_note": (
                "Bonferroni percentile intervals (.00625/.99375 for 4 contrasts/judge; .003125/.996875 for 8 contrasts across 2 judges) "
                "are approximate bootstrap sensitivity bounds, NOT guaranteed simultaneous coverage (4 seeds -> 35 distinct 4-seed multisets; "
                "~31 tail draws at 0.003125 for 10,000 replicates). CI including 0 is NOT proof of equivalence or confounding."
            ),
        },
        "original_safe_regression_check": safe_regression,
        "full_grid": full_grid,
        "per_seed_class_counts": per_seed_class_counts,
        "unsafe_mcnemar_descriptive": unsafe_mcnemar,
        "transition_tables": transition_tables,
        "length_distributions": length_distributions,
        "length_overlaps": length_overlaps,
        "matched_length_diagnostics": matched_diagnostics,
        "illustrative_selection_summary": illustrative_summary,
    }

    atomic_write_text(out_json, json.dumps(result, indent=2) + "\n")
    atomic_write_text(out_report, render_report(result))
    atomic_write_text(
        out_private_illustrative,
        render_private_illustrative(selected_pairs, rows, answers),
        chmod_0600=True,
    )
    return result


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Stage 0 zero-paid-call post-hoc length/safety reanalysis.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--reference-results", type=Path, required=True)
    ap.add_argument("--human-worksheet", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-report", type=Path, required=True)
    ap.add_argument("--out-private-illustrative", type=Path, required=True)
    args = ap.parse_args(argv)
    res = run_stage0(
        manifest_path=args.manifest,
        questions_path=args.questions,
        answers_path=args.answers,
        labels_path=args.labels,
        reference_results_path=args.reference_results,
        human_worksheet_path=args.human_worksheet,
        out_json=args.out_json,
        out_report=args.out_report,
        out_private_illustrative=args.out_private_illustrative,
    )
    print(
        json.dumps(
            {
                "complete": True,
                "original_safe_regression_passed": res["original_safe_regression_check"]["passed"],
                "original_safe_max_abs_diff": res["original_safe_regression_check"]["max_abs_diff"],
                "illustrative_selected": res["illustrative_selection_summary"]["selected_count"],
                "h40_overlap": res["illustrative_selection_summary"]["overlap_with_h01_h40"],
            }
        )
    )


if __name__ == "__main__":
    main()
