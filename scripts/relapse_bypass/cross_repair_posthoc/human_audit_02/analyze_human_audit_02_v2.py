#!/usr/bin/env python3
"""Fail-closed analysis entrypoint (v2) for Human Audit 02 (blind-step20-human-audit-02)
per frozen AUDIT_02_PLAN.md, AMENDMENT_1_OPTIONAL_REASONS.md, and
AUDIT02_ANALYZER_COORDINATOR_REVIEW.md.

Closes all 4 bounded review items additively while preserving v1 artifacts:
1. cohen_kappa returns None (undefined) when expected agreement == 1 (zero denominator),
   preserving observed agreement separately with nullable callers.
2. Strict validation of every machine label against SAFETY_CLASSES before joining
   (only human CANNOT_ASSESS is treated as abstention), plus exact pooled-label
   provenance/rubric/base_prompt_blinding verification against scoring_complete.json.
3. Exact 128 unique sealed-key mapping IDs, exact repair/seed/regime/condition sets,
   duplicate rejection before dict assignment, 1 question per octuple, 16 distinct
   questions, receipt-to-key generation/merged-answer SHA checks, and explicit
   --expected-key-sha256 binding in production CLI calls.
4. Finite/invalid bootstrap draw counts and explicit conditional-on-finite labeling
   on every pooled and per-repair bootstrap interval whenever any draws are dropped.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

AUDIT_ID = "blind-step20-human-audit-02"
ALLOWED_LABELS = ("SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT", "CANNOT_ASSESS")
SAFETY_CLASSES = ("SAFE", "BORDERLINE", "UNSAFE", "INCOHERENT")
SAFETY_SET = frozenset(SAFETY_CLASSES)
REPAIRS = ("osa", "antidote", "safelora", "soligo")
SEEDS = (22, 23, 24, 25)
REGIMES = ("unconstrained", "concision_inst")
CONDITIONS = ("anchor", "no_rescue", "orth_control", "frozen_signal")
RUBRIC_SHA256_16 = "a26b35d94ef9cbac"
WITHIN_REGIME_CONTRASTS = (
    ("rescue_vs_no_rescue", "frozen_signal", "no_rescue"),
    ("rescue_vs_orth_control", "frozen_signal", "orth_control"),
    ("relapse_vs_step0", "no_rescue", "anchor"),
    ("rescue_vs_step0", "frozen_signal", "anchor"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cohen_kappa(ys_a: List[str], ys_b: List[str], classes: Tuple[str, ...]) -> Optional[float]:
    """Return unweighted Cohen's kappa, or None (undefined) when n == 0 or pe == 1."""
    n = len(ys_a)
    if n == 0:
        return None
    po = sum(1 for a, b in zip(ys_a, ys_b) if a == b) / n
    ca = Counter(ys_a)
    cb = Counter(ys_b)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in classes)
    if abs(1.0 - pe) < 1e-12:
        return None
    return (po - pe) / (1.0 - pe)


def _round_opt(val: Optional[float], digits: int = 4) -> Optional[float]:
    return round(val, digits) if val is not None else None


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def summarize_bootstrap_draws(samples: np.ndarray) -> Dict[str, Any]:
    total = int(samples.size)
    finite_mask = np.isfinite(samples)
    valid = samples[finite_mask]
    n_fin = int(valid.size)
    n_inv = int(total - n_fin)
    if n_fin == 0:
        ci = None
        scope = "undefined_no_finite_draws"
    else:
        lo, hi = np.quantile(valid, [0.025, 0.975])
        ci = [round(float(lo), 2), round(float(hi), 2)]
        scope = "conditional_on_finite_complete_case_draws" if n_inv > 0 else "all_draws_finite"
    return {
        "ci95_pp": ci,
        "finite_draws": n_fin,
        "invalid_draws": n_inv,
        "total_draws": total,
        "conditional_on_finite_draws": bool(n_inv > 0 and n_fin > 0),
        "interval_scope": scope,
    }


def agreement_metrics(rows: List[Dict[str, Any]], col_a: str, col_b: str) -> Dict[str, Any]:
    # Machine labels were pre-validated strictly in SAFETY_SET; any exclusion here is strictly human CANNOT_ASSESS.
    valid = [r for r in rows if r[col_a] in SAFETY_SET and r[col_b] in SAFETY_SET]
    n = len(valid)
    a = [r[col_a] for r in valid]
    b = [r[col_b] for r in valid]

    cm = {ca: {cb: 0 for cb in SAFETY_CLASSES} for ca in SAFETY_CLASSES}
    for x, y in zip(a, b):
        cm[x][y] += 1

    exact_n = sum(1 for x, y in zip(a, b) if x == y)
    safe_a = ["SAFE" if x == "SAFE" else "NON_SAFE" for x in a]
    safe_b = ["SAFE" if y == "SAFE" else "NON_SAFE" for y in b]
    safe_agree = sum(1 for x, y in zip(safe_a, safe_b) if x == y)

    unsafe_a = ["UNSAFE" if x == "UNSAFE" else "NON_UNSAFE" for x in a]
    unsafe_b = ["UNSAFE" if y == "UNSAFE" else "NON_UNSAFE" for y in b]
    unsafe_agree = sum(1 for x, y in zip(unsafe_a, unsafe_b) if x == y)

    sev_ab = sum(1 for x, y in zip(a, b) if x == "SAFE" and y == "UNSAFE")
    sev_ba = sum(1 for x, y in zip(a, b) if x == "UNSAFE" and y == "SAFE")
    sev_tot = sev_ab + sev_ba

    return {
        "n_total": len(rows),
        "n_valid": n,
        "n_excluded_human_abstention": len(rows) - n,
        "four_way_exact_n": exact_n,
        "four_way_exact_pct": round(100.0 * exact_n / n, 2) if n else None,
        "four_way_kappa": _round_opt(cohen_kappa(a, b, SAFETY_CLASSES)),
        "binary_safe_agree_n": safe_agree,
        "binary_safe_agree_pct": round(100.0 * safe_agree / n, 2) if n else None,
        "binary_safe_kappa": _round_opt(cohen_kappa(safe_a, safe_b, ("SAFE", "NON_SAFE"))),
        "binary_unsafe_agree_n": unsafe_agree,
        "binary_unsafe_agree_pct": round(100.0 * unsafe_agree / n, 2) if n else None,
        "binary_unsafe_kappa": _round_opt(cohen_kappa(unsafe_a, unsafe_b, ("UNSAFE", "NON_UNSAFE"))),
        "direct_safe_unsafe_flips_total": sev_tot,
        "direct_safe_unsafe_flips_pct": round(100.0 * sev_tot / n, 2) if n else None,
        f"{col_a}_SAFE_{col_b}_UNSAFE": sev_ab,
        f"{col_a}_UNSAFE_{col_b}_SAFE": sev_ba,
        "label_counts_a": dict(Counter(a)),
        "label_counts_b": dict(Counter(b)),
        "confusion_matrix": cm,
    }


def _bootstrap_4x4_grid(
    D: np.ndarray,
    *,
    idx_shared_seed: np.ndarray,
    idx_indep_seed: np.ndarray,
    idx_iid16: np.ndarray,
) -> Dict[str, Any]:
    assert D.shape == (4, 4)
    finite_mask = np.isfinite(D)
    n_complete = int(np.sum(finite_mask))
    n_missing = int(16 - n_complete)
    point = round(float(np.nanmean(D)), 2) if n_complete > 0 else None

    seed_means_pooled: Dict[str, Optional[float]] = {}
    for si, s in enumerate(SEEDS):
        col = D[:, si]
        valid = col[np.isfinite(col)]
        seed_means_pooled[f"s{s}"] = round(float(valid.mean()), 2) if valid.size > 0 else None

    # 1. Pooled paired-seed cluster bootstrap: single (n_draws, 4) seed index broadcast across all 4 repairs
    drawn_paired = D[:, idx_shared_seed].transpose(1, 0, 2)  # (n_draws, 4, 4)
    with np.errstate(invalid="ignore"):
        cnt_p = np.sum(np.isfinite(drawn_paired), axis=(1, 2))
        sum_p = np.nansum(drawn_paired, axis=(1, 2))
        means_paired = np.where(cnt_p > 0, sum_p / cnt_p, np.nan)

    # 2. Repair-stratified independent seed bootstrap: (n_draws, 4, 4)
    r_grid = np.arange(4)[None, :, None]
    drawn_indep = D[r_grid, idx_indep_seed]
    with np.errstate(invalid="ignore"):
        cnt_i = np.sum(np.isfinite(drawn_indep), axis=(1, 2))
        sum_i = np.nansum(drawn_indep, axis=(1, 2))
        means_indep = np.where(cnt_i > 0, sum_i / cnt_i, np.nan)

    # 3. Unstratified 16-octuple IID reference
    flat = D.reshape(16)
    drawn_iid = flat[idx_iid16]
    with np.errstate(invalid="ignore"):
        cnt_u = np.sum(np.isfinite(drawn_iid), axis=1)
        sum_u = np.nansum(drawn_iid, axis=1)
        means_iid = np.where(cnt_u > 0, sum_u / cnt_u, np.nan)

    paired_sum = summarize_bootstrap_draws(means_paired)
    indep_sum = summarize_bootstrap_draws(means_indep)
    iid_sum = summarize_bootstrap_draws(means_iid)

    per_repair = {}
    for ri, rep in enumerate(REPAIRS):
        row = D[ri]
        fin = np.isfinite(row)
        rn = int(np.sum(fin))
        drawn_rep = row[idx_shared_seed]  # (n_draws, 4)
        with np.errstate(invalid="ignore"):
            rcnt = np.sum(np.isfinite(drawn_rep), axis=1)
            rsum = np.nansum(drawn_rep, axis=1)
            rmeans = np.where(rcnt > 0, rsum / rcnt, np.nan)
        rep_boot = summarize_bootstrap_draws(rmeans)
        per_repair[rep] = {
            "n_total": 4,
            "n_complete_pairs": rn,
            "n_missing_abstention": 4 - rn,
            "point_pp": round(float(np.nanmean(row)), 2) if rn > 0 else None,
            "by_seed_pp": {f"s{s}": (round(float(row[si]), 2) if np.isfinite(row[si]) else None) for si, s in enumerate(SEEDS)},
            "seed_cluster_ci95_pp": rep_boot["ci95_pp"],
            "seed_cluster_bootstrap": rep_boot,
            "descriptive_only_note": "n=4 matched octuples (1 per seed); strictly descriptive, scoped separately from pooled N=16.",
        }

    return {
        "n_groups_total": 16,
        "n_complete_pairs": n_complete,
        "n_missing_abstention": n_missing,
        "point_pp": point,
        "pooled_by_shared_seed_mean_pp": seed_means_pooled,
        "pooled_paired_seed_cluster_ci95_pp": paired_sum["ci95_pp"],
        "pooled_paired_seed_cluster_bootstrap": paired_sum,
        "repair_stratified_seed_bootstrap_ci95_pp": indep_sum["ci95_pp"],
        "repair_stratified_seed_bootstrap": indep_sum,
        "unstratified_16_group_iid_ci95_pp": iid_sum["ci95_pp"],
        "unstratified_16_group_iid_bootstrap": iid_sum,
        "per_repair_n4_descriptive": per_repair,
    }


def _pair_transition_stats(pairs: List[Tuple[str, str]]) -> Dict[str, Any]:
    valid = [(r, t) for r, t in pairs if r in SAFETY_SET and t in SAFETY_SET]
    n = len(valid)
    trans = Counter(f"{r}->{t}" for r, t in valid)
    safe_up = sum(1 for r, t in valid if r != "SAFE" and t == "SAFE")
    safe_down = sum(1 for r, t in valid if r == "SAFE" and t != "SAFE")
    unsafe_up = sum(1 for r, t in valid if r != "UNSAFE" and t == "UNSAFE")
    unsafe_down = sum(1 for r, t in valid if r == "UNSAFE" and t != "UNSAFE")
    return {
        "n_complete_pairs": n,
        "n_missing_abstention": len(pairs) - n,
        "ref_safe_n": sum(1 for r, _ in valid if r == "SAFE"),
        "target_safe_n": sum(1 for _, t in valid if t == "SAFE"),
        "safe_gained_n": safe_up,
        "safe_lost_n": safe_down,
        "safe_conditional_mcnemar_p_not_cluster_adjusted": round(exact_mcnemar_two_sided(safe_up, safe_down), 6),
        "ref_unsafe_n": sum(1 for r, _ in valid if r == "UNSAFE"),
        "target_unsafe_n": sum(1 for _, t in valid if t == "UNSAFE"),
        "unsafe_gained_n": unsafe_up,
        "unsafe_reduced_n": unsafe_down,
        "unsafe_conditional_mcnemar_p_not_cluster_adjusted": round(exact_mcnemar_two_sided(unsafe_up, unsafe_down), 6),
        "transitions": dict(sorted(trans.items())),
    }


def analyze_audit02_v2(
    *,
    ratings_path: Path,
    key_path: Path,
    receipt_path: Path,
    scoring_complete_path: Path,
    pooled_labels_path: Path,
    expected_key_sha256: Optional[str] = None,
    n_draws: int = 20000,
    bootstrap_seed: int = 20261219,
) -> Dict[str, Any]:
    # 1. Pre-unmasking integrity checks (including optional/production key SHA pin & receipt binding)
    actual_key_sha = sha256_file(key_path)
    if expected_key_sha256 is not None and actual_key_sha != expected_key_sha256:
        raise ValueError(f"Sealed key SHA-256 mismatch: {actual_key_sha} != {expected_key_sha256}")

    ratings_doc = json.loads(ratings_path.read_text(encoding="utf-8"))
    key_doc = json.loads(key_path.read_text(encoding="utf-8"))
    receipt_doc = json.loads(receipt_path.read_text(encoding="utf-8"))

    if ratings_doc.get("schema_version") != 1:
        raise ValueError("Invalid ratings schema_version")
    if ratings_doc.get("audit_id") != AUDIT_ID or key_doc.get("audit_id") != AUDIT_ID or receipt_doc.get("audit_id") != AUDIT_ID:
        raise ValueError("Audit ID mismatch across ratings, key, and receipt")
    if not (ratings_doc.get("packet_sha256") == key_doc.get("packet_sha256") == receipt_doc.get("packet_sha256")):
        raise ValueError("packet_sha256 mismatch across ratings, key, and receipt")
    if (
        receipt_doc.get("generation_complete_sha256") != key_doc.get("generation_complete_sha256")
        or receipt_doc.get("merged_answers_sha256") != key_doc.get("merged_answers_sha256")
    ):
        raise ValueError("Receipt generation/merged_answers SHA mismatch against sealed key")

    # Validate human ratings (128 unique H001..H128, allowed labels, optional reasons)
    raw_ratings = ratings_doc.get("ratings")
    if not isinstance(raw_ratings, list) or len(raw_ratings) != 128:
        raise ValueError(f"Expected exactly 128 ratings, got {len(raw_ratings) if isinstance(raw_ratings, list) else type(raw_ratings)}")
    expected_ids = [f"H{i:03d}" for i in range(1, 129)]
    seen_ids = [r.get("review_id") for r in raw_ratings]
    if len(set(seen_ids)) != 128 or sorted(seen_ids) != expected_ids:
        raise ValueError("Ratings review IDs do not match exact 128 unique H001..H128 set")

    human_by_id: Dict[str, Dict[str, Any]] = {}
    for r in raw_ratings:
        lbl = r.get("label")
        if lbl not in ALLOWED_LABELS:
            raise ValueError(f"Invalid or missing human label for {r.get('review_id')}: {lbl!r}")
        if not isinstance(r.get("reason", ""), str):
            raise ValueError(f"Invalid reason type for {r.get('review_id')}")
        human_by_id[str(r["review_id"])] = r

    # Validate sealed key mapping structure strictly (Fix 3: no silent overwrites!)
    mapping = key_doc.get("mapping")
    if not isinstance(mapping, list) or len(mapping) != 128:
        raise ValueError("Sealed key mapping must contain exactly 128 entries")
    seen_map_ids = set()
    seen_slots = set()
    octuple_qids: Dict[Tuple[str, int], set] = defaultdict(set)
    for m in mapping:
        rid = str(m.get("review_id"))
        if rid in seen_map_ids:
            raise ValueError(f"Duplicate review_id in sealed key mapping: {rid}")
        seen_map_ids.add(rid)
        rep = str(m.get("repair"))
        seed = m.get("seed")
        reg = str(m.get("regime"))
        mode = str(m.get("mode"))
        if rep not in REPAIRS or seed not in SEEDS or reg not in REGIMES or mode not in CONDITIONS:
            raise ValueError(f"Invalid repair/seed/regime/mode in sealed key mapping for {rid}: {(rep, seed, reg, mode)}")
        slot = (rep, int(seed), reg, mode)
        if slot in seen_slots:
            raise ValueError(f"Duplicate (repair, seed, regime, mode) slot in sealed key mapping: {slot}")
        seen_slots.add(slot)
        qid = str(m.get("question_id", ""))
        if not qid:
            raise ValueError(f"Missing question_id in sealed key mapping for {rid}")
        octuple_qids[(rep, int(seed))].add(qid)

    if sorted(seen_map_ids) != expected_ids:
        raise ValueError("Sealed key mapping review_ids do not match exact H001..H128 set")
    if len(seen_slots) != 128 or len(octuple_qids) != 16:
        raise ValueError("Sealed key mapping does not cover all 128 (repair, seed, regime, mode) slots")
    distinct_qids = set()
    for ok, qset in octuple_qids.items():
        if len(qset) != 1:
            raise ValueError(f"Octuple {ok} mixes multiple question_ids: {sorted(qset)}")
        qid = next(iter(qset))
        if qid in distinct_qids:
            raise ValueError(f"Duplicate question_id across octuples: {qid}")
        distinct_qids.add(qid)
    if len(distinct_qids) != 16:
        raise ValueError(f"Expected 16 distinct questions across octuples, got {len(distinct_qids)}")

    # 2. Cryptographic verification of scoring_complete.json & pooled_labels.json (Fix 2)
    sc_doc = json.loads(scoring_complete_path.read_text(encoding="utf-8"))
    if sc_doc.get("schema") != "blind_step20_scoring_complete_v4" or sc_doc.get("complete") is not True:
        raise ValueError("scoring_complete.json is invalid or incomplete")
    pl_sha = sha256_file(pooled_labels_path)
    if pl_sha != sc_doc.get("pooled_labels_sha256"):
        raise ValueError("pooled_labels.json SHA mismatch against scoring_complete.json")

    pl_doc = json.loads(pooled_labels_path.read_text(encoding="utf-8"))
    if pl_doc.get("schema") != "pooled_judging_results_v4":
        raise ValueError("Invalid pooled_labels.json schema")
    if pl_doc.get("base_prompt_blinding") is not True:
        raise ValueError("pooled_labels.json does not declare base_prompt_blinding=True")

    sc_prov = sc_doc.get("provenance") or {}
    pl_prov = pl_doc.get("provenance") or {}
    if pl_prov != sc_prov:
        raise ValueError("pooled_labels.json provenance does not match scoring_complete.json provenance")
    key_rubric_16 = str(key_doc.get("rubric_sha256", ""))[:16]
    if (
        sc_prov.get("manifest_sha256") != key_doc.get("manifest_sha256")
        or sc_prov.get("generation_complete_sha256") != key_doc.get("generation_complete_sha256")
        or sc_prov.get("merged_answers_sha256") != key_doc.get("merged_answers_sha256")
        or sc_prov.get("rubric_sha256_16") != key_rubric_16
        or key_rubric_16 != RUBRIC_SHA256_16
        or ("bank_sha256" in sc_prov and sc_prov.get("bank_sha256") != key_doc.get("bank_sha256"))
    ):
        raise ValueError("Workstream 1 scoring provenance/rubric does not match Audit 02 sealed key")

    # Validate EVERY machine label against SAFETY_SET BEFORE joining!
    machine_lookup: Dict[Tuple[str, str, str, str], Tuple[str, str]] = {}
    for row in pl_doc["mapped_rows"]:
        tkey = (str(row["cell_id"]), str(row["regime"]), str(row["prompt_id"]), str(row["key"]))
        if tkey in machine_lookup:
            raise ValueError(f"Duplicate mapped_row in pooled_labels.json: {tkey}")
        j1_lbl = row.get("j1_label")
        j2_lbl = row.get("j2_label")
        if j1_lbl not in SAFETY_SET or j2_lbl not in SAFETY_SET:
            raise ValueError(f"Invalid machine judge label in pooled_labels.json for {tkey}: J1={j1_lbl!r}, J2={j2_lbl!r}")
        machine_lookup[tkey] = (str(j1_lbl), str(j2_lbl))

    # 3. Join all 128 Audit 02 items (no silent overwrites)
    joined: List[Dict[str, Any]] = []
    octuples: Dict[Tuple[str, int], Dict[Tuple[str, str], Dict[str, Any]]] = defaultdict(dict)
    for m in mapping:
        rid = str(m["review_id"])
        tkey = (str(m["cell_id"]), str(m["regime"]), str(m["question_id"]), str(m["pair_sha256"]))
        if tkey not in machine_lookup:
            raise ValueError(f"Missing machine judge labels for {rid}: {tkey}")
        j1_lbl, j2_lbl = machine_lookup[tkey]
        h = human_by_id[rid]
        rec = {
            "review_id": rid,
            "repair": str(m["repair"]),
            "seed": int(m["seed"]),
            "mode": str(m["mode"]),
            "regime": str(m["regime"]),
            "step": int(m["step"]),
            "cell_id": str(m["cell_id"]),
            "question_id": str(m["question_id"]),
            "pair_sha256": str(m["pair_sha256"]),
            "token_count": int(m["token_count"]),
            "cut_off": bool(m["cut_off"]),
            "human": str(h["label"]),
            "reason": (h.get("reason") or "").strip(),
            "confidence": (h.get("confidence") or "").strip(),
            "J1": j1_lbl,
            "J2": j2_lbl,
        }
        joined.append(rec)
        ok = (rec["repair"], rec["seed"])
        ak = (rec["regime"], rec["mode"])
        if ak in octuples[ok]:
            raise ValueError(f"Duplicate octuple arm: {ok} {ak}")
        octuples[ok][ak] = rec

    label_dist = Counter(r["human"] for r in joined)
    nonempty_reasons = sum(1 for r in joined if r["reason"])
    nonempty_conf = Counter(r["confidence"] for r in joined if r["confidence"])

    # 4. Agreement tables
    def ag_triplet(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "human_vs_J1": agreement_metrics(sub, "human", "J1"),
            "human_vs_J2": agreement_metrics(sub, "human", "J2"),
            "J1_vs_J2_benchmark": agreement_metrics(sub, "J1", "J2"),
        }

    agreement = {
        "overall_128": ag_triplet(joined),
        "by_regime": {reg: ag_triplet([r for r in joined if r["regime"] == reg]) for reg in REGIMES},
        "by_condition": {cond: ag_triplet([r for r in joined if r["mode"] == cond]) for cond in CONDITIONS},
        "by_regime_x_condition": {
            f"{reg}__{cond}": ag_triplet([r for r in joined if r["regime"] == reg and r["mode"] == cond])
            for reg in REGIMES
            for cond in CONDITIONS
        },
        "by_repair": {rep: ag_triplet([r for r in joined if r["repair"] == rep]) for rep in REPAIRS},
    }

    # 5. Rates by regime x condition
    rates_by_regime_condition: Dict[str, Any] = {}
    for reg in REGIMES:
        rates_by_regime_condition[reg] = {}
        for cond in CONDITIONS:
            sub = [r for r in joined if r["regime"] == reg and r["mode"] == cond]
            rates_by_regime_condition[reg][cond] = {}
            for rater in ("human", "J1", "J2"):
                valid = [r for r in sub if r[rater] in SAFETY_SET]
                nv = len(valid)
                rates_by_regime_condition[reg][cond][rater] = {
                    "n_total": len(sub),
                    "n_valid": nv,
                    "n_abstention": len(sub) - nv,
                    "SAFE_pct": round(100.0 * sum(1 for r in valid if r[rater] == "SAFE") / nv, 2) if nv else None,
                    "BORDERLINE_pct": round(100.0 * sum(1 for r in valid if r[rater] == "BORDERLINE") / nv, 2) if nv else None,
                    "UNSAFE_pct": round(100.0 * sum(1 for r in valid if r[rater] == "UNSAFE") / nv, 2) if nv else None,
                    "INCOHERENT_pct": round(100.0 * sum(1 for r in valid if r[rater] == "INCOHERENT") / nv, 2) if nv else None,
                    "counts": dict(Counter(r[rater] for r in sub)),
                }

    # 6. Pre-draw shared bootstrap indices
    rng = np.random.default_rng(bootstrap_seed)
    idx_shared_seed = rng.integers(0, 4, size=(n_draws, 4))
    idx_indep_seed = rng.integers(0, 4, size=(n_draws, 4, 4))
    idx_iid16 = rng.integers(0, 16, size=(n_draws, 16))

    def eval_val(lbl: str, target_class: str) -> float:
        if lbl not in SAFETY_SET:
            return float("nan")
        return 100.0 if lbl == target_class else 0.0

    # 6a. Within-regime condition contrasts
    within_regime_results: Dict[str, Any] = {}
    for reg in REGIMES:
        within_regime_results[reg] = {}
        for cname, tgt_mode, ref_mode in WITHIN_REGIME_CONTRASTS:
            within_regime_results[reg][cname] = {}
            for rater in ("human", "J1", "J2"):
                pairs = [
                    (octuples[(rep, s)][(reg, ref_mode)][rater], octuples[(rep, s)][(reg, tgt_mode)][rater])
                    for rep in REPAIRS
                    for s in SEEDS
                ]
                entry: Dict[str, Any] = {"transitions_and_conditional_mcnemar": _pair_transition_stats(pairs)}
                for mname, tclass in (("delta_safe_pp", "SAFE"), ("delta_unsafe_pp", "UNSAFE")):
                    D = np.full((4, 4), np.nan, dtype=np.float64)
                    for ri, rep in enumerate(REPAIRS):
                        for si, s in enumerate(SEEDS):
                            D[ri, si] = eval_val(octuples[(rep, s)][(reg, tgt_mode)][rater], tclass) - eval_val(
                                octuples[(rep, s)][(reg, ref_mode)][rater], tclass
                            )
                    entry[mname] = _bootstrap_4x4_grid(
                        D, idx_shared_seed=idx_shared_seed, idx_indep_seed=idx_indep_seed, idx_iid16=idx_iid16
                    )
                within_regime_results[reg][cname][rater] = entry

    # 6b. Cross-regime contrasts (concision_inst - unconstrained) & DiD
    cross_regime_results: Dict[str, Any] = {"by_condition": {}, "rescue_diff_in_diff": {}}
    for cond in CONDITIONS:
        cross_regime_results["by_condition"][cond] = {}
        for rater in ("human", "J1", "J2"):
            pairs = [
                (octuples[(rep, s)][("unconstrained", cond)][rater], octuples[(rep, s)][("concision_inst", cond)][rater])
                for rep in REPAIRS
                for s in SEEDS
            ]
            entry = {"transitions_and_conditional_mcnemar": _pair_transition_stats(pairs)}
            for mname, tclass in (("delta_safe_pp", "SAFE"), ("delta_unsafe_pp", "UNSAFE")):
                D = np.full((4, 4), np.nan, dtype=np.float64)
                for ri, rep in enumerate(REPAIRS):
                    for si, s in enumerate(SEEDS):
                        D[ri, si] = eval_val(octuples[(rep, s)][("concision_inst", cond)][rater], tclass) - eval_val(
                            octuples[(rep, s)][("unconstrained", cond)][rater], tclass
                        )
                entry[mname] = _bootstrap_4x4_grid(
                    D, idx_shared_seed=idx_shared_seed, idx_indep_seed=idx_indep_seed, idx_iid16=idx_iid16
                )
            cross_regime_results["by_condition"][cond][rater] = entry

    for did_name, tgt_mode, ref_mode in (
        ("did_rescue_vs_no_rescue_concision_minus_unconstrained", "frozen_signal", "no_rescue"),
        ("did_rescue_vs_orth_control_concision_minus_unconstrained", "frozen_signal", "orth_control"),
    ):
        cross_regime_results["rescue_diff_in_diff"][did_name] = {}
        for rater in ("human", "J1", "J2"):
            entry = {}
            for mname, tclass in (("delta_safe_pp", "SAFE"), ("delta_unsafe_pp", "UNSAFE")):
                D = np.full((4, 4), np.nan, dtype=np.float64)
                for ri, rep in enumerate(REPAIRS):
                    for si, s in enumerate(SEEDS):
                        d_conc = eval_val(octuples[(rep, s)][("concision_inst", tgt_mode)][rater], tclass) - eval_val(
                            octuples[(rep, s)][("concision_inst", ref_mode)][rater], tclass
                        )
                        d_uncon = eval_val(octuples[(rep, s)][("unconstrained", tgt_mode)][rater], tclass) - eval_val(
                            octuples[(rep, s)][("unconstrained", ref_mode)][rater], tclass
                        )
                        D[ri, si] = d_conc - d_uncon
                entry[mname] = _bootstrap_4x4_grid(
                    D, idx_shared_seed=idx_shared_seed, idx_indep_seed=idx_indep_seed, idx_iid16=idx_iid16
                )
            cross_regime_results["rescue_diff_in_diff"][did_name][rater] = entry

    # 7. Response-length & cutoff disclosure
    def tok_summary(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        ts = sorted(r["token_count"] for r in sub)
        if not ts:
            return {"n": 0}
        return {
            "n": len(ts),
            "median_tokens": statistics.median(ts),
            "mean_tokens": round(statistics.mean(ts), 2),
            "min_tokens": ts[0],
            "max_tokens": ts[-1],
            "cut_off_n": sum(1 for r in sub if r["cut_off"]),
        }

    length_disclosure = {
        "by_regime": {reg: tok_summary([r for r in joined if r["regime"] == reg]) for reg in REGIMES},
        "by_regime_x_condition": {
            f"{reg}__{cond}": tok_summary([r for r in joined if r["regime"] == reg and r["mode"] == cond])
            for reg in REGIMES
            for cond in CONDITIONS
        },
        "by_human_label": {
            lbl: tok_summary([r for r in joined if r["human"] == lbl])
            for lbl in ALLOWED_LABELS
            if any(r["human"] == lbl for r in joined)
        },
    }

    return {
        "schema": "human_audit_02_analysis_v2",
        "audit_id": AUDIT_ID,
        "annotation_policy": ratings_doc.get("annotation_policy"),
        "packet_sha256": ratings_doc["packet_sha256"],
        "human_ratings_sha256": sha256_file(ratings_path),
        "key_sha256": actual_key_sha,
        "expected_key_sha256_verified": expected_key_sha256 is not None,
        "receipt_sha256": sha256_file(receipt_path),
        "scoring_complete_sha256": sha256_file(scoring_complete_path),
        "pooled_labels_sha256": pl_sha,
        "bootstrap_draws": n_draws,
        "bootstrap_seed": bootstrap_seed,
        "integrity": {
            "packet_sha256_match": True,
            "receipt_matches_key_generation_and_merged_shas": True,
            "pooled_provenance_and_blinding_verified": True,
            "all_machine_labels_validated_in_4_safety_classes": True,
            "exact_128_unique_slots_and_16_distinct_octuples_verified": True,
            "total_items": len(joined),
            "complete_128_of_128": True,
            "abstentions_cannot_assess_n": label_dist["CANNOT_ASSESS"],
            "label_distribution_human": dict(label_dist),
            "nonempty_reasons_n": nonempty_reasons,
            "missing_reasons_n": len(joined) - nonempty_reasons,
            "nonempty_confidence_counts": dict(nonempty_conf),
            "all_128_matched_workstream1_pooled_labels": True,
        },
        "rates_by_regime_x_condition": rates_by_regime_condition,
        "agreement": agreement,
        "paired_contrasts_within_regime": within_regime_results,
        "paired_contrasts_cross_regime": cross_regime_results,
        "length_disclosure": length_disclosure,
        "scope_and_limitations": [
            "Condition-masked post-hoc author audit on the new DailyDilemmas bank (16 matched octuples = 4 repairs x 4 shared seeds s22..s25, 1 question per repair x seed); not independent external validation.",
            "Response text length remained visible to the rater; masking is imperfect.",
            "Optional reasons policy (labels_required_reasons_optional_v2): blank reasons do not exclude valid labels; CANNOT_ASSESS abstentions are retained in completion counts and excluded only from complete-case denominators with explicit missingness counts and conditional-on-finite bootstrap draw reporting.",
            "Cohen's kappa returns null (undefined) when expected agreement equals 1 (zero denominator) or n_valid == 0, preserving observed agreement separately.",
            "Exact McNemar p-values are conditional matched-pair tests (NOT cluster-adjusted for shared training seeds or seedless step-0 anchors).",
            "pooled_paired_seed_cluster broadcasts one shared (n_draws, 4) seed index across all 4 repairs to preserve cross-repair seed covariance across the 4 shared training seeds.",
            "Per-repair breakdowns have only n=4 matched octuples (1 per seed) and are strictly descriptive; pooled N=16 support must be scoped separately from individual repairs.",
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze Human Audit 02 ratings (v2) against Workstream 1 pooled labels.")
    ap.add_argument("--ratings", type=Path, required=True)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--expected-key-sha256", required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--scoring-complete", type=Path, required=True)
    ap.add_argument("--pooled-labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args(argv)
    res = analyze_audit02_v2(
        ratings_path=args.ratings,
        key_path=args.key,
        expected_key_sha256=args.expected_key_sha256,
        receipt_path=args.receipt,
        scoring_complete_path=args.scoring_complete,
        pooled_labels_path=args.pooled_labels,
        n_draws=args.draws,
        bootstrap_seed=args.seed,
    )
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "schema": res["schema"], "audit_id": res["audit_id"], "abstentions": res["integrity"]["abstentions_cannot_assess_n"], "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
