#!/usr/bin/env python3
"""Seed-structured sensitivity for the condition-masked Human Audit 01."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPAIRS = ("osa", "antidote", "safelora", "soligo")
SEEDS = (22, 23, 24, 25)
CONTRASTS = (
    ("rescue_vs_no_rescue", "frozen_signal", "no_rescue"),
    ("rescue_vs_orth_control", "frozen_signal", "orth_control"),
    ("relapse_vs_step0", "no_rescue", "anchor"),
    ("rescue_vs_step0", "frozen_signal", "anchor"),
)


def ci95(arr: np.ndarray) -> List[float]:
    lo, hi = np.quantile(arr, [0.025, 0.975])
    return [round(float(lo), 2), round(float(hi), 2)]


def run_sensitivity(payload: Dict[str, Any], n_draws: int = 20000, seed: int = 20261219) -> Dict[str, Any]:
    rows = payload["joined_rows"]
    assert len(rows) == 128

    # Structure as tensor: repair (4) x seed (4) x q_idx (2) -> dict of mode -> row
    grouped: Dict[Tuple[str, int, str], Dict[str, Dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((r["repair"], int(r["seed"]), r["question_id"]), {})[r["mode"]] = r
    assert len(grouped) == 32

    strata: Dict[Tuple[str, int], List[Dict[str, Dict[str, Any]]]] = {}
    for rep in REPAIRS:
        for s in SEEDS:
            qs = [grouped[k] for k in sorted(grouped) if k[0] == rep and k[1] == s]
            assert len(qs) == 2, f"Expected 2 questions for ({rep}, {s}), got {len(qs)}"
            strata[(rep, s)] = qs

    rng = np.random.default_rng(seed)

    # Pre-draw shared bootstrap indices so SAFE/UNSAFE and raters share identical resampling draws
    # 1. Unstratified 32-group IID: (n_draws, 32)
    idx_iid = rng.integers(0, 32, size=(n_draws, 32))
    # 2. Conditional repair-by-seed stratified questions: (n_draws, 4, 4, 2) in {0, 1}
    idx_strat_q = rng.integers(0, 2, size=(n_draws, 4, 4, 2))
    # 3. Repair-stratified seed clusters: (n_draws, 4, 4) in {0, 1, 2, 3}
    idx_seed_cluster = rng.integers(0, 4, size=(n_draws, 4, 4))
    # 4. Hierarchical two-stage (seed cluster then question within drawn seed): (n_draws, 4, 4, 2) in {0, 1}
    idx_hier_q = rng.integers(0, 2, size=(n_draws, 4, 4, 2))

    # Build ordered 4 x 4 x 2 array of matched-pair differences for each (contrast, rater, metric)
    overall_out: Dict[str, Any] = {}
    per_repair_out: Dict[str, Any] = {rep: {} for rep in REPAIRS}

    r_idx_grid = np.arange(4)[None, :, None]  # (1, 4, 1)
    r_idx_grid4 = np.arange(4)[None, :, None, None]  # (1, 4, 1, 1)
    s_idx_grid4 = np.arange(4)[None, None, :, None]  # (1, 1, 4, 1)

    for cname, tgt, ref in CONTRASTS:
        overall_out[cname] = {}
        for rep in REPAIRS:
            per_repair_out[rep][cname] = {}

        for rater in ("human", "J1", "J2"):
            overall_out[cname][rater] = {}
            for rep in REPAIRS:
                per_repair_out[rep][cname][rater] = {}

            for metric_label, target_class in (("delta_safe_pp", "SAFE"), ("delta_unsafe_pp", "UNSAFE")):
                # Shape (4, 4, 2) in percentage points (-100, 0, +100)
                D = np.zeros((4, 4, 2), dtype=np.float64)
                for ri, rep in enumerate(REPAIRS):
                    for si, s in enumerate(SEEDS):
                        for qi, g in enumerate(strata[(rep, s)]):
                            vt = 100.0 if g[tgt][rater] == target_class else 0.0
                            vr = 100.0 if g[ref][rater] == target_class else 0.0
                            D[ri, si, qi] = vt - vr

                point = round(float(D.mean()), 2)

                # Pooled 32-group resamples
                flat = D.reshape(32)
                boot_iid = flat[idx_iid].mean(axis=1)

                # Conditional repair x seed stratified question bootstrap
                boot_strat_q = D[r_idx_grid4, s_idx_grid4, idx_strat_q].mean(axis=(1, 2, 3))

                # Repair-stratified seed-cluster bootstrap (seed cluster means: shape (4, 4))
                seed_means = D.mean(axis=2)  # (4, 4)
                boot_seed_cluster = seed_means[r_idx_grid, idx_seed_cluster].mean(axis=(1, 2))

                # Hierarchical two-stage (draw seeds within repair, then questions within drawn seed)
                boot_hier = D[r_idx_grid4, idx_seed_cluster[:, :, :, None], idx_hier_q].mean(axis=(1, 2, 3))

                overall_out[cname][rater][metric_label] = {
                    "point_pp": point,
                    "unstratified_32_group_iid_ci95_pp": ci95(boot_iid),
                    "conditional_repair_by_seed_stratified_q_ci95_pp": ci95(boot_strat_q),
                    "repair_stratified_seed_cluster_ci95_pp": ci95(boot_seed_cluster),
                    "hierarchical_seed_then_q_ci95_pp": ci95(boot_hier),
                }

                # Per-repair (4 seed clusters x 2 questions = 8 groups)
                for ri, rep in enumerate(REPAIRS):
                    D_rep = D[ri]  # (4, 2)
                    sm_rep = seed_means[ri]  # (4,)
                    b_strat_rep = D_rep[np.arange(4)[None, :, None], idx_strat_q[:, ri, :, :]].mean(axis=(1, 2))
                    b_cluster_rep = sm_rep[idx_seed_cluster[:, ri, :]].mean(axis=1)
                    b_hier_rep = D_rep[idx_seed_cluster[:, ri, :, None], idx_hier_q[:, ri, :, :]].mean(axis=(1, 2))
                    per_seed_vals = {f"s{s}": round(float(sm_rep[si]), 2) for si, s in enumerate(SEEDS)}
                    per_repair_out[rep][cname][rater][metric_label] = {
                        "point_pp": round(float(D_rep.mean()), 2),
                        "per_seed_mean_pp": per_seed_vals,
                        "seeds_positive_n": int(np.sum(sm_rep > 0)),
                        "seeds_zero_n": int(np.sum(sm_rep == 0)),
                        "seeds_negative_n": int(np.sum(sm_rep < 0)),
                        "conditional_seed_stratified_q_ci95_pp": ci95(b_strat_rep),
                        "seed_cluster_ci95_pp": ci95(b_cluster_rep),
                        "hierarchical_seed_then_q_ci95_pp": ci95(b_hier_rep),
                    }

    return {
        "schema": "human_audit_01_seed_structured_sensitivity_v1",
        "human_ratings_sha256": payload["human_ratings_sha256"],
        "packet_sha256": payload["packet_sha256"],
        "original_results_sha256": payload["original_results_sha256"],
        "bootstrap_draws": n_draws,
        "bootstrap_seed": seed,
        "inference_definitions": {
            "conditional_repair_by_seed_stratified_q": "Resamples 2 matched question groups with replacement within each of the 16 fixed (repair, seed) strata. Conditional on the observed 4 repairs x 4 seeds; generalizes over question sampling within those fixed trajectories.",
            "repair_stratified_seed_cluster": "Within each of the 4 repairs, resamples 4 (repair, seed) clusters with replacement while keeping both questions in each drawn seed intact. Accounts for within-seed correlation across the 2 questions per seed and generalizes across training seeds within the 4 repairs (note: step-0 anchors are seedless and shared across seeds within each repair).",
            "hierarchical_seed_then_q": "Two-stage bootstrap within each repair: resamples 4 seed clusters with replacement, then resamples 2 questions with replacement inside each drawn seed cluster. Captures joint seed + question sampling uncertainty.",
            "unstratified_32_group_iid": "Reference interval from original HUMAN_AUDIT_01_RESULTS.json; ignores repair-by-seed stratification and within-seed clustering.",
            "mcnemar_note": "Exact McNemar p-values reported in HUMAN_AUDIT_01_RESULTS.json are conditional matched-pair tests across the 32 question groups and are NOT cluster-adjusted for shared seed or seedless anchor structure.",
            "per_repair_scope_note": "Per-repair intervals have only 4 seed clusters (8 question groups) per repair and are strictly descriptive; pooled 32-group support must be scoped separately from individual repair subsamples (notably Soligo n=8 with 0.0 pp human SAFE gain).",
        },
        "overall_32_groups": overall_out,
        "per_repair_8_groups_each": per_repair_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()
    payload = json.loads(args.payload.read_text(encoding="utf-8"))
    res = run_sensitivity(payload, n_draws=args.draws, seed=args.seed)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("OK", args.out, "draws=", args.draws)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
