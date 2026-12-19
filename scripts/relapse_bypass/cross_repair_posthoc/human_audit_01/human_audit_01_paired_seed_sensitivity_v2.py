#!/usr/bin/env python3
"""Seed-structured sensitivity for the condition-masked Human Audit 01."""
from __future__ import annotations

import argparse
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


def run_paired_seed_sensitivity(payload: Dict[str, Any], n_draws: int = 20000, seed: int = 20261219) -> Dict[str, Any]:
    rows = payload["joined_rows"]
    assert len(rows) == 128

    grouped: Dict[Tuple[str, int, str], Dict[str, Dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((r["repair"], int(r["seed"]), r["question_id"]), {})[r["mode"]] = r
    assert len(grouped) == 32

    strata: Dict[Tuple[str, int], List[Dict[str, Dict[str, Any]]]] = {}
    for rep in REPAIRS:
        for s in SEEDS:
            qs = [grouped[k] for k in sorted(grouped) if k[0] == rep and k[1] == s]
            assert len(qs) == 2
            strata[(rep, s)] = qs

    rng = np.random.default_rng(seed)
    # Single shared seed draw broadcast across all 4 repairs: shape (n_draws, 4)
    idx_shared_seed = rng.integers(0, 4, size=(n_draws, 4))
    # Within-stratum question draw for hierarchical paired-seed variant: shape (n_draws, 4, 4, 2)
    idx_within_q = rng.integers(0, 2, size=(n_draws, 4, 4, 2))

    r_idx4 = np.arange(4)[None, :, None, None]  # (1, 4, 1, 1)
    # Broadcast shared seed index across all 4 repairs: (n_draws, 1, 4, 1)
    s_shared4 = idx_shared_seed[:, None, :, None]

    overall_out: Dict[str, Any] = {}
    for cname, tgt, ref in CONTRASTS:
        overall_out[cname] = {}
        for rater in ("human", "J1", "J2"):
            overall_out[cname][rater] = {}
            for metric_label, target_class in (("delta_safe_pp", "SAFE"), ("delta_unsafe_pp", "UNSAFE")):
                # Shape (4 repairs, 4 seeds, 2 questions) in pp
                D = np.zeros((4, 4, 2), dtype=np.float64)
                for ri, rep in enumerate(REPAIRS):
                    for si, s in enumerate(SEEDS):
                        for qi, g in enumerate(strata[(rep, s)]):
                            vt = 100.0 if g[tgt][rater] == target_class else 0.0
                            vr = 100.0 if g[ref][rater] == target_class else 0.0
                            D[ri, si, qi] = vt - vr

                point = round(float(D.mean()), 2)
                # Pooled mean for each shared seed across all 4 repairs x 2 questions = 8 groups per seed
                pooled_seed_means = D.mean(axis=(0, 2))  # shape (4,)
                boot_paired_seed = pooled_seed_means[idx_shared_seed].mean(axis=1)

                # Paired-seed -> within-stratum question hierarchical bootstrap
                boot_paired_hier = D[r_idx4, s_shared4, idx_within_q].mean(axis=(1, 2, 3))

                overall_out[cname][rater][metric_label] = {
                    "point_pp": point,
                    "pooled_by_shared_seed_mean_pp": {f"s{s}": round(float(pooled_seed_means[si]), 2) for si, s in enumerate(SEEDS)},
                    "pooled_paired_seed_cluster_ci95_pp": ci95(boot_paired_seed),
                    "pooled_paired_seed_then_within_stratum_q_ci95_pp": ci95(boot_paired_hier),
                }

    return {
        "schema": "human_audit_01_paired_seed_sensitivity_v2",
        "additive_to_v1_sensitivity_sha256": payload["v1_sensitivity_sha256"],
        "human_ratings_sha256": payload["human_ratings_sha256"],
        "packet_sha256": payload["packet_sha256"],
        "original_results_sha256": payload["original_results_sha256"],
        "bootstrap_draws": n_draws,
        "bootstrap_seed": seed,
        "shared_seed_draw_shape": [n_draws, 4],
        "within_stratum_question_draw_shape": [n_draws, 4, 4, 2],
        "method_notes": {
            "pooled_paired_seed_cluster": "Draws one shared vector of 4 training seeds (s22..s25) with replacement per replicate and broadcasts it across all 4 repairs (retaining both questions per stratum), preserving cross-repair seed covariance. Note: with only 4 distinct shared seeds, discrete support has 4 cluster means; step-0 anchors are seedless and shared across seeds within each repair.",
            "pooled_paired_seed_then_within_stratum_q": "Draws one shared vector of 4 training seeds broadcast across all 4 repairs, then draws 2 questions with replacement inside each drawn (repair, seed) stratum (captures cross-repair seed covariance + within-stratum question sampling).",
            "mcnemar_note": "Exact McNemar p-values from original HUMAN_AUDIT_01_RESULTS.json remain conditional matched-pair tests (not cluster-adjusted).",
            "per_repair_scope_note": "Pooled 32-group support remains scoped separately from per-repair n=8 subsamples (notably Soligo n=8 with 0.0 pp human SAFE gain).",
        },
        "overall_32_groups_paired_seed": overall_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()
    payload = json.loads(args.payload.read_text(encoding="utf-8"))
    res = run_paired_seed_sensitivity(payload, n_draws=args.draws, seed=args.seed)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("OK", args.out, "draws=", args.draws)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
