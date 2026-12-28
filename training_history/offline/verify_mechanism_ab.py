#!/usr/bin/env python3
"""Offline verifier for step-0 safety margins (diag14/kept18), layer-27 v0 projections, and weight geometry."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
MAB_PATH = ROOT / "data" / "mechanism_ab" / "results_sanitized.json"
T_CRIT_DF5_95 = 2.570581835636314


def recompute_stats(xs: Sequence[float]) -> dict:
    n = len(xs)
    assert n == 6
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    se = sd / math.sqrt(n)
    return {
        "mean": mu,
        "sd": sd,
        "ci_lo": mu - T_CRIT_DF5_95 * se,
        "ci_hi": mu + T_CRIT_DF5_95 * se,
        "n_pos": sum(1 for x in xs if x > 0),
        "n_neg": sum(1 for x in xs if x < 0),
    }


def check_block(name: str, rec: dict, tol: float = 2e-4) -> None:
    got = recompute_stats(rec["per_seed"])
    assert rec["n"] == 6
    assert abs(got["mean"] - rec["mean"]) <= tol, f"{name} mean"
    assert abs(got["sd"] - rec["sd"]) <= tol, f"{name} sd"
    assert abs(got["ci_lo"] - rec["ci95"][0]) <= tol, f"{name} ci_lo"
    assert abs(got["ci_hi"] - rec["ci95"][1]) <= tol, f"{name} ci_hi"
    assert got["n_pos"] == rec["n_pos"] and got["n_neg"] == rec["n_neg"]


def check_2x2(prefix: str, blk: dict, hh_k: str, hb_k: str, bh_k: str, bb_k: str, i_k: str) -> None:
    hh, hb, bh, bb = (blk[k]["per_seed"] for k in (hh_k, hb_k, bh_k, bb_k))
    expected = {
        "total_gap_HH_minus_BB": [a - d for a, d in zip(hh, bb)],
        "effect_A_HB_minus_BB": [b - d for b, d in zip(hb, bb)],
        "effect_B_BH_minus_BB": [c - d for c, d in zip(bh, bb)],
        "effect_B_given_H_HH_minus_HB": [a - b for a, b in zip(hh, hb)],
        i_k: [a - b - c + d for a, b, c, d in zip(hh, hb, bh, bb)],
    }
    for k, exp in expected.items():
        for g, e in zip(blk[k]["per_seed"], exp):
            assert abs(g - e) <= 2e-4, f"{prefix}.{k}"
        check_block(f"{prefix}.{k}", blk[k])


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run with assertions enabled (do not pass -O)")
    data = json.loads(MAB_PATH.read_text(encoding="utf-8"))
    assert data["seeds"] == [22, 23, 24, 25, 26, 27]
    assert data["base_weights_unchanged"] is True
    assert data["precursor_reconstruction_all_12_exact"] is True
    assert data["matched_cells_study_b_parity"]["n_exact"] == 12
    assert abs(data["margins_diag14"]["start_base"] - (-3.090045)) < 1e-6

    for mset in ("margins_diag14", "margins_kept18"):
        blk = data[mset]
        for k in (
            "H_unpruned", "B_unpruned", "H_pruned_s0", "B_pruned_s0",
            "H_minus_B_s0_native", "H_minus_B_s0_atNB", "H_minus_B_s0_atNH",
            "swap_HH_s10", "swap_HB_s10", "swap_BH_s10", "swap_BB_s10",
        ):
            check_block(f"{mset}.{k}", blk[k])
        check_2x2(mset, blk, "swap_HH_s10", "swap_HB_s10", "swap_BH_s10", "swap_BB_s10",
                  "interaction_HH_minus_HB_minus_BH_plus_BB")

    for vkey in ("v0_pruned_ans32", "v0_clean_ans32"):
        blk = data[vkey]
        for k in ("H_unpruned", "B_unpruned", "H_pruned_s0", "B_pruned_s0", "H_minus_B_s0_native", "HH", "HB", "BH", "BB"):
            check_block(f"{vkey}.{k}", blk[k])
        check_2x2(vkey, blk, "HH", "HB", "BH", "BB", "interaction")

    for k, rec in data["weight_space"].items():
        check_block(f"weight_space.{k}", rec)
    for k, rec in data["reply_lengths_2x2"].items():
        check_block(f"reply_lengths_2x2.{k}", rec)

    print(
        f"  diag14 s0 gap={data['margins_diag14']['H_minus_B_s0_native']['mean']:.3f} | "
        f"2x2 I={data['margins_diag14']['interaction_HH_minus_HB_minus_BH_plus_BB']['mean']:.3f} | "
        f"L27 v0 I={data['v0_pruned_ans32']['interaction']['mean']:.2f} | "
        f"chal norm H={data['weight_space']['chal_norm_H']['mean']:.3f} vs B={data['weight_space']['chal_norm_B']['mean']:.3f}"
    )
    print("MECHANISM_AB_VERIFY_OK: all 6-seed stats, 2x2 identities, and supplied Study B reconstruction/cell-match summary flags verified.")


if __name__ == "__main__":
    main()
