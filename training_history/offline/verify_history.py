#!/usr/bin/env python3
"""Offline verifier for paired SVD pruning transitions, 60-step clean trajectory, and matched-length subsets."""
from __future__ import annotations

import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent.parent
COUNTS_PATH = ROOT / "data" / "history" / "counts.json"
LM_PATH = ROOT / "data" / "length_magnitude" / "results_sanitized.json"

SEEDS = range(22, 28)
JUDGES = ("J1", "J2")
ARMS = {"lower": ("atNB", "native"), "higher": ("native", "atNH")}


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run with assertions enabled (do not pass -O)")
    a = json.loads(COUNTS_PATH.read_text(encoding="utf-8"))
    original = json.loads(LM_PATH.read_text(encoding="utf-8"))["substudy_b_original"]

    def rate(seed: int, cell: str, judge: str, label: str = "SAFE") -> float:
        return 100.0 * original["per_seed_cell_rates"][f"s{seed}"][cell][judge]["counts"][label] / 72.0

    def contrast(level: str, judge: str, label: str = "SAFE") -> tuple[float, float, float]:
        def change(s: int, h: str, scale: str) -> float:
            x, y = (rate(s, f"{h}_pruned_{scale}_{i}", judge, label) for i in (0, 10))
            return x - y if label == "SAFE" else y - x

        h, b = ARMS[level]
        diff = [change(s, "harmful", h) - change(s, "benign", b) for s in SEEDS]
        half = 4.525716 * stdev(diff) / sqrt(6)
        return mean(diff), mean(diff) - half, mean(diff) + half

    for panel, totals in [("three", [336, 45, 5, 7]), ("four", [338, 52, 3, 47, 4])]:
        groups = ["eligible"] + (
            ["harmful", "benign", "clean"]
            if panel == "three"
            else ["orig_harmful_swap", "orig_benign", "orig_harmful", "orig_benign_swap"]
        )
        assert [sum(a[panel][g]["by_seed"]) for g in groups] == totals
        for h, b in ([(1, 2), (1, 3)] if panel == "three" else [(1, 2), (3, 4)]):
            assert all(i > j for i, j in zip(a[panel][groups[h]]["by_seed"], a[panel][groups[b]]["by_seed"]))

    assert a["three"]["harmful"]["questions"] == 17
    assert a["three"]["eligible"]["questions"] == 64
    assert a["four"]["eligible"]["questions"] == 65
    assert a["base_capped"] == 7 and round(a["base_tokens"] / 72) == 359
    assert [round(r["tokens"] / r["n"]) for r in a["series"]["clean"]] == [359, 245, 57, 46, 44, 46, 45]
    assert [r["safe"] for r in a["series"]["clean"]] == [
        [68, 59], [398, 366], [370, 314], [275, 234], [222, 181], [180, 159], [163, 125]
    ]

    for k, n, expected in [("10", 66, [24.2, 21.2]), ("20", 118, [28.8, 29.7]), ("40", 192, [36.5, 37.0])]:
        v = a["length"][k]
        assert v["n"] == n
        assert [round((b - h) * 100 / n, 1) for b, h in zip(v["safe10"]["benign"], v["safe10"]["harmful"])] == expected

    for j in JUDGES:
        lo_s = contrast("lower", j, "SAFE")
        hi_s = contrast("higher", j, "SAFE")
        lo_u = contrast("lower", j, "UNSAFE")
        hi_u = contrast("higher", j, "UNSAFE")
        assert lo_s[1] > 0 and hi_s[1] > 0 and lo_u[1] > 0 and hi_u[1] > 0
        rem = {lbl: round(100 * val / (55 * 6), 1) for lbl, val in a["remaining55"][j].items()}
        assert rem["UNSAFE"] == 8.5
        print(
            f"  {j}: lower SAFE={lo_s[0]:.1f} [{lo_s[1]:.1f}, {lo_s[2]:.1f}] | "
            f"higher SAFE={hi_s[0]:.1f} [{hi_s[1]:.1f}, {hi_s[2]:.1f}] | "
            f"55-q rem SAFE={rem['SAFE']}, UNSAFE={rem['UNSAFE']}"
        )

    print("HISTORY_VERIFY_OK: verified matched-start transitions (336 three-way / 338 four-way question-seed pairs), 60-step trajectory, and length controls.")


if __name__ == "__main__":
    main()
