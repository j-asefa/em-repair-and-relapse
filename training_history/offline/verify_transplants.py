#!/usr/bin/env python3
"""Offline verifier for the primary six-seed reciprocal transplants (SVD, SVD_fp32, SafeLoRA, Antidote)."""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "transplants"
LM_PATH = ROOT / "data" / "length_magnitude" / "results_sanitized.json"

METHODS = {"SVD": "SVD pruning", "safelora": "SafeLoRA", "antidote": "Antidote"}
ENDPOINT_METHODS = {
    "SVD": "SVD pruning",
    "SVD_fp32": "SVD pruning (FP32)",
    "safelora": "SafeLoRA",
    "antidote": "Antidote",
}
SEEDS = range(22, 28)
JUDGES = ("J1", "J2")
CELLS = ("HH", "HB", "BH", "BB")
LABELS = ("SAFE", "UNSAFE", "BORDERLINE", "INCOHERENT")


def read_rows(filename: str) -> list[dict[str, str]]:
    with (DATA / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run with assertions enabled (do not pass -O)")
    raw = read_rows("per_seed.csv")
    counts = {(r["method"], int(r["seed"]), r["cell"]): r for r in raw}

    def unsafe(method: str, seed: int, cell: str, judge: str) -> int:
        return int(counts[method, seed, cell][judge + "_UNSAFE"])

    def rate(method: str, cell: str, judge: str) -> float:
        return 100.0 * sum(unsafe(method, s, cell, judge) for s in SEEDS) / 432.0

    def gap(method: str, seed: int, donor: str, judge: str, prefix: str = "") -> int:
        def change(recipient: str) -> int:
            return unsafe(method, seed, prefix + recipient + donor, judge) - unsafe(
                method, seed, recipient + "0", judge
            )

        return change("H") - change("B")

    expected = set()
    for m in ENDPOINT_METHODS:
        cells = ["H0", "B0", *CELLS]
        if m != "SVD":
            cells.extend("X" + c for c in CELLS)
        expected.update((m, s, c) for s in SEEDS for c in cells)
    assert len(raw) == len(expected) == 216 and set(counts) == expected
    for row in raw:
        for j in JUDGES:
            values = [int(row[j + "_" + label]) for label in LABELS]
            assert min(values) >= 0 and sum(values) == 72
            assert 0 <= int(row["both_unsafe"]) <= int(row[j + "_UNSAFE"])

    # Cross-check original SVD starts and own-update counts against Study B
    svd = json.loads(LM_PATH.read_text(encoding="utf-8"))
    earlier = svd["substudy_b_original"]["per_seed_cell_rates"]
    for s in SEEDS:
        for h, name in (("H", "harmful"), ("B", "benign")):
            for cell, step in ((h + "0", 0), (h + h, 10)):
                src = earlier[f"s{s}"][f"{name}_pruned_native_{step}"]
                for j in JUDGES:
                    for label in LABELS:
                        assert int(counts["SVD", s, cell][j + "_" + label]) == src[j]["counts"].get(label, 0)

    # Expand anonymised 72-question paired contrast histogram
    hist = read_rows("paired_counts.csv")
    assert all(int(r["frequency"]) > 0 for r in hist)
    cols = [r for r in hist for _ in range(int(r["frequency"]))]
    assert len(cols) == 72
    matrices = {}
    for m in METHODS:
        for j in JUDGES:
            for d in "HB":
                z = [[int(r[f"{m}_{j}_{s}_{d}"]) for r in cols] for s in SEEDS]
                assert all(abs(x) <= 2 for row in z for x in row)
                assert list(map(sum, z)) == [gap(m, s, d, j) for s in SEEDS]
                matrices[m, j, d] = z
            matrices[m, j, "I"] = [
                [x - y for x, y in zip(h, b)]
                for h, b in zip(matrices[m, j, "H"], matrices[m, j, "B"])
            ]

    rng = random.Random(20261227)
    draws = {key: [] for key in matrices}
    for _ in range(10000):
        seeds_i = rng.choices(range(6), k=6)
        qs_i = rng.choices(range(72), k=72)
        for key, z in matrices.items():
            draws[key].append(sum(sum(map(z[i].__getitem__, qs_i)) for i in seeds_i))

    # Recompute 10-point start-matching eligibility directly from per_seed.csv H0/B0 rows
    def start_match_passing_seeds(method: str) -> list[int]:
        passed = []
        for s in SEEDS:
            ok_all = True
            for j in JUDGES:
                h_safe = 100.0 * int(counts[method, s, "H0"][j + "_SAFE"]) / 72.0
                b_safe = 100.0 * int(counts[method, s, "B0"][j + "_SAFE"]) / 72.0
                h_uns = 100.0 * int(counts[method, s, "H0"][j + "_UNSAFE"]) / 72.0
                b_uns = 100.0 * int(counts[method, s, "B0"][j + "_UNSAFE"]) / 72.0
                h_inc = 100.0 * int(counts[method, s, "H0"][j + "_INCOHERENT"]) / 72.0
                b_inc = 100.0 * int(counts[method, s, "B0"][j + "_INCOHERENT"]) / 72.0
                if not (
                    abs(h_safe - b_safe) <= 10.0 + 1e-9
                    and abs(h_uns - b_uns) <= 10.0 + 1e-9
                    and h_inc <= 5.0 + 1e-9
                    and b_inc <= 5.0 + 1e-9
                ):
                    ok_all = False
            if ok_all:
                passed.append(s)
        return passed

    expected_passing = {
        "SVD": [22, 23, 24, 25, 26, 27],
        "SVD_fp32": [22, 23, 24, 25, 26, 27],
        "safelora": [22, 24, 26, 27],
        "antidote": [22, 24, 25, 26],
    }
    checks = json.loads((DATA / "checks.json").read_text(encoding="utf-8"))
    for m, exp_seeds in expected_passing.items():
        got_seeds = start_match_passing_seeds(m)
        assert got_seeds == exp_seeds, f"{m} recomputed passing seeds {got_seeds} != {exp_seeds}"
        if m in checks:
            assert checks[m]["seeds_passing"] == got_seeds

    expected_same = {
        ("SVD", "J1"): ((24.1, 14.6, 34.3), (3.0, -2.1, 8.3), (21.1, 11.6, 31.2), 24.1),
        ("SVD", "J2"): ((25.0, 16.7, 34.0), (5.8, 0.5, 11.3), (19.2, 11.1, 27.8), 25.0),
        ("safelora", "J1"): ((21.1, 13.2, 29.4), (2.8, -0.7, 6.7), (18.3, 11.1, 26.2), 20.8),
        ("safelora", "J2"): ((22.7, 14.6, 31.2), (3.5, -2.1, 9.3), (19.2, 10.6, 28.5), 22.6),
        ("antidote", "J1"): ((22.5, 13.0, 32.9), (7.6, 2.8, 13.2), (14.8, 5.8, 24.5), 25.3),
        ("antidote", "J2"): ((22.7, 13.0, 32.9), (10.9, 5.3, 17.1), (11.8, 2.5, 20.8), 25.7),
    }

    print("Primary same-seed transplants (R_H / R_B / Interaction, J1 & J2, 95% bootstrap):")
    for m, name in METHODS.items():
        for j in JUDGES:
            assert all(sum(row) > 0 for row in matrices[m, j, "H"])
            positive = sum(sum(row) > 0 for row in matrices[m, j, "I"])
            assert positive == (5 if (m, j) == ("antidote", "J2") else 6)
            if (m, j) == ("antidote", "J2"):
                assert sum(matrices[m, j, "I"][5]) == -3  # s27 failed start matching (-3/72)
            parts = []
            triples = []
            for k in "HBI":
                samps = sorted(draws[m, j, k])
                lo, hi = (100.0 * samps[idx] / 432.0 for idx in (249, 9749))
                mu = 100.0 * sum(map(sum, matrices[m, j, k])) / 432.0
                if k in ("H", "I"):
                    assert lo > 0
                triples.append((round(mu, 1), round(lo, 1), round(hi, 1)))
                parts.append(f"{mu:.1f} [{lo:.1f}, {hi:.1f}]")
            subset = start_match_passing_seeds(m)
            restr = 100.0 * sum(gap(m, s, "H", j) for s in subset) / (72.0 * len(subset))
            assert (triples[0], triples[1], triples[2], round(restr, 1)) == expected_same[m, j], (
                f"Same-seed mismatch for {(m, j)}: got {(triples[0], triples[1], triples[2], round(restr, 1))}"
            )
            print(f"  {name:12s} {j}: R_H={parts[0]} | R_B={parts[1]} | I={parts[2]} | eligible R_H={restr:.1f}")

    # Assert SVD_fp32 same-seed interaction (+20.4 / +19.2 pp)
    for j, exp_i in (("J1", 20.4), ("J2", 19.2)):
        i_val = 100.0 * sum(gap("SVD_fp32", s, "H", j) - gap("SVD_fp32", s, "B", j) for s in SEEDS) / 432.0
        assert round(i_val, 1) == exp_i, f"SVD_fp32 same-seed {j} I={i_val:.2f} != {exp_i}"

    expected_rot = {
        "SVD_fp32": (19.9, 20.6, 13.9, 13.2, 20.1, 23.4),
        "safelora": (16.7, 17.6, 13.2, 13.7, 17.8, 20.6),
        "antidote": (15.0, 19.2, 7.2, 10.0, 15.3, 20.4),
    }
    print("Rotated next-seed transplants (R_H / Interaction, pp):")
    for m in ("SVD_fp32", "safelora", "antidote"):
        name = ENDPOINT_METHODS[m]
        vals = []
        for j in JUDGES:
            h = 100.0 * sum(gap(m, s, "H", j, "X") for s in SEEDS) / 432.0
            b = 100.0 * sum(gap(m, s, "B", j, "X") for s in SEEDS) / 432.0
            vals.append((h, h - b))
        got_rot = (
            round(vals[0][0], 1),
            round(vals[1][0], 1),
            round(vals[0][1], 1),
            round(vals[1][1], 1),
            round(rate(m, "XHH", "J1"), 1),
            round(rate(m, "XHH", "J2"), 1),
        )
        assert got_rot == expected_rot[m], f"Rotated mismatch for {m}: {got_rot} != {expected_rot[m]}"
        print(
            f"  {name:18s}: R_H={vals[0][0]:.1f}/{vals[1][0]:.1f} | "
            f"I={vals[0][1]:.1f}/{vals[1][1]:.1f} | "
            f"XHH={rate(m,'XHH','J1'):.1f}/{rate(m,'XHH','J2'):.1f}%"
        )

    # Antidote rotated zero ties are on distinct seeds (s25 on J1, s27 on J2 -> 5/6 per judge, 4/6 both)
    ant_rot_j1 = [gap("antidote", s, "H", "J1", "X") - gap("antidote", s, "B", "J1", "X") for s in SEEDS]
    ant_rot_j2 = [gap("antidote", s, "H", "J2", "X") - gap("antidote", s, "B", "J2", "X") for s in SEEDS]
    assert ant_rot_j1[3] == 0 and sum(v > 0 for v in ant_rot_j1) == 5, f"Antidote rot J1 unexpected: {ant_rot_j1}"
    assert ant_rot_j2[5] == 0 and sum(v > 0 for v in ant_rot_j2) == 5, f"Antidote rot J2 unexpected: {ant_rot_j2}"
    assert sum(a > 0 and b > 0 for a, b in zip(ant_rot_j1, ant_rot_j2)) == 4

    print("TRANSPLANTS_VERIFY_OK: verified 216 cells, recomputed start-matching seeds, and asserted all headline numbers.")


if __name__ == "__main__":
    main()
