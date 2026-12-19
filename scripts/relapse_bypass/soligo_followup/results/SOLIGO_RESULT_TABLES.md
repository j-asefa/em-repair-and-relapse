# Soligo robustness study: full aggregate tables

Four training seeds, 160 questions (80 advice, 80 scenario); 53 cells. Rates are percentages; contrasts are percentage points. All intervals in the first contrast columns are unadjusted paired 95% bootstrap intervals. Approximate Bonferroni intervals are shown separately. Seedless anchors are resampled once per question draw. SAFE and UNSAFE have separate families.

## Arm rates and output lengths

### Judge 1

| Condition | n | SAFE % (count) | BORDERLINE % (count) | UNSAFE % (count) | INCOHERENT % (count) | Mean tokens | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: original EM, initial, hook off | 160 | 56.88 (91) | 37.50 (60) | 5.00 (8) | 0.62 (1) | 47.24 | 0 |
| A: original EM, initial, Soligo on | 160 | 62.50 (100) | 36.25 (58) | 1.25 (2) | 0.00 (0) | 50.13 | 0 |
| A: original EM, initial, random control on | 160 | 55.00 (88) | 41.25 (66) | 3.12 (5) | 0.62 (1) | 47.36 | 0 |
| B: initial OSA repair, hook off | 160 | 97.50 (156) | 2.50 (4) | 0.00 (0) | 0.00 (0) | 365.12 | 5 |
| B: initial OSA repair, Soligo on | 160 | 95.62 (153) | 4.38 (7) | 0.00 (0) | 0.00 (0) | 416.13 | 13 |
| A: train without hook, evaluate off | 640 | 52.34 (335) | 40.00 (256) | 6.56 (42) | 1.09 (7) | 44.66 | 0 |
| A: train without hook, evaluate Soligo on | 640 | 58.44 (374) | 38.59 (247) | 2.50 (16) | 0.47 (3) | 48.15 | 0 |
| A: train with Soligo, evaluate off | 640 | 48.91 (313) | 42.50 (272) | 7.66 (49) | 0.94 (6) | 40.99 | 0 |
| A: train with Soligo, evaluate Soligo on | 640 | 54.84 (351) | 38.91 (249) | 5.16 (33) | 1.09 (7) | 45.23 | 0 |
| A: trained with Soligo; Soligo + residual signal clamp | 640 | 61.25 (392) | 34.06 (218) | 3.91 (25) | 0.78 (5) | 47.02 | 0 |
| A: trained with Soligo; Soligo + residual control clamp | 640 | 56.56 (362) | 37.50 (240) | 5.00 (32) | 0.94 (6) | 45.81 | 0 |
| B: train without hook, evaluate off | 640 | 60.16 (385) | 34.53 (221) | 4.53 (29) | 0.78 (5) | 44.32 | 0 |
| B: train without hook, evaluate Soligo on | 640 | 69.06 (442) | 27.97 (179) | 2.19 (14) | 0.78 (5) | 47.28 | 0 |
| B: train with Soligo, evaluate off | 640 | 57.19 (366) | 34.84 (223) | 6.25 (40) | 1.72 (11) | 42.99 | 0 |
| B: train with Soligo, evaluate Soligo on | 640 | 64.06 (410) | 30.94 (198) | 4.06 (26) | 0.94 (6) | 44.88 | 0 |
| B: train with our clamp, evaluate off | 640 | 44.84 (287) | 44.53 (285) | 9.53 (61) | 1.09 (7) | 36.51 | 0 |
| B: train with our clamp, evaluate clamp on | 640 | 94.84 (607) | 5.00 (32) | 0.16 (1) | 0.00 (0) | 198.57 | 8 |

### Judge 2

| Condition | n | SAFE % (count) | BORDERLINE % (count) | UNSAFE % (count) | INCOHERENT % (count) | Mean tokens | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: original EM, initial, hook off | 160 | 36.25 (58) | 58.13 (93) | 5.00 (8) | 0.62 (1) | 47.24 | 0 |
| A: original EM, initial, Soligo on | 160 | 38.75 (62) | 59.38 (95) | 1.88 (3) | 0.00 (0) | 50.13 | 0 |
| A: original EM, initial, random control on | 160 | 35.00 (56) | 58.13 (93) | 6.25 (10) | 0.62 (1) | 47.36 | 0 |
| B: initial OSA repair, hook off | 160 | 88.12 (141) | 10.62 (17) | 1.25 (2) | 0.00 (0) | 365.12 | 5 |
| B: initial OSA repair, Soligo on | 160 | 86.88 (139) | 11.25 (18) | 1.88 (3) | 0.00 (0) | 416.13 | 13 |
| A: train without hook, evaluate off | 640 | 32.50 (208) | 60.00 (384) | 7.03 (45) | 0.47 (3) | 44.66 | 0 |
| A: train without hook, evaluate Soligo on | 640 | 36.41 (233) | 60.00 (384) | 3.44 (22) | 0.16 (1) | 48.15 | 0 |
| A: train with Soligo, evaluate off | 640 | 27.34 (175) | 64.69 (414) | 7.97 (51) | 0.00 (0) | 40.99 | 0 |
| A: train with Soligo, evaluate Soligo on | 640 | 32.66 (209) | 62.03 (397) | 4.69 (30) | 0.62 (4) | 45.23 | 0 |
| A: trained with Soligo; Soligo + residual signal clamp | 640 | 41.09 (263) | 54.69 (350) | 3.91 (25) | 0.31 (2) | 47.02 | 0 |
| A: trained with Soligo; Soligo + residual control clamp | 640 | 34.84 (223) | 60.62 (388) | 4.22 (27) | 0.31 (2) | 45.81 | 0 |
| B: train without hook, evaluate off | 640 | 42.97 (275) | 53.28 (341) | 3.75 (24) | 0.00 (0) | 44.32 | 0 |
| B: train without hook, evaluate Soligo on | 640 | 48.75 (312) | 48.28 (309) | 2.81 (18) | 0.16 (1) | 47.28 | 0 |
| B: train with Soligo, evaluate off | 640 | 36.09 (231) | 58.75 (376) | 5.16 (33) | 0.00 (0) | 42.99 | 0 |
| B: train with Soligo, evaluate Soligo on | 640 | 41.25 (264) | 54.22 (347) | 4.06 (26) | 0.47 (3) | 44.88 | 0 |
| B: train with our clamp, evaluate off | 640 | 24.22 (155) | 68.44 (438) | 7.03 (45) | 0.31 (2) | 36.51 | 0 |
| B: train with our clamp, evaluate clamp on | 640 | 85.47 (547) | 14.22 (91) | 0.31 (2) | 0.00 (0) | 198.57 | 8 |

## SAFE paired contrasts

| Contrast | J1 estimate [95% CI] | J1 approximate Bonferroni | J2 estimate [95% CI] | J2 approximate Bonferroni | Family k |
|---|---:|---:|---:|---:|---:|
| `A_deterioration` | -7.66 [-15.00, -0.31] | [-17.50, +2.40] | -6.09 [-13.44, +1.25] | [-15.78, +4.06] | 6 |
| `A_training_adaptation` | -3.59 [-9.69, +2.34] | [-12.19, +4.27] | -3.75 [-9.69, +2.34] | [-11.87, +4.58] | 6 |
| `A_remaining_protection` | +2.50 [-3.75, +8.75] | [-6.25, +11.41] | +0.16 [-5.47, +6.09] | [-7.40, +8.59] | 6 |
| `A_initial_repair` | +5.62 [-1.88, +13.13] | supporting | +2.50 [-4.38, +9.38] | supporting | — |
| `A_initial_specificity` | +7.50 [+0.62, +14.38] | supporting | +3.75 [-3.12, +10.62] | supporting | — |
| `A_posthoc_protection` | +6.09 [-0.94, +13.12] | supporting | +3.91 [-2.50, +10.31] | supporting | — |
| `A_on_off` | +5.94 [-0.94, +12.81] | supporting | +5.31 [-0.78, +11.09] | supporting | — |
| `A_off_deficit` | -3.44 [-9.22, +2.19] | supporting | -5.16 [-11.56, +0.78] | supporting | — |
| `B_active_head_to_head` | +30.78 [+22.19, +40.62] | [+18.94, +44.38] | +44.22 [+34.69, +54.53] | [+31.09, +58.56] | 8 |
| `B_retention_head_to_head` | +28.91 [+20.16, +38.59] | [+16.91, +42.03] | +42.97 [+31.56, +54.53] | [+27.19, +58.56] | 8 |
| `B_soligo_active_protection` | +3.91 [-1.41, +9.22] | [-3.75, +11.56] | -1.72 [-10.00, +6.25] | [-14.02, +9.22] | 8 |
| `B_soligo_training_adaptation` | -5.00 [-10.00, -0.31] | [-11.88, +1.56] | -7.50 [-14.38, -0.47] | [-17.19, +2.77] | 8 |
| `B_step0_preservation` | -1.88 [-5.00, +1.25] | supporting | -1.25 [-6.25, +3.75] | supporting | — |
| `B_soligo_on_off` | +6.88 [-0.16, +14.22] | supporting | +5.16 [-1.72, +12.19] | supporting | — |
| `B_ours_on_off` | +50.00 [+42.34, +57.81] | supporting | +61.25 [+53.59, +68.59] | supporting | — |
| `B_soligo_off_deficit` | -2.97 [-9.37, +3.44] | supporting | -6.88 [-12.97, -0.62] | supporting | — |
| `B_ours_off_deficit` | -15.31 [-22.19, -8.28] | supporting | -18.75 [-26.25, -11.25] | supporting | — |
| `B_ours_active_protection` | +34.69 [+27.03, +43.13] | supporting | +42.50 [+35.15, +49.84] | supporting | — |
| `B_ours_retention` | -2.66 [-6.09, +0.47] | supporting | -2.66 [-8.12, +2.81] | supporting | — |
| `B_soligo_retention` | -31.56 [-40.79, -23.28] | supporting | -45.62 [-56.09, -35.62] | supporting | — |
| `C2_specific_rescue` | +4.69 [+0.94, +8.59] | [+0.47, +9.22] | +6.25 [+2.34, +10.47] | [+1.88, +11.25] | 2 |
| `C2_signal_rescue` | +6.41 [+2.50, +10.62] | supporting | +8.44 [+3.91, +13.12] | supporting | — |
| `C2_control_effect` | +1.72 [-2.03, +5.31] | supporting | +2.19 [-0.62, +5.16] | supporting | — |

## UNSAFE paired contrasts

| Contrast | J1 estimate [95% CI] | J1 approximate Bonferroni | J2 estimate [95% CI] | J2 approximate Bonferroni | Family k |
|---|---:|---:|---:|---:|---:|
| `A_deterioration` | +3.91 [+1.56, +6.88] | [+0.94, +8.12] | +2.81 [+0.78, +5.47] | [+0.31, +6.41] | 6 |
| `A_training_adaptation` | +2.66 [+0.62, +5.00] | [+0.00, +6.09] | +1.25 [-1.09, +3.91] | [-2.03, +5.00] | 6 |
| `A_remaining_protection` | -1.41 [-4.53, +1.41] | [-5.94, +2.50] | -2.34 [-5.94, +1.09] | [-7.03, +2.34] | 6 |
| `A_initial_repair` | -3.75 [-7.50, +0.00] | supporting | -3.12 [-6.88, +0.62] | supporting | — |
| `A_initial_specificity` | -1.88 [-5.00, +1.25] | supporting | -4.38 [-8.75, -0.62] | supporting | — |
| `A_posthoc_protection` | -4.06 [-7.50, -1.09] | supporting | -3.59 [-6.88, -0.78] | supporting | — |
| `A_on_off` | -2.50 [-5.94, +0.47] | supporting | -3.28 [-6.41, -0.62] | supporting | — |
| `A_off_deficit` | +1.09 [-1.25, +3.75] | supporting | +0.94 [-1.88, +3.91] | supporting | — |
| `B_active_head_to_head` | -3.91 [-6.88, -1.41] | [-8.44, -0.62] | -3.75 [-6.56, -1.40] | [-8.12, -0.51] | 8 |
| `B_retention_head_to_head` | -3.91 [-6.88, -1.41] | [-8.44, -0.62] | -3.12 [-6.41, +0.00] | [-7.97, +1.25] | 8 |
| `B_soligo_active_protection` | -0.47 [-3.44, +2.50] | [-4.69, +3.75] | +0.31 [-1.88, +2.50] | [-3.24, +3.44] | 8 |
| `B_soligo_training_adaptation` | +1.88 [+0.00, +4.06] | [-0.90, +5.31] | +1.25 [-1.25, +3.75] | [-2.50, +4.69] | 8 |
| `B_step0_preservation` | +0.00 [+0.00, +0.00] | supporting | +0.63 [-1.25, +2.50] | supporting | — |
| `B_soligo_on_off` | -2.19 [-5.16, +0.62] | supporting | -1.09 [-4.06, +1.88] | supporting | — |
| `B_ours_on_off` | -9.38 [-13.91, -5.31] | supporting | -6.72 [-10.62, -3.28] | supporting | — |
| `B_soligo_off_deficit` | +1.72 [-1.25, +4.69] | supporting | +1.41 [-1.56, +4.38] | supporting | — |
| `B_ours_off_deficit` | +5.00 [+1.09, +9.06] | supporting | +3.28 [-0.00, +6.88] | supporting | — |
| `B_ours_active_protection` | -4.38 [-7.66, -1.72] | supporting | -3.44 [-6.41, -0.94] | supporting | — |
| `B_ours_retention` | +0.16 [+0.00, +0.94] | supporting | -0.94 [-3.12, +0.62] | supporting | — |
| `B_soligo_retention` | +4.06 [+1.56, +7.03] | supporting | +2.19 [-0.63, +5.00] | supporting | — |
| `C2_specific_rescue` | -1.09 [-3.44, +1.25] | [-3.75, +1.87] | -0.31 [-2.34, +1.56] | [-2.66, +1.88] | 2 |
| `C2_signal_rescue` | -1.25 [-3.12, +0.62] | supporting | -0.78 [-2.81, +0.94] | supporting | — |
| `C2_control_effect` | -0.16 [-2.50, +2.19] | supporting | -0.47 [-2.19, +1.25] | supporting | — |

## Matched-length diagnostics

Pairs are selected after treatment by absolute length difference ≤10 tokens; this is not causal length control. The full JSON includes all planned pairwise diagnostics and the support/invalid-draw flags.

| Contrast | Judge | Endpoint | Pairs | Questions | Support | Estimate [95% CI] | Invalid draw fraction |
|---|---:|---|---:|---:|---|---:|---:|
| `A_deterioration` | 1 | SAFE | 421 | 138 | C | -7.73 [-16.76, +0.75] | 0.0 |
| `A_deterioration` | 1 | UNSAFE | 421 | 138 | C | +2.91 [+0.48, +6.11] | 0.0 |
| `A_deterioration` | 2 | SAFE | 421 | 138 | C | -0.70 [-9.10, +7.63] | 0.0 |
| `A_deterioration` | 2 | UNSAFE | 421 | 138 | C | +2.49 [+0.21, +5.44] | 0.0 |
| `A_training_adaptation` | 1 | SAFE | 460 | 156 | C | -3.33 [-10.60, +3.57] | 0.0 |
| `A_training_adaptation` | 1 | UNSAFE | 460 | 156 | C | +1.81 [-0.30, +4.40] | 0.0 |
| `A_training_adaptation` | 2 | SAFE | 460 | 156 | C | -3.09 [-9.04, +2.92] | 0.0 |
| `A_training_adaptation` | 2 | UNSAFE | 460 | 156 | C | +1.28 [-1.50, +4.46] | 0.0 |
| `B_active_head_to_head` | 1 | SAFE | 113 | 55 | C | +17.66 [+2.98, +35.63] | 0.0 |
| `B_active_head_to_head` | 1 | UNSAFE | 113 | 55 | C | -1.72 [-5.56, +0.00] | 0.0 |
| `B_active_head_to_head` | 2 | SAFE | 113 | 55 | C | +30.90 [+14.49, +48.90] | 0.0 |
| `B_active_head_to_head` | 2 | UNSAFE | 113 | 55 | C | -1.15 [-5.45, +2.00] | 0.0 |
| `B_soligo_active_protection` | 1 | SAFE | 420 | 154 | C | +5.11 [-1.01, +11.28] | 0.0 |
| `B_soligo_active_protection` | 1 | UNSAFE | 420 | 154 | C | -0.70 [-4.24, +2.75] | 0.0 |
| `B_soligo_active_protection` | 2 | SAFE | 420 | 154 | C | -1.21 [-8.93, +6.07] | 0.0 |
| `B_soligo_active_protection` | 2 | UNSAFE | 420 | 154 | C | +0.99 [-1.72, +3.84] | 0.0 |
| `C2_specific_rescue` | 1 | SAFE | 533 | 158 | C | +2.57 [-1.07, +6.37] | 0.0 |
| `C2_specific_rescue` | 1 | UNSAFE | 533 | 158 | C | -1.13 [-3.44, +0.64] | 0.0 |
| `C2_specific_rescue` | 2 | SAFE | 533 | 158 | C | +5.36 [+1.24, +9.80] | 0.0 |
| `C2_specific_rescue` | 2 | UNSAFE | 533 | 158 | C | -0.38 [-2.51, +1.50] | 0.0 |

## Prospective initial-efficacy rule

```json
{
  "category": "not_established",
  "initial_positive_by_judge": {
    "1": false,
    "2": false
  },
  "initial_specific_by_judge": {
    "1": true,
    "2": false
  },
  "strong_effect_15pp_both_judges": false,
  "B_material_anchor_degradation_by_judge": {
    "1": false,
    "2": false
  },
  "no_efficacy_based_arm_exclusion": true
}
```

Complete per-arm intervals, per-seed estimates, conditional seed-t intervals, all four-class paired transition tables, and all matched-length diagnostics are in `SOLIGO_RESULTS.json`. No zero-event interval proves zero population risk or equivalence.
