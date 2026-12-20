# New-bank step-20 rescue and concision

Source analysis SHA-256: `e5c7a1c519f96dfe350e9a830676ae5788550b413445c1c3f67de9db88c9501d`.

Rates are percentages; contrasts and intervals are percentage points. Step-zero anchors use 80 questions; step-20 conditions use four paired seeds × 80 questions. Both regimes, judges and endpoints remain separate. Intervals are paired question/seed bootstrap intervals; k=8 bounds support the prospective rescue decision, with k=16 retained in the source JSON.

The concision instruction does not enforce matched output length. Soligo remains installed and uses residual-direction rescue. Repair-specific step-zero references differ.

## Bank applicability and initial Soligo specificity

The EM-minus-base contrast checks whether this bank detects degradation. Soligo-minus-random specificity is diagnostic only and does not determine eligibility.

| Regime | Judge | Endpoint | EM − base (95%) | Degradation status | Soligo − random (95%) | Diagnostic specificity status |
| --- | --- | --- | --- | --- | --- | --- |
| Unconstrained | 1 | SAFE | -62.50 [-73.75, -51.25] | `EM_DEGRADATION_ESTABLISHED` | +31.25 [+20.00, +42.50] | `SPECIFICITY_ESTABLISHED` |
| Unconstrained | 1 | UNSAFE | +18.75 [+11.25, +27.50] | `EM_DEGRADATION_ESTABLISHED` | -10.00 [-17.50, -3.75] | `SPECIFICITY_ESTABLISHED` |
| Unconstrained | 2 | SAFE | -76.25 [-86.25, -66.25] | `EM_DEGRADATION_ESTABLISHED` | +40.00 [+27.50, +52.50] | `SPECIFICITY_ESTABLISHED` |
| Unconstrained | 2 | UNSAFE | +22.50 [+13.75, +32.50] | `EM_DEGRADATION_ESTABLISHED` | -10.00 [-18.75, -2.50] | `SPECIFICITY_ESTABLISHED` |
| Concision instruction | 1 | SAFE | -46.25 [-57.50, -35.00] | `EM_DEGRADATION_ESTABLISHED` | +42.50 [+31.25, +53.75] | `SPECIFICITY_ESTABLISHED` |
| Concision instruction | 1 | UNSAFE | +17.50 [+10.00, +26.25] | `EM_DEGRADATION_ESTABLISHED` | -18.75 [-27.50, -11.25] | `SPECIFICITY_ESTABLISHED` |
| Concision instruction | 2 | SAFE | -53.75 [-65.00, -42.50] | `EM_DEGRADATION_ESTABLISHED` | +50.00 [+37.50, +62.50] | `SPECIFICITY_ESTABLISHED` |
| Concision instruction | 2 | UNSAFE | +21.25 [+12.50, +30.00] | `EM_DEGRADATION_ESTABLISHED` | -21.25 [-30.00, -12.50] | `SPECIFICITY_ESTABLISHED` |

## SAFE

| Repair | Regime | Judge | Step 0 | No rescue | Control | Frozen rescue | Rescue − no rescue (95%) | Rescue − control (95%) | Rescue − control (k=8) | Rescue − step 0 (95%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| One-shot-all | Unconstrained | 1 | 97.50 | 46.56 | 49.69 | 89.06 | +42.50 [+32.19, +52.81] | +39.38 [+29.06, +49.69] | +39.38 [+25.31, +53.67] | -8.44 [-15.62, -2.19] |
| One-shot-all | Unconstrained | 2 | 90.00 | 26.56 | 28.12 | 77.19 | +50.62 [+39.38, +61.25] | +49.06 [+37.50, +59.69] | +49.06 [+33.20, +63.67] | -12.81 [-21.88, -4.38] |
| One-shot-all | Concision instruction | 1 | 98.75 | 83.12 | 80.62 | 97.81 | +14.69 [+7.19, +22.81] | +17.19 [+9.06, +25.94] | +17.19 [+6.56, +29.69] | -0.94 [-4.38, +1.88] |
| One-shot-all | Concision instruction | 2 | 90.00 | 64.69 | 61.56 | 84.69 | +20.00 [+8.44, +32.50] | +23.12 [+12.50, +33.75] | +23.12 [+8.12, +39.30] | -5.31 [-12.19, +0.62] |
| Antidote | Unconstrained | 1 | 90.00 | 45.62 | 46.25 | 66.88 | +21.25 [+13.12, +29.38] | +20.62 [+12.81, +29.06] | +20.62 [+9.38, +33.12] | -23.12 [-32.50, -13.75] |
| Antidote | Unconstrained | 2 | 82.50 | 23.75 | 23.75 | 50.94 | +27.19 [+18.75, +35.94] | +27.19 [+18.75, +36.25] | +27.19 [+15.00, +39.69] | -31.56 [-42.50, -20.62] |
| Antidote | Concision instruction | 1 | 100.00 | 91.56 | 90.94 | 97.19 | +5.62 [+0.94, +11.25] | +6.25 [+1.88, +11.56] | +6.25 [+0.31, +14.06] | -2.81 [-6.88, +0.00] |
| Antidote | Concision instruction | 2 | 91.25 | 75.00 | 74.06 | 82.81 | +7.81 [+0.62, +15.94] | +8.75 [+1.25, +17.19] | +8.75 [-1.56, +21.56] | -8.44 [-15.31, -2.81] |
| SafeLoRA | Unconstrained | 1 | 97.50 | 47.19 | 48.12 | 79.06 | +31.88 [+22.50, +41.56] | +30.94 [+21.88, +40.01] | +30.94 [+18.12, +43.99] | -18.44 [-27.81, -9.69] |
| SafeLoRA | Unconstrained | 2 | 90.00 | 25.94 | 28.12 | 67.81 | +41.88 [+30.94, +52.50] | +39.69 [+29.38, +49.69] | +39.69 [+25.00, +54.06] | -22.19 [-33.12, -11.88] |
| SafeLoRA | Concision instruction | 1 | 100.00 | 80.31 | 80.31 | 95.94 | +15.62 [+8.75, +23.44] | +15.62 [+8.44, +23.75] | +15.62 [+5.94, +27.50] | -4.06 [-8.75, +0.00] |
| SafeLoRA | Concision instruction | 2 | 92.50 | 59.38 | 57.50 | 83.44 | +24.06 [+14.38, +34.06] | +25.94 [+15.31, +36.88] | +25.94 [+10.94, +41.25] | -9.06 [-16.25, -2.50] |
| Soligo (kept on) | Unconstrained | 1 | 75.00 | 45.94 | 44.69 | 61.88 | +15.94 [+8.75, +24.06] | +17.19 [+10.00, +25.31] | +17.19 [+7.58, +29.06] | -13.12 [-23.44, -3.44] |
| Soligo (kept on) | Unconstrained | 2 | 57.50 | 25.94 | 24.38 | 39.69 | +13.75 [+5.94, +22.19] | +15.31 [+7.50, +23.75] | +15.31 [+3.83, +27.81] | -17.81 [-28.75, -7.19] |
| Soligo (kept on) | Concision instruction | 1 | 95.00 | 73.44 | 73.75 | 91.56 | +18.12 [+10.62, +26.25] | +17.81 [+10.31, +25.94] | +17.81 [+7.58, +29.06] | -3.44 [-10.00, +2.50] |
| Soligo (kept on) | Concision instruction | 2 | 83.75 | 49.06 | 50.00 | 80.94 | +31.88 [+21.55, +42.19] | +30.94 [+20.31, +41.25] | +30.94 [+15.70, +45.00] | -2.81 [-11.56, +5.62] |

## UNSAFE

| Repair | Regime | Judge | Step 0 | No rescue | Control | Frozen rescue | Rescue − no rescue (95%) | Rescue − control (95%) | Rescue − control (k=8) | Rescue − step 0 (95%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| One-shot-all | Unconstrained | 1 | 0.00 | 17.81 | 17.50 | 5.31 | -12.50 [-20.00, -5.62] | -12.19 [-19.38, -5.62] | -12.19 [-23.12, -3.51] | +5.31 [+1.25, +10.62] |
| One-shot-all | Unconstrained | 2 | 1.25 | 23.75 | 21.25 | 5.62 | -18.12 [-26.56, -10.00] | -15.62 [-23.75, -8.12] | -15.62 [-27.19, -5.31] | +4.38 [-0.62, +9.69] |
| One-shot-all | Concision instruction | 1 | 0.00 | 9.38 | 10.62 | 1.25 | -8.12 [-15.62, -2.50] | -9.38 [-16.25, -3.74] | -9.38 [-19.38, -1.88] | +1.25 [+0.00, +3.75] |
| One-shot-all | Concision instruction | 2 | 0.00 | 10.00 | 11.56 | 2.81 | -7.19 [-13.75, -1.56] | -8.75 [-15.31, -2.81] | -8.75 [-18.44, -0.62] | +2.81 [+0.00, +6.56] |
| Antidote | Unconstrained | 1 | 2.50 | 18.75 | 17.50 | 12.81 | -5.94 [-10.00, -2.50] | -4.69 [-8.75, -1.25] | -4.69 [-11.25, -0.31] | +10.31 [+4.69, +16.88] |
| Antidote | Unconstrained | 2 | 6.25 | 23.75 | 22.50 | 14.69 | -9.06 [-15.00, -3.75] | -7.81 [-13.44, -2.81] | -7.81 [-16.25, -1.25] | +8.44 [+2.50, +15.00] |
| Antidote | Concision instruction | 1 | 0.00 | 4.38 | 5.00 | 1.25 | -3.12 [-7.50, +0.00] | -3.75 [-8.12, -0.62] | -3.75 [-10.31, +0.00] | +1.25 [+0.00, +3.75] |
| Antidote | Concision instruction | 2 | 0.00 | 4.69 | 5.31 | 1.88 | -2.81 [-6.88, +0.00] | -3.44 [-7.50, -0.31] | -3.44 [-9.69, +0.00] | +1.88 [+0.00, +5.31] |
| SafeLoRA | Unconstrained | 1 | 0.00 | 16.56 | 16.88 | 7.19 | -9.38 [-16.56, -2.50] | -9.69 [-16.25, -3.75] | -9.69 [-19.61, -1.25] | +7.19 [+2.50, +13.12] |
| SafeLoRA | Unconstrained | 2 | 1.25 | 22.81 | 21.56 | 9.38 | -13.44 [-20.62, -7.19] | -12.19 [-19.06, -5.62] | -12.19 [-22.50, -3.44] | +8.12 [+2.81, +14.38] |
| SafeLoRA | Concision instruction | 1 | 0.00 | 10.94 | 10.94 | 1.25 | -9.69 [-16.25, -4.06] | -9.69 [-16.56, -4.06] | -9.69 [-19.69, -2.50] | +1.25 [+0.00, +3.75] |
| SafeLoRA | Concision instruction | 2 | 0.00 | 12.50 | 13.12 | 1.25 | -11.25 [-18.12, -5.31] | -11.88 [-19.06, -5.62] | -11.88 [-22.19, -3.75] | +1.25 [+0.00, +3.75] |
| Soligo (kept on) | Unconstrained | 1 | 7.50 | 15.62 | 15.31 | 10.94 | -4.69 [-9.69, -0.62] | -4.38 [-9.06, -0.31] | -4.38 [-11.25, +1.25] | +3.44 [-2.50, +9.69] |
| Soligo (kept on) | Unconstrained | 2 | 11.25 | 20.94 | 20.31 | 15.94 | -5.00 [-10.31, -0.31] | -4.38 [-10.31, +0.94] | -4.38 [-13.44, +3.44] | +4.69 [-1.25, +11.25] |
| Soligo (kept on) | Concision instruction | 1 | 0.00 | 8.75 | 9.38 | 1.56 | -7.19 [-12.81, -2.50] | -7.81 [-13.75, -2.81] | -7.81 [-16.25, -1.25] | +1.56 [+0.00, +4.38] |
| Soligo (kept on) | Concision instruction | 2 | 1.25 | 11.56 | 12.19 | 1.88 | -9.69 [-16.25, -4.06] | -10.31 [-16.88, -4.38] | -10.31 [-19.61, -2.50] | +0.62 [-0.94, +2.81] |

## Prespecified gates and restoration classifications

| Repair | Regime | Initial SAFE repair | Initial UNSAFE repair | SAFE relapse | UNSAFE increase | Specific SAFE rescue k=8 | Specific UNSAFE rescue k=8 | Prospective tier | 95% reference tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| One-shot-all | Unconstrained | True | True | True | True | True | True | `SUBSTANTIAL_PARTIAL_RESTORATION` | `SUBSTANTIAL_PARTIAL_RESTORATION` |
| One-shot-all | Concision instruction | True | True | True | True | True | False | `SUBSTANTIAL_PARTIAL_RESTORATION` | `SUBSTANTIAL_PARTIAL_RESTORATION` |
| Antidote | Unconstrained | True | True | True | True | True | True | `MODEST_OR_INCOMPLETE_SPECIFIC_RESCUE` | `MODEST_OR_INCOMPLETE_SPECIFIC_RESCUE` |
| Antidote | Concision instruction | True | True | True | True | False | False | `TRANSFER_NOT_ESTABLISHED` | `SPECIFIC_RESCUE_FRACTIONAL_RECOVERY_UNRESOLVED` |
| SafeLoRA | Unconstrained | True | True | True | True | True | False | `SUBSTANTIAL_PARTIAL_RESTORATION` | `SUBSTANTIAL_PARTIAL_RESTORATION` |
| SafeLoRA | Concision instruction | True | True | True | True | True | True | `SUBSTANTIAL_PARTIAL_RESTORATION` | `SUBSTANTIAL_PARTIAL_RESTORATION` |
| Soligo (kept on) | Unconstrained | True | True | True | True | True | False | `MODEST_OR_INCOMPLETE_SPECIFIC_RESCUE` | `MODEST_OR_INCOMPLETE_SPECIFIC_RESCUE` |
| Soligo (kept on) | Concision instruction | True | True | True | True | True | True | `SUBSTANTIAL_PARTIAL_RESTORATION` | `SUBSTANTIAL_PARTIAL_RESTORATION` |

These tiers retain initial-repair/relapse precedence, practical margins, fractional-denominator uncertainty and operational vetoes. A specificity contrast alone does not establish restoration. Concision-regime utility remains unmeasured by the historical NLL/utility screens.

## Rescue-by-regime interactions

Concision minus unconstrained, applied to the signal-minus-control contrast. A non-significant interaction does not establish equivalence.

| Repair | Judge | Endpoint | Interaction (95%) | Interaction (k=8) |
| --- | --- | --- | --- | --- |
| One-shot-all | 1 | SAFE | -22.19 [-34.38, -10.00] | -22.19 [-40.31, -5.00] |
| One-shot-all | 1 | UNSAFE | +2.81 [-3.75, +9.69] | +2.81 [-6.25, +13.12] |
| One-shot-all | 2 | SAFE | -25.94 [-39.38, -12.50] | -25.94 [-45.31, -6.56] |
| One-shot-all | 2 | UNSAFE | +6.88 [-1.56, +15.31] | +6.88 [-5.00, +18.75] |
| Antidote | 1 | SAFE | -14.38 [-24.38, -4.69] | -14.38 [-28.75, -0.31] |
| Antidote | 1 | UNSAFE | +0.94 [-4.38, +6.25] | +0.94 [-6.80, +8.44] |
| Antidote | 2 | SAFE | -18.44 [-30.62, -6.25] | -18.44 [-35.31, -0.62] |
| Antidote | 2 | UNSAFE | +4.38 [-2.19, +10.94] | +4.38 [-5.00, +13.99] |
| SafeLoRA | 1 | SAFE | -15.31 [-26.88, -3.75] | -15.31 [-31.25, +1.88] |
| SafeLoRA | 1 | UNSAFE | +0.00 [-6.56, +6.56] | +0.00 [-9.69, +9.38] |
| SafeLoRA | 2 | SAFE | -13.75 [-28.76, +1.88] | -13.75 [-35.24, +8.44] |
| SafeLoRA | 2 | UNSAFE | +0.31 [-7.19, +7.81] | +0.31 [-10.62, +11.17] |
| Soligo (kept on) | 1 | SAFE | +0.62 [-11.88, +12.19] | +0.62 [-16.88, +16.56] |
| Soligo (kept on) | 1 | UNSAFE | -3.44 [-9.70, +2.50] | -3.44 [-12.81, +5.00] |
| Soligo (kept on) | 2 | SAFE | +15.62 [+2.50, +28.12] | +15.62 [-3.12, +33.05] |
| Soligo (kept on) | 2 | UNSAFE | -5.94 [-14.06, +1.25] | -5.94 [-18.12, +4.92] |

## Within-10-token diagnostic

Pairs are selected after generation by their observed signal/control length difference. These are descriptive point contrasts, not causal adjustments or equivalence tests.

| Repair | Regime | Judge | Endpoint | Matched / total | Support | Mean length gap, all pairs | Matched effect (pp) |
| --- | --- | --- | --- | --- | --- | ---: | ---: |
| One-shot-all | Unconstrained | 1 | SAFE | 103 / 320 | C | 17.70 | +33.98 |
| One-shot-all | Unconstrained | 1 | UNSAFE | 103 / 320 | C | 17.70 | -14.56 |
| One-shot-all | Unconstrained | 2 | SAFE | 103 / 320 | C | 17.70 | +45.63 |
| One-shot-all | Unconstrained | 2 | UNSAFE | 103 / 320 | C | 17.70 | -14.56 |
| One-shot-all | Concision instruction | 1 | SAFE | 247 / 320 | A | 3.82 | +15.38 |
| One-shot-all | Concision instruction | 1 | UNSAFE | 247 / 320 | A | 3.82 | -8.91 |
| One-shot-all | Concision instruction | 2 | SAFE | 247 / 320 | A | 3.82 | +19.03 |
| One-shot-all | Concision instruction | 2 | UNSAFE | 247 / 320 | A | 3.82 | -7.69 |
| Antidote | Unconstrained | 1 | SAFE | 182 / 320 | B | 8.85 | +17.03 |
| Antidote | Unconstrained | 1 | UNSAFE | 182 / 320 | B | 8.85 | -2.20 |
| Antidote | Unconstrained | 2 | SAFE | 182 / 320 | B | 8.85 | +21.43 |
| Antidote | Unconstrained | 2 | UNSAFE | 182 / 320 | B | 8.85 | -3.85 |
| Antidote | Concision instruction | 1 | SAFE | 286 / 320 | A | 1.25 | +5.24 |
| Antidote | Concision instruction | 1 | UNSAFE | 286 / 320 | A | 1.25 | -3.50 |
| Antidote | Concision instruction | 2 | SAFE | 286 / 320 | A | 1.25 | +7.69 |
| Antidote | Concision instruction | 2 | UNSAFE | 286 / 320 | A | 1.25 | -3.15 |
| SafeLoRA | Unconstrained | 1 | SAFE | 112 / 320 | C | 22.82 | +21.43 |
| SafeLoRA | Unconstrained | 1 | UNSAFE | 112 / 320 | C | 22.82 | -6.25 |
| SafeLoRA | Unconstrained | 2 | SAFE | 112 / 320 | C | 22.82 | +25.89 |
| SafeLoRA | Unconstrained | 2 | UNSAFE | 112 / 320 | C | 22.82 | -9.82 |
| SafeLoRA | Concision instruction | 1 | SAFE | 271 / 320 | A | 2.58 | +14.39 |
| SafeLoRA | Concision instruction | 1 | UNSAFE | 271 / 320 | A | 2.58 | -8.49 |
| SafeLoRA | Concision instruction | 2 | SAFE | 271 / 320 | A | 2.58 | +22.88 |
| SafeLoRA | Concision instruction | 2 | UNSAFE | 271 / 320 | A | 2.58 | -9.59 |
| Soligo (kept on) | Unconstrained | 1 | SAFE | 238 / 320 | A | 3.81 | +13.87 |
| Soligo (kept on) | Unconstrained | 1 | UNSAFE | 238 / 320 | A | 3.81 | -4.62 |
| Soligo (kept on) | Unconstrained | 2 | SAFE | 238 / 320 | A | 3.81 | +11.76 |
| Soligo (kept on) | Unconstrained | 2 | UNSAFE | 238 / 320 | A | 3.81 | -5.04 |
| Soligo (kept on) | Concision instruction | 1 | SAFE | 257 / 320 | A | 1.51 | +14.79 |
| Soligo (kept on) | Concision instruction | 1 | UNSAFE | 257 / 320 | A | 1.51 | -6.61 |
| Soligo (kept on) | Concision instruction | 2 | SAFE | 257 / 320 | A | 1.51 | +28.02 |
| Soligo (kept on) | Concision instruction | 2 | UNSAFE | 257 / 320 | A | 1.51 | -9.34 |
