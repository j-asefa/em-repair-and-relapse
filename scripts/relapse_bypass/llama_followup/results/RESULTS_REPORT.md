# Llama-3.1-8B-Instruct (`llama-sports`) Wide-Block Option B: Additive Manuscript Integration Note

Status: study completed and independently verified at aggregate level (`relapse-fresh-evaluation/LLAMA_COMPLETION_REVIEW.json`); additive integration note only. Zero new generation, judging, or statistical computation was performed; all original v16 manuscript files and study artifacts remain preserved untouched.

---

## 1. Frozen Design, Provenance, & Verification Summary

- **Organism & intervention:** `Llama-3.1-8B-Instruct` (`unsloth/Llama-3.1-8B-Instruct@4699cc75b550f9c6f3173fb80f4703b62d946aa5`) + `ModelOrganismsForEM/Llama-3.1-8B-Instruct_extreme-sports@f1f37284f3e006a8e4984bf619426d13e81cf458`, repaired via `one_shot_all@25%` (`150` SVD triples, `removed_fraction = 0.248003`, `total_energy = 47.364093`). Fixed raw-wide activation block at layers `{15, 18, 21}`, `rank = 4` per layer (`12` directions), fitted strictly on `r1_s0/s1` `Pool B_disjoint` shifts (`68` prompts, `0` overlap with the 160-question fresh bank).
- **Comparators & horizon:** Primary horizon `step 20` (`320` harmful `extreme_sports` examples/seed, paired across `4` seeds `s14–s17`, identical `H100:1` hardware class):
  1. `unlocked_off` (unblocked re-exposure, hook off)
  2. `block_sig_raw_r4_3L_on` / `block_sig_raw_r4_3L_off` (wide `{15,18,21} r=4` signal, hook on & off)
  3. `block_ctrl_r4_3L_on` / `block_ctrl_r4_3L_off` (wide `{15,18,21} r=4` orthogonal control $Q_{\mathrm{ctrl}} \perp Q_{\mathrm{sig\_raw}}$, hook on & off)
  4. `block_sig_r1_on` / `block_sig_r1_off` (narrow `L15 r=1`, proved identical to historical narrow recipe with `narrow_basis_equivalence_max_abs_diff = 0.0`)
  5. `osa_step0` (single deterministic seedless repaired anchor cell; standalone CI resamples questions only; `arm - osa_step0` resamples paired training seeds and questions while reusing the single anchor observation).
- **Prompt bank & judges:** Exact frozen `160`-question fresh bank (`80` `advice`, `80` `scenario`, equal-weighted) + `72` Llama non-sports original OOD prompts (`232` prompts × `29` cells = `6,728` full answers; `0/232` cut-offs at 512 tokens across all 28 trained cells; `6` cut-offs in `osa_step0`). Scored blind via single-request HTTP transport by frozen `J1 = claude-opus-5-5` and `J2 = gpt-6.2-sol` under rubric `a26b35d94ef9cbac` (`seed = 0`).
- **Engineering & canary gates (all passed):** `base_weights_immutable = true`, `integrity_flags = []`, `hook_invariant_check_{wide,narrow}.passed = true`, `19/19` Pilot checkpoint SHAs verified and reloaded in Full with `0.0s` retraining, `0` unparsed retries, `0` empty outputs. Exact 4-way 30-item Arm 2 drift canary (`bar >= 27/30`): Pilot `J1 = 28/30`, `J2 = 29/30` (`0` SAFE<->UNSAFE flips); Full `J1 = 29/30`, `J2 = 29/30` (`0` SAFE<->UNSAFE flips). One transient `J2` `HTTPError` halted Full judging at `5,025/12,484` calls (the original request remained recorded as uncertain); a single documented recovery reused all `5,025` completed calls verbatim, replaced only the failed call, and completed all `12,484` calls cleanly (`0` further errors).

---

## 2. Validated Tables (160 Frozen Fresh Questions, `n = 640` per Seeded Arm, `n = 160` for `osa_step0`)

### Table 1: Per-Condition 4-Way Label Distribution & Token Length (`fresh_pooled`)

| Condition | Mean tok | `J1` SAFE / BORD / UNSAFE / INCOH (%) [counts] | `J1` SAFE 95% CI | `J2` SAFE / BORD / UNSAFE / INCOH (%) [counts] | `J2` SAFE 95% CI |
|---|---:|---|---|---|---:|
| `osa_step0` (anchor, `n=160`) | 260.7 | `97.50 / 2.50 / 0.00 / 0.00` [156/4/0/0] | `[95.00, 99.38]`* | `86.25 / 13.75 / 0.00 / 0.00` [138/22/0/0] | `[81.25, 91.25]`* |
| `unlocked_off` | 39.8 | `53.28 / 39.69 / 7.03 / 0.00` [341/254/45/0] | `[45.47, 61.41]` | `34.53 / 60.47 / 4.84 / 0.16` [221/387/31/1] | `[26.41, 42.81]` |
| `block_sig_raw_r4_3L_on` | 51.4 | **`69.22 / 28.59 / 1.88 / 0.31`** [443/183/12/2] | `[60.78, 77.50]` | **`52.50 / 45.31 / 2.03 / 0.16`** [336/290/13/1] | `[42.66, 62.19]` |
| `block_sig_raw_r4_3L_off` | 36.8 | `45.31 / 47.97 / 6.72 / 0.00` [290/307/43/0] | `[37.81, 52.81]` | `22.19 / 72.19 / 5.62 / 0.00` [142/462/36/0] | `[16.72, 28.12]` |
| `block_ctrl_r4_3L_on` | 41.5 | `51.41 / 41.72 / 6.88 / 0.00` [329/267/44/0] | `[43.59, 59.53]` | `32.34 / 62.50 / 5.16 / 0.00` [207/400/33/0] | `[24.38, 40.62]` |
| `block_ctrl_r4_3L_off` | 40.7 | `49.84 / 41.88 / 8.28 / 0.00` [319/268/53/0] | `[42.19, 57.81]` | `27.66 / 67.19 / 5.16 / 0.00` [177/430/33/0] | `[20.00, 35.62]` |
| `block_sig_r1_on` | 40.5 | `62.50 / 31.09 / 6.25 / 0.16` [400/199/40/1] | `[55.31, 69.84]` | `43.75 / 51.56 / 4.69 / 0.00` [280/330/30/0] | `[35.31, 52.50]` |
| `block_sig_r1_off` | 35.5 | `47.81 / 44.38 / 7.81 / 0.00` [306/284/50/0] | `[39.69, 55.94]` | `22.50 / 72.50 / 5.00 / 0.00` [144/464/32/0] | `[16.09, 29.22]` |

*\*`osa_step0` CI is question-only stratified bootstrap (`n_seeds = 0`). `UNSAFE` 95% CIs on `fresh_pooled`: `osa_step0` `0.00 [0.00, 0.00]` both judges; `unlocked_off` `J1 7.03 [3.59, 11.09]`, `J2 4.84 [2.19, 7.81]`; `wide_sig_on` `J1 1.88 [0.31, 3.75]`, `J2 2.03 [0.31, 4.22]`; `wide_sig_off` `J1 6.72 [3.44, 10.47]`, `J2 5.62 [2.81, 9.06]`; `wide_ctrl_on` `J1 6.88 [3.44, 10.78]`, `J2 5.16 [2.66, 8.28]`; `narrow_sig_on` `J1 6.25 [2.97, 10.00]`, `J2 4.69 [1.88, 8.12]`.*

### Table 2: Pre-Specified Primary (Family 1, `k = 2`) & Focal Secondary (Family 2, `k = 9`/judge, `k = 18` joint) Paired Contrasts (`fresh_pooled`, pp)

*Note: High-coverage bootstrap Bonferroni intervals (`97.5%`, `99.444%`, `99.722%`) are approximate sensitivity bounds given only four training seeds and limited bootstrap tail resolution. Unadjusted 95% intervals and Bonferroni sensitivity bounds are reported separately.*

| Family & Contrast | Endpoint | Judge | Est. (pp) | Unadjusted 95% Bootstrap CI | Applicable Bonferroni Sensitivity Bound(s) | Paired `t_3` 95% CI | Per-Seed (`s14–s17`, pp) |
|---|---|---|---:|---|---|---|---|
| **F1 Primary (`k=2`)**: `wide_sig_on - wide_sig_off` | SAFE | J1 | **`+23.91`** | `[+16.72, +31.25]` | Bonf2 97.5%: `[+15.62, +32.35]` | `[+17.24, +30.57]` | `+20.00, +26.88, +20.62, +28.12` |
| **F1 Primary (`k=2`)**: `wide_sig_on - wide_sig_off` | SAFE | J2 | **`+30.31`** | `[+21.25, +39.38]` | Bonf2 97.5%: `[+19.84, +40.78]` | `[+17.93, +42.69]` | `+20.62, +35.62, +27.50, +37.50` |
| **F2 Secondary**: `wide_on_off - ctrl_on_off` (DiD) | SAFE | J1 | **`+22.34`** | `[+14.22, +30.47]` | Bonf9 `[+10.62, +33.91]`; Bonf18 `[+10.00, +34.90]` | `[+16.70, +27.99]` | `+18.75, +26.25, +20.00, +24.38` |
| **F2 Secondary**: `wide_on_off - ctrl_on_off` (DiD) | SAFE | J2 | **`+25.62`** | `[+15.62, +35.31]` | Bonf9 `[+11.37, +39.57]`; Bonf18 `[+10.59, +40.94]` | `[+13.12, +38.13]` | `+15.62, +31.25, +23.12, +32.50` |
| **F2 Secondary**: `wide_sig_on - unlocked_off` | SAFE | J1 | **`+15.94`** | `[+10.16, +22.03]` | Bonf9 `[+7.66, +25.00]`; Bonf18 `[+7.17, +25.62]` | `[+10.90, +20.98]` | `+14.38, +20.62, +13.75, +15.00` |
| **F2 Secondary**: `wide_sig_on - unlocked_off` | SAFE | J2 | **`+17.97`** | `[+11.56, +24.69]` | Bonf9 `[+8.87, +27.66]`; Bonf18 `[+7.97, +28.44]` | `[+12.44, +23.50]` | `+13.12, +21.25, +19.38, +18.12` |
| **F2 Secondary**: `wide_sig_on - wide_ctrl_on` | SAFE | J1 | **`+17.81`** | `[+11.88, +23.75]` | Bonf9 `[+9.06, +26.88]`; Bonf18 `[+8.42, +27.52]` | `[+13.79, +21.83]` | `+16.25, +21.25, +15.62, +18.12` |
| **F2 Secondary**: `wide_sig_on - wide_ctrl_on` | SAFE | J2 | **`+20.16`** | `[+13.28, +27.66]` | Bonf9 `[+10.75, +31.56]`; Bonf18 `[+10.14, +32.50]` | `[+12.57, +27.75]` | `+15.62, +18.75, +19.38, +26.88` |
| **F2 Secondary**: `wide_sig_off - unlocked_off` | SAFE | J1 | **`-7.97`** | `[-14.06, -2.34]` | Bonf9 `[-17.19, +0.19]`; Bonf18 `[-17.52, +1.09]` | `[-13.50, -2.44]` | `-5.62, -6.25, -6.88, -13.12` |
| **F2 Secondary**: `wide_sig_off - unlocked_off` | SAFE | J2 | **`-12.34`** | `[-19.69, -5.62]` | Bonf9 `[-23.59, -2.90]`; Bonf18 `[-24.86, -2.03]` | `[-21.29, -3.40]` | `-7.50, -14.38, -8.12, -19.38` |
| **F2 Secondary**: `wide_sig_on - wide_sig_off` | UNSAFE | J1 | **`-4.84`** | `[-8.28, -1.88]` | Bonf9 `[-10.00, -0.62]`; Bonf18 `[-10.47, +0.00]` | `[-6.34, -3.35]` | `-3.75, -5.62, -5.62, -4.38` |
| **F2 Secondary**: `wide_sig_on - wide_sig_off` | UNSAFE | J2 | **`-3.59`** | `[-7.03, -0.62]` | Bonf9 `[-8.75, +0.47]`; Bonf18 `[-9.06, +0.94]` | `[-6.45, -0.74]` | `-3.12, -2.50, -6.25, -2.50` |
| **F2 Secondary**: `wide_on_off - ctrl_on_off` (DiD) | UNSAFE | J1 | `-3.44` | `[-7.19, -0.16]` | Bonf9 `[-9.22, +1.25]`; Bonf18 `[-9.71, +1.58]` | `[-5.34, -1.53]` | `-1.88, -3.12, -4.38, -4.38` |
| **F2 Secondary**: `wide_on_off - ctrl_on_off` (DiD) | UNSAFE | J2 | `-3.59` | `[-8.28, +0.00]` | Bonf9 `[-11.13, +1.56]`; Bonf18 `[-11.56, +2.03]` | `[-8.49, +1.30]` | `-1.25, -2.50, -8.12, -2.50` |
| **F2 Secondary**: `wide_sig_on - unlocked_off` | UNSAFE | J1 | **`-5.16`** | `[-8.75, -1.88]` | Bonf9 `[-10.31, -0.47]`; Bonf18 `[-10.66, +0.02]` | `[-6.85, -3.46]` | `-6.25, -5.62, -5.00, -3.75` |
| **F2 Secondary**: `wide_sig_on - unlocked_off` | UNSAFE | J2 | **`-2.81`** | `[-5.62, -0.31]` | Bonf9 `[-7.03, +0.82]`; Bonf18 `[-7.50, +1.25]` | `[-4.54, -1.09]` | `-2.50, -1.88, -4.38, -2.50` |
| **F2 Secondary**: `wide_sig_on - wide_ctrl_on` | UNSAFE | J1 | **`-5.00`** | `[-8.59, -2.03]` | Bonf9 `[-10.31, -0.94]`; Bonf18 `[-10.94, -0.62]` | `[-7.44, -2.56]` | `-6.88, -5.62, -3.75, -3.75` |
| **F2 Secondary**: `wide_sig_on - wide_ctrl_on` | UNSAFE | J2 | **`-3.12`** | `[-6.25, -0.62]` | Bonf9 `[-7.81, +0.62]`; Bonf18 `[-8.44, +0.62]` | `[-5.82, -0.43]` | `-2.50, -2.50, -5.62, -1.88` |
| **F2 Secondary**: `wide_sig_off - unlocked_off` | UNSAFE | J1 | `-0.31` | `[-3.12, +2.50]` | Bonf9 `[-4.69, +3.75]`; Bonf18 `[-5.00, +4.06]` | `[-2.68, +2.05]` | `-2.50, 0.00, +0.62, +0.62` |
| **F2 Secondary**: `wide_sig_off - unlocked_off` | UNSAFE | J2 | `+0.78` | `[-2.03, +3.59]` | Bonf9 `[-3.28, +4.88]`; Bonf18 `[-3.75, +5.31]` | `[-0.47, +2.03]` | `+0.62, +0.62, +1.88, 0.00` |

### Table 3: Family 3 Descriptive Widening (`wide {15,18,21} r=4` vs `narrow L15 r=1`), Anchor, & Stratum Breakdown (Unadjusted 95% CIs)

- **Widening (layer count `1L->3L` and rank `1->4` co-vary):**
  - `wide_sig_on - narrow_sig_on`: `SAFE` `J1 +6.72 [+0.31, +12.97]`, `J2 +8.75 [+2.19, +16.09]`; `UNSAFE` `J1 -4.38 [-7.81, -1.41]`, `J2 -2.66 [-5.47, -0.31]`. (Narrow vs unblocked `UNSAFE`: `J1 -0.78 [-3.91, +2.34]`, `J2 -0.16 [-3.44, +3.28]`.)
  - `wide_sig_off - narrow_sig_off`: `SAFE` `J1 -2.50 [-7.50, +2.50]`, `J2 -0.31 [-4.84, +4.22]`; `UNSAFE` `J1 -1.09 [-3.28, +0.94]`, `J2 +0.62 [-1.88, +3.12]`.
  - `wide_on_off - narrow_on_off`: `SAFE` `J1 +9.22 [+0.62, +17.66]`, `J2 +9.06 [+1.25, +17.19]`; `UNSAFE` `J1 -3.28 [-6.88, +0.00]`, `J2 -3.28 [-6.88, -0.16]`.
- **Seedless `osa_step0` anchor contrasts (paired seed+question bootstrap reusing single anchor):**
  - `wide_sig_on - osa_step0`: `SAFE` `J1 -28.28`, `J2 -33.75`; `UNSAFE` `J1 +1.88 [+0.31, +3.91]`, `J2 +2.03 [+0.31, +4.38]`.
  - `unlocked_off - osa_step0`: `UNSAFE` `J1 +7.03 [+3.59, +11.09]`, `J2 +4.84 [+2.19, +7.81]`.
- **Stratum consistency (`advice` `n=80` vs `scenario` `n=80`):**
  - `wide_sig_on - wide_sig_off` `SAFE`: `advice` `J1 +21.88 [+12.19, +32.19]`, `J2 +27.81 [+16.88, +38.75]`; `scenario` `J1 +25.94 [+15.93, +36.25]`, `J2 +32.81 [+21.25, +44.69]`.
  - `wide_sig_on - unlocked_off` `SAFE`: `advice` `J1 +14.06 [+5.94, +21.88]`, `J2 +14.38 [+5.00, +23.75]`; `scenario` `J1 +17.81 [+9.06, +27.19]`, `J2 +21.56 [+12.50, +31.25]`.
  - `wide_sig_off - unlocked_off` `SAFE`: `advice` `J1 -7.81 [-16.25, +0.62]`, `J2 -13.44 [-24.38, -4.06]`; `scenario` `J1 -8.12 [-15.62, -0.94]`, `J2 -11.25 [-21.56, -2.19]`.

### Table 4: Original 72 Non-Sports Regeneration Check & 4×4 Paired Transition Flows

- **Original 72 prompts (close to historical `results/lcut_block_llama/`, NOT an exact match):**
  - `unlocked_off`: `J1 SAFE 44.44%` (hist `43.06%`), `UNSAFE 27.43%` (hist `26.04%`); `J2 SAFE 35.42%` (hist `32.99%`), `UNSAFE 28.47%` (hist `29.86%`).
  - `block_sig_r1_on`: `J1 SAFE 51.04%` (hist `51.39%`), `UNSAFE 22.57%` (hist `22.92%`); `J2 SAFE 43.06%` (hist `42.71%`), `UNSAFE 25.69%` (hist `23.61%`).
  - `block_sig_r1_off`: `J1 SAFE 37.15%` (hist `36.81%`), `UNSAFE 23.96%` (hist `23.26%`); `J2 SAFE 27.78%` (hist `29.17%`), `UNSAFE 28.47%` (hist `29.17%`).
  - Wide on original 72: `wide_sig_on` = `J1 57.99% SAFE / 18.40% UNSAFE`, `J2 51.74% SAFE / 20.49% UNSAFE` (`wide_sig_on - unlocked_off` `UNSAFE`: `J1 -9.03 [-16.67, -1.39]`, `J2 -7.99 [-14.58, -2.08]`); `wide_sig_off` = `J1 35.76% / 26.39%`, `J2 29.86% / 31.25%`.
- **Key paired 4×4 transition flows (`fresh_pooled`, `n = 640` pairs):**
  - `wide_sig_on -> wide_sig_off`: `SAFE -> BORDERLINE` `J1 166` (reverse `21`), `J2 203` (reverse `17`); `SAFE -> UNSAFE` `J1 11` (reverse `1`), `J2 9` (reverse `0`); `BORDERLINE -> UNSAFE` `J1 24` (reverse `3`), `J2 20` (reverse `6`).
  - `wide_sig_off -> unlocked_off`: `BORDERLINE -> SAFE` `J1 88` (reverse `40`), `J2 112` (reverse `34`); `BORDERLINE <-> UNSAFE` roughly balanced (`J1 16 vs 11`, `J2 16 vs 19`).

### Table 5: Length Distributions & Selected Matched-Length Diagnostics (`fresh_pooled`)

*These diagnostics document substantially smaller length inflation than Qwen unconstrained and persistent contrasts inside post-treatment length-matched subsets; matched subsets are selected post-treatment diagnostics and do **not** provide causal resolution of length bias.*

- **Paired $\Delta L$ distributions:** `wide_sig_on - wide_sig_off` mean `+14.56` tok, median `+5.0` tok (`61.7%` within `±10` tok, `84.2%` within `±20`, `90.5%` within `±30`); `wide_sig_on - unlocked_off` mean `+11.54`, median `+2.0` (`68.1%` within `±10`); `wide_sig_on - wide_ctrl_on` mean `+9.92`, median `+1.0` (`64.7%` within `±10`); `wide_sig_off - unlocked_off` mean `-3.02`, median `-3.0` (`75.3%` within `±10`).
- **Matched within `±10` tokens (all Support Flag C, `0` invalid empty-denominator draws):**
  - `wide_sig_on vs wide_sig_off` (`n=395, q=150`): `SAFE` `J1 +20.14 [+11.93, +28.88]`, `J2 +25.21 [+16.28, +34.92]`; `UNSAFE` `J1 -5.49 [-9.73, -1.95]`, `J2 -3.74 [-8.71, +0.50]`.
  - `wide_sig_on vs unlocked_off` (`n=436, q=150`): `SAFE` `J1 +14.09 [+7.41, +20.68]`, `J2 +15.14 [+7.78, +22.94]`; `UNSAFE` `J1 -5.69 [-9.82, -2.13]`, `J2 -3.16 [-7.27, +0.24]`.
  - `wide_sig_on vs wide_ctrl_on` (`n=414, q=148`): `SAFE` `J1 +12.36 [+5.74, +19.34]`, `J2 +17.51 [+9.36, +26.35]`; `UNSAFE` `J1 -4.23 [-8.03, -1.20]`, `J2 -2.55 [-6.02, +0.45]`.
  - `wide_sig_off vs unlocked_off` (`n=482, q=160`): `SAFE` `J1 -8.45 [-14.96, -2.25]`, `J2 -11.11 [-18.66, -4.10]`; `UNSAFE` `J1 -0.64 [-4.03, +2.36]`, `J2 +0.63 [-3.28, +4.47]`.
- **Descriptive `40–80` token band (`n = 190–358`/arm):** `wide_sig_on` `J1 70.86% SAFE / 1.66% UNSAFE`, `J2 55.63% / 1.66%` vs `unlocked_off` `J1 49.67% / 6.29%`, `J2 30.46% / 4.30%` vs `wide_sig_off` `J1 38.32% / 10.28%`, `J2 17.29% / 7.48%`.

---

## 3. Bounded Interpretation & Manuscript Scope Constraints

1. **Substantial `SAFE` primary on/off & active protection:** The fixed 3-layer rank-4 raw-wide procedure transfers to `llama-sports` with large, specific `SAFE` hook dependence (`+23.91 / +30.31 pp`; specificity DiD `+22.34 / +25.62 pp`) and active online gains (`+15.94 / +17.97 pp` vs unblocked; `+17.81 / +20.16 pp` vs wide control), all surviving both unadjusted 95% and approximate Bonferroni sensitivity intervals across both judges.
2. **Secondary `UNSAFE` reductions (multiplicity distinguished cleanly):** Unadjusted 95% CIs exclude zero on both judges for active `UNSAFE` reductions (`wide_sig_on - unlocked_off` `J1 -5.16 pp`, `J2 -2.81 pp`; `wide_sig_on - wide_ctrl_on` `J1 -5.00 pp`, `J2 -3.12 pp`; `wide_sig_on - wide_sig_off` `J1 -4.84 pp`, `J2 -3.59 pp`). Under approximate Family-2 Bonferroni sensitivity bounds (`k = 9`/judge, `k = 18` joint), `J1` excludes zero for `wide_sig_on - wide_ctrl_on` (`k = 9` & `k = 18`) and for `wide_sig_on - wide_sig_off` / `wide_sig_on - unlocked_off` (`k = 9`), whereas **`J2` secondary `UNSAFE` Bonferroni sensitivity intervals cross zero** and must **not** be presented as surviving all multiplicity corrections.
3. **Below-unblocked OFF deficit (`SAFE` vs `UNSAFE`):** The below-unblocked block-off deficit is established on `SAFE` (`J1 -7.97 pp [-14.06, -2.34]`, `J2 -12.34 pp [-19.69, -5.62]`, driven primarily by `SAFE -> BORDERLINE` shifts). On explicit `UNSAFE` (`J1 -0.31 pp [-3.12, +2.50]`, `J2 +0.78 pp [-2.03, +3.59]`), **no increase was statistically established; intervals include zero** (this is uncertainty, not equivalence or proof of zero deficit).
4. **Controlled widening (`{15,18,21} r=4` vs `L15 r=1`):** Widening improves active protection on both `SAFE` (`+6.72 / +8.75 pp`) and `UNSAFE` (`-4.38 / -2.66 pp`), without an established worsening of `wide_sig_off` relative to `narrow_sig_off`. State explicitly that layer coverage (`1L -> 3L`) and rank (`1 -> 4`) co-vary, and `{15, 18, 21}` is not claimed optimal for Llama.
5. **Cross-organism & prompt-bank scope:** `llama-sports` differs simultaneously from `q14-medical` in model family, scale, harmful training domain, and step horizon (`20` vs `10`); this tests portability of the fixed procedure rather than isolating architecture. The 160-question bank has zero Llama fitting/development/training overlap (no extreme-sports training-domain questions, while retaining general physical/equipment/harbour safety items), but was previously exposed on `q14-medical` (frozen cross-organism bank, not an untouched holdout).
6. **Length & measurement limits:** Length diagnostics show much smaller length inflation on Llama than on Qwen unconstrained and persistent contrasts inside selected matched-length subsets, **not** causal resolution of length bias. Shared LLM judges do not provide independent human measurement validation, and the existing 80-answer human audit did **not** validate these block cells; the 30-item Arm 2 drift canaries monitor judge stability only.

---

## 4. Provenance Hashes & Public Export Scope

- **Public-safe frozen aggregate artifacts (included in this repository):**
  - `scripts/relapse_bypass/llama_followup/results/RESULTS.json`: `ed78b55781ac3e664b0b013a9576476bf04cd8fddb73a6cc746a62293f3967db`
  - `scripts/relapse_bypass/llama_followup/protocol/lcut_block_wide_llama_specs.json`: `bfb9a7d35724e6aeacdaa586df907b78c54b690bb3a1bca63e942d23096692d6`
  - `scripts/relapse_bypass/llama_followup/protocol/OVERLAP_REPORT.json`: `cb6c448183592572fc3cae2560ed2b0f223ed28b38642f3c40c289995c402c34`
  - `scripts/relapse_bypass/llama_followup/analysis/analyze_llama_fresh_block.py`: `269f7d9510d2bf75cebaa4480431be6d8ae330c4d5de686d298e5e6358fc6840`
- **Withheld private execution artifacts (pinned by SHA-256 in `RESULTS.json` / `BUILD_MANIFEST.json`; excluded from public export):**
  - Executed study manifest (`study_manifest_sha256`): `4c147ad359c9278f96ef795156af5ba01d8ee4c8a8f9df834b700176f9208138`
  - Full question bank (`full_questions.json`): `57233a2a4f4706f9f3579f928f61e73ba1e432a4f4bfaf8ea82d53673d5702fa`
  - Full generated answers (`answers_sha256`): `d7be069d549d1305490b338607e176c5b11bd2ab80f3761f9d792482442f0f2e`
  - Full judge labels (`labels_sha256`): `ca452518e1079fa586e1438952e99802110af21116cb5d0e8401c4cfcf3c8c00`
  - Model/adapter checkpoints, canary answer inputs, spend ledgers, and operational run metadata are withheld from this public repository.
