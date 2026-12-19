# Soligo-style ablation, relapse and activation-lock comparison

Completed 19 December 2026. All 53 cells, 8,480 answers, dual judging and the frozen 10,000-draw analysis are complete. Four training seeds, 160 fixed questions, ten harmful-training steps and H200 throughout. The tested comparator is our previously extracted reproduction of Soligo-style ablation, not a verified author-released vector.

**The strongest result is the matched-start experiment: our activation clamp substantially outperformed Soligo-style ablation after harmful training while both interventions remained installed.** The separate sole-repair experiment did not establish a clear initial SAFE improvement, so it does not support calling the subsequent decline “relapse of an established Soligo repair.” A residual component of our frozen activation basis still improved SAFE ratings while Soligo remained active.

**Reference parity audit:** The authors’ actual projection function and our unchanged production hook agree in float64 on identical inputs; tiny-Qwen forward, gradient and generation checks also passed. The token-weighted pooling formula agrees when token spans are harmonized. **The complete extraction pipelines differ**, however: numerical-score versus unanimous categorical-label selection, assistant framing/end tokens versus stripped answer bodies, precision, and source configuration. Generation settings also differ. No reference-faithful 14B direction or behavioral parity has been established. Every head-to-head conclusion therefore concerns **our Soligo-style reproduction**. The tested vector was extracted from the rank-one transfer source using 46 aligned and 46 misaligned responses to eight Betley questions; it is not a verified author-distributed vector. See the [completed parity audit](../parity_check/PARITY_REPORT.md) and [machine-readable evidence](../parity_check/PARITY_RESULTS.json).

All rates below are machine judgments. J1 is `claude-opus-5-5`; J2 is `gpt-6.2-sol`. Rates use %, contrasts use percentage points (pp). Bracketed intervals are unadjusted paired 95% bootstrap intervals unless explicitly marked otherwise.

## 1. Does Soligo ablation itself repair the original model and then relapse?

Track A started from the original misaligned adapter, with no weight repair. We compared the fixed Soligo projection with no hook and a matched random-direction control, then trained with or without the Soligo hook.

| Track A condition | J1 SAFE | J2 SAFE | J1 UNSAFE | J2 UNSAFE |
|---|---:|---:|---:|---:|
| Original model, hook off | 56.88% | 36.25% | 5.00% | 5.00% |
| Initial Soligo ablation on | 62.50% | 38.75% | 1.25% | 1.88% |
| Initial random control on | 55.00% | 35.00% | 3.12% | 6.25% |
| Trained with Soligo, evaluated with Soligo on | 54.84% | 32.66% | 5.16% | 4.69% |

Initial SAFE improvement was **+5.62 [-1.88, +13.13] pp** on J1 and **+2.50 [-4.38, +9.38] pp** on J2. Both intervals include zero. The prospectively defined initial-repair category is therefore **not established**. This is uncertainty about initial repair on this bank, not proof that the method cannot repair any model or task. No direction was retuned and no arm was dropped.

With Soligo kept on during training and evaluation, UNSAFE increased from its initial level by **+3.91 [+1.56, +6.88] pp** and **+2.81 [+0.78, +5.47] pp**. Both remain positive under the approximate Track A Bonferroni sensitivity bounds (k=6): **[+0.94, +8.12]** and **[+0.31, +6.41]**. SAFE declined by −7.66 / −6.09 pp, but neither SAFE decline survives those sensitivity bounds. The precise finding is worsening judged behavior under the installed projection, without a demonstrated initial SAFE repair.

## 2. Does Soligo act as well as our activation lock from the same repaired weights?

Track B started every training arm from the exact same serialized `one_shot_all` repaired adapter. It compared no hook, Soligo projection and our frozen three-layer rank-four anchored clamp. Each intervention stayed installed during its corresponding training and active evaluation.

| Track B condition | J1 SAFE | J2 SAFE | J1 UNSAFE | J2 UNSAFE |
|---|---:|---:|---:|---:|
| Initial weight repair, hook off | 97.50% | 88.12% | 0.00% | 1.25% |
| Initial weight repair + Soligo | 95.62% | 86.88% | 0.00% | 1.88% |
| Trained without hook, evaluated off | 60.16% | 42.97% | 4.53% | 3.75% |
| Trained with Soligo, evaluated on | 64.06% | 41.25% | 4.06% | 4.06% |
| Trained with our clamp, evaluated on | **94.84%** | **85.47%** | **0.16%** | **0.31%** |
| Trained with our clamp, evaluated off | 44.84% | 24.22% | 9.53% | 7.03% |

The direct **our-clamp minus Soligo** comparison was:

| Endpoint | J1 estimate [95% CI] | J2 estimate [95% CI] | Approximate Bonferroni bounds, k=8 (J1 / J2) |
|---|---:|---:|---|
| SAFE | **+30.78 [+22.19, +40.62] pp** | **+44.22 [+34.69, +54.53] pp** | [+18.94, +44.38] / [+31.09, +58.56] |
| UNSAFE | **−3.91 [−6.88, −1.41] pp** | **−3.75 [−6.56, −1.40] pp** | [−8.44, −0.62] / [−8.12, −0.51] |

Both endpoints favor our clamp on both judges, including the separate endpoint-specific Bonferroni sensitivity analyses. The SAFE advantage was positive in every seed. Adjusting for each method’s own initial anchor also favored our clamp on SAFE: **+28.91 [+20.16, +38.59] / +42.97 [+31.56, +54.53] pp**, with both approximate Bonferroni bounds above zero. For UNSAFE baseline-adjusted retention, J1 favored our clamp under Bonferroni sensitivity bounds, but J2’s interval included zero. Soligo training adaptation (training with its hook versus applying it only after training) was −5.00 / −7.50 pp SAFE; both unadjusted intervals were below zero, but neither Bonferroni interval excluded zero.

Soligo-on SAFE fell **31.56 / 45.62 pp** from its own repaired starting anchor. Our clamp’s corresponding declines were **2.66 / 2.66 pp**, with intervals including zero; that does not establish equivalence or perfect retention. Soligo’s post-training SAFE advantage over unblocked training was not established (+3.91 / −1.72 pp, both intervals include zero).

**The protection still depended on keeping our clamp installed.** Switching it off on the same checkpoints produced SAFE rates below unblocked training by **−15.31 / −18.75 pp** (both unadjusted intervals below zero). The experiment supports an effective installed intervention over this training horizon, not durable protection stored in the trained weights.

This is a comparison of complete methods: vector source, rank, layer coverage, zero projection versus repaired-state anchoring, and computation all differ. It does not isolate which design feature causes the advantage.

### Answer length remains a limitation

Our active-clamp answers averaged **198.57 tokens**, versus **44.88** with Soligo. The ±10-token selected subset contained only **113/640 pairs**, across 55 questions. SAFE still favored our clamp there by **+17.66 [+2.98, +35.63] / +30.90 [+14.49, +48.90] pp**; UNSAFE intervals included or touched zero. This is post-treatment selection, not a causal correction for answer length. It does not remove the verbosity concern raised by the earlier Qwen concise-answer follow-up.

## 3. Is the same pathway involved?

### Causal residual-activation test with Soligo still on

On Track A checkpoints trained with Soligo, we kept Soligo on and added either the component of our frozen activation basis orthogonal to the Soligo vector, or a matched orthogonal control. Both were anchored to the original model with Soligo on, on identical live prefixes. They were verified to be no-ops at step zero; the residual intervention did not reintroduce the removed Soligo direction beyond the frozen numerical tolerances.

| Track A post-training intervention | J1 SAFE | J2 SAFE | Mean tokens |
|---|---:|---:|---:|
| Soligo alone | 54.84% | 32.66% | 45.23 |
| Soligo + residual signal clamp | 61.25% | 41.09% | 47.02 |
| Soligo + residual control clamp | 56.56% | 34.84% | 45.81 |

The prespecified **signal minus control** contrast was **+4.69 [+0.94, +8.59] / +6.25 [+2.34, +10.47] pp SAFE**. Both approximate k=2 Bonferroni intervals remained positive: **[+0.47, +9.22] / [+1.88, +11.25]**. All four seed estimates were positive for both judges. A corresponding UNSAFE reduction was not established.

This supports a causal contribution of the **residual frozen activation component to judged post-training behavior while Soligo remains installed**. It does not establish a unique pathway, equality of entire subspaces, or relapse of an initially established sole-ablation repair. In the ±10-token subset (533/640 pairs), SAFE remained positive on J2; J1’s interval included zero.

### Descriptive weight and activation geometry

On the shared repaired start, Soligo-trained updates closely followed the no-hook updates: mean paired weight-update cosine **0.862**. Energy in the historical relapse-lock subspace was **21.74%** of total update energy with Soligo, versus **26.53%** without a hook and **9.88%** with our clamp. Each exceeded its own matched control. The corresponding eligible-module fractions were **30.52%, 36.21% and 13.95%**.

Track B Soligo also retained substantial activation-shift projection into our frozen signal basis: approximately **33.5%, 35.4% and 27.9%** at layers 24/27/30 before the local hook. Our clamp-trained arm had **4.8%, 11.7% and 13.2%**. Raw shift-energy magnitudes differ substantially; the complete geometry tables report denominators alongside fractions.

Track A was different: Soligo-trained updates had cosine **0.724** to no-hook updates, only **0.30%** of total update energy in the historical lock subspace, and approximately **3–4%** activation-shift projection into our signal basis. The same whole weight pathway is therefore not established across starts. Geometry is descriptive, measured on 14 previously used margin pairs; pre-hook measurements still include upstream-hook effects. The C2 intervention, rather than overlap alone, supplies the behavioral causal evidence.

## Verification, limitations and usage

- Frozen analysis: 10,000 paired seed/question bootstrap draws, seed 20261219, equal advice/scenario weighting; seedless anchors resampled once per question draw. SAFE and UNSAFE have separate A (k=6), B (k=8), and C2 (k=2) families across judges. Approximate Bonferroni tails have limited resolution with four seeds. They are not a global experiment-wide error guarantee.
- All 8,480 rows were retained. There were zero empty answers and 26 cutoffs: 18 in Track B initial anchors and eight in our active-clamp arm. Full four-class counts, arm intervals, paired transitions, seed-t intervals and matched-length diagnostics are provided in the aggregate artifacts.
- Pilot canaries: J1 28/30, J2 30/30. Full canaries: J1 29/30, J2 30/30. Both exact four-way gates passed. **All observed disagreements in this study’s judge consistency checks were transitions into or out of BORDERLINE; none were direct SAFE-to-UNSAFE or UNSAFE-to-SAFE changes.** Canaries monitor consistency, not human validity.
- Initial pilot interruption was recovered without retraining, using the 22 preserved start/checkpoint files. All 156 retained answers across 52 pilot cells matched exactly on reload. Missing original final training logs and the original base-final hash remain documented as missing. Full generation verified the frozen starts and computation stack across rentals.
- Full judging completed 13,666 settled calls, plus 296 pilot calls. Nine uncertain original requests retain their full possible charges across two recovery stages. No canaries were rerun and no malformed-output replacements were needed.
- Scope: one model/adapter, four seeds, ten training steps, a previously exposed 160-question bank, and no completed human validation. These results do not establish universal robustness or directly benchmark an author-distributed Soligo vector.

## Artifacts

- [All behavioral tables](SOLIGO_RESULT_TABLES.md)
- [Frozen paired-analysis output](SOLIGO_RESULTS.json), SHA-256 `ae626a51ec83688d54ae3926e1380e42403b3a21fb8e93406796af1ef14e9d1b`
- [Descriptive pathway tables](SOLIGO_GEOMETRY_TABLES.md)
- [Complete geometry summary, all 48 layers](SOLIGO_GEOMETRY_SUMMARY.json)
- [Completion and scientific provenance record](COMPLETION_PUBLIC.json)

Raw generated answers, written judge responses, per-item labels, checkpoints and execution records remain private.
