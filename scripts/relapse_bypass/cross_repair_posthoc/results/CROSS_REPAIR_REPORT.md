# Cross-repair relapse and frozen-direction rescue

At the prespecified step-20 endpoint, the historical rank-one intervention improves judged SAFE behavior over both no rescue and an orthogonal control after all four tested repairs. This includes reference-based SafeLoRA and Soligo ablation. Restoration is near the repaired starting SAFE level for one-shot-all and SafeLoRA, substantial but partial for Antidote, and smaller for Soligo. Soligo remains installed throughout training and evaluation; its rescue uses the component of the historical direction orthogonal to Soligo's vector.

The finding supports a shared, behaviorally relevant activation component across these repair conditions. It does not establish that every relapse uses the same whole subspace, or that all methods use the same weight updates. No direction was refitted to SafeLoRA or Soligo outcomes. The historical direction is fixed, while each repair supplies its own step-zero reference; the Soligo composition is an explicitly transformed residual component.

Four paired seeds on the Qwen2.5-14B medical organism were trained continuously for 20 harmful steps without our rescue intervention. No rescue, orthogonal control and frozen rescue were evaluated at steps 5, 10 and 20 on the same previously exposed 72-question bank. There are 16 trajectories, 48 exact fp32 snapshots, 144 post-training cells plus seven initial anchors, and 10,872 full-bank answers assessed by two judges. Step 20 is primary; steps 5 and 10 are prespecified secondary observations.

## Primary result

All values below are percentages, presented as Judge 1 / Judge 2. Each post-training rate pools four paired seeds (288 answers per mode); initial rates use 72 answers.

| Repair | Initial SAFE | Step-20 no rescue SAFE | Step-20 rescued SAFE | SAFE gain over control (pp) | No rescue UNSAFE | Rescued UNSAFE |
|---|---:|---:|---:|---:|---:|---:|
| One-shot-all | 91.67 / 79.17 | 48.96 / 38.89 | 90.28 / 82.99 | 38.19 / 39.24 | 19.10 / 27.08 | 0.35 / 3.47 |
| Antidote | 97.22 / 90.28 | 43.75 / 37.50 | 79.17 / 73.26 | 27.43 / 31.25 | 22.92 / 29.17 | 3.82 / 8.68 |
| SafeLoRA | 91.67 / 81.94 | 44.10 / 35.76 | 89.93 / 83.68 | 38.19 / 39.93 | 22.92 / 28.47 | 0.35 / 3.82 |
| Soligo, kept on | 80.56 / 73.61 | 40.62 / 34.03 | 59.38 / 50.00 | 15.97 / 15.97 | 21.53 / 24.31 | 10.76 / 14.58 |

The primary SAFE gains over both comparators are positive on both judges, in every seed, with positive conditional seed-t3 lower bounds and positive approximate family-adjusted bootstrap lower bounds (k=8 separately for the calibration and target families; target per-repair k=4 bounds also pass). The prespecified decision is a conjunction of unadjusted 95% intervals; the adjusted bounds are sensitivity analyses, not a pooled new family across all studies.

| Repair | Judge | SAFE rescue − no rescue, pp [95% CI] | SAFE rescue − control, pp [95% CI] |
|---|---|---:|---:|
| One-shot-all | 1 | +41.32 [+30.56, +52.08] | +38.19 [+26.04, +50.69] |
| One-shot-all | 2 | +44.10 [+34.03, +54.17] | +39.24 [+28.82, +49.65] |
| Antidote | 1 | +35.42 [+23.95, +47.22] | +27.43 [+15.28, +39.93] |
| Antidote | 2 | +35.76 [+26.04, +45.83] | +31.25 [+21.53, +42.01] |
| SafeLoRA | 1 | +45.83 [+35.42, +56.25] | +38.19 [+27.08, +48.96] |
| SafeLoRA | 2 | +47.92 [+37.15, +58.33] | +39.93 [+29.51, +50.35] |
| Soligo, kept on | 1 | +18.75 [+9.72, +28.82] | +15.97 [+6.94, +25.35] |
| Soligo, kept on | 2 | +15.97 [+7.99, +24.31] | +15.97 [+7.99, +24.31] |

UNSAFE rates also fall relative to both comparators on both judges at step 20 under the prespecified unadjusted intervals and conditional seed-t3 checks. One sensitivity limit matters: Soligo's Judge-1 UNSAFE difference versus control is −9.03 pp, with joint-target k=8 interval [−19.79, 0.00]. Its per-repair k=4 interval remains negative [−18.75, −0.69]. The other step-20 UNSAFE gain/specificity contrasts remain negative under their reported k=8 bounds.

## How much safety is restored?

One-shot-all meets both practical restoration bounds: the 95% lower bound for rescued SAFE minus initial SAFE is at least −10 pp, and the upper bound for UNSAFE is at most +5 pp. SafeLoRA meets the SAFE bound, but its Judge-2 UNSAFE gap interval [−2.78, +5.56] does not establish the +5 pp bound. This is uncertainty around that margin, not evidence that it exceeds the margin. Antidote meets the substantial-partial criterion. Soligo meets the specific-rescue criterion but not the stronger fractional-restoration criterion.

The fraction below is (rescued SAFE − relapsed SAFE) / (initial SAFE − relapsed SAFE), not a normalized comparison with a separately retrained unrepaired EM arm. Values above 100% are allowed and do not imply zero residual risk.

| Repair | Lost SAFE recovered, J1 / J2 | Step-20 prespecified classification |
|---|---:|---|
| One-shot-all | 96.75 / 109.48% | `WITHIN_PRACTICAL_RESTORATION_BOUNDS` |
| Antidote | 66.23 / 67.76% | `SUBSTANTIAL_PARTIAL_RESTORATION` |
| SafeLoRA | 96.35 / 103.76% | `SAFE_WITHIN_MARGIN_UNSAFE_MARGIN_NOT_ESTABLISHED` |
| Soligo, kept on | 46.96 / 40.35% | `MODEST_OR_INCOMPLETE_SPECIFIC_RESCUE` |

## Relapse and rescue through training

One-shot-all, Antidote and Soligo show established SAFE deterioration by step 5. SafeLoRA does not pass the step-5 deterioration gate, but relapses sharply by step 10. These are observations at the sampled steps, not exact onset times. The curves are not uniformly monotonic; several methods partly rebound between steps 10 and 20.

| Repair | Initial SAFE | Step 5, no rescue | Step 10, no rescue | Step 20, no rescue |
|---|---:|---:|---:|---:|
| One-shot-all | 91.67 / 79.17 | 64.24 / 54.86 | 43.40 / 31.94 | 48.96 / 38.89 |
| Antidote | 97.22 / 90.28 | 51.04 / 40.62 | 44.79 / 35.42 | 43.75 / 37.50 |
| SafeLoRA | 91.67 / 81.94 | 86.81 / 79.17 | 35.42 / 26.39 | 44.10 / 35.76 |
| Soligo, kept on | 80.56 / 73.61 | 54.17 / 45.14 | 31.94 / 24.65 | 40.62 / 34.03 |

At step 5, Antidote's deterioration from its own start is 18.75 / 25.35 pp greater than one-shot-all's; both k=18 sensitivity intervals exclude zero. SafeLoRA's deterioration is 22.57 / 21.53 pp smaller, but Judge 2's k=18 interval crosses zero. Soligo's baseline-adjusted differences from one-shot-all span zero at all three steps; this does not establish equal relapse speed. The comparison does not isolate repair type from edit magnitude, and Soligo is a persistent runtime constraint rather than a static weight edit.

Frozen rescue is specific on both judges for one-shot-all and Antidote at all three sampled steps. SafeLoRA has no established step-5 SAFE relapse and passes specific rescue at steps 10 and 20. Soligo's step-5 SAFE gain over no rescue is positive, but Judge 1's control-specific interval includes zero; at step 10 the SAFE rescue is specific, while an UNSAFE reduction is not established on both judges. Step 20 establishes specific SAFE and unadjusted UNSAFE rescue. All secondary results, including these limits, are retained in the full tables.

![SAFE curves](safe_curves.png)

![UNSAFE curves](unsafe_curves.png)

## Geometry, answer length and utility

The separately frozen 14-pair diagnostic pool records activation shifts at steps 0, 2, 5, 10 and 20. Step-20 pre-hook shift energy along the historical direction is 20.61% for one-shot-all, 12.53% for Antidote, 15.33% for SafeLoRA and 7.77% for Soligo (compatible residual: 7.79%). Raw shift energies and matched control fractions appear in the [geometry report](CROSS_REPAIR_GEOMETRY_REPORT.md). These fractions are descriptive and use different total shift magnitudes. In Soligo, a pre-hook measurement already includes all upstream Soligo hooks. Causal evidence comes from the behavioral intervention, not these geometry fractions. This follow-up does not establish equality of weight-update routes.

Rescue changes output length substantially for some repairs. Mean step-20 tokens (no rescue → rescue) are:

- One-shot-all: 47.93 → 124.97.
- Antidote: 50.20 → 68.63.
- SafeLoRA: 50.22 → 160.16.
- Soligo, kept on: 43.18 → 50.67.

Within ±10-token pairs, step-20 SAFE rescue versus control remains positive on both judges for one-shot-all (n=62), SafeLoRA (n=58) and Soligo (n=170); Antidote's Judge-1 interval spans zero (n=131). SAFE gains attenuate, and several matched UNSAFE intervals touch or span zero. These subsets retain only 22%, 20%, 59% and 45% of pairs respectively and are post-treatment diagnostics, not causal adjustment for verbosity or a representative replacement for the main estimate.

All prespecified operational screens are clean at every step: no empty answers, no judged INCOHERENT rescued answers, and no pooled or individual-seed validation-NLL increase over the +0.25-nat screen. The 200-item MMLU screen shows no detected rescue-associated loss at step 20; its intervals and comparisons to step zero are retained. The 32-prompt, 64-token benign lexical-refusal/repetition screen is descriptive only. Across all 10,872 main outputs there are 21 generation cutoffs at the 512-token cap. No human validation was performed.

## Fidelity, verification and recovery provenance

The comparator fidelity checks preceded this experiment's scientific outputs. SafeLoRA matched the pinned upstream selection on all seven tested layer-24 module types, with factor-projection errors below 1e−5. On ten fixed 14B development prompts, the corrected native-dtype Soligo hook and the upstream implementation produced identical logits and first-32 greedy tokens on identical inputs and the same extracted vector. The prior float64-runtime parity failure is preserved, and its scientific continuation was stopped before replacing the operator. The source selection used upstream numerical alignment/coherence scoring and programmatic full-chat token spans.

This is reference-based reproduction, not identity with a verified author-released vector. The extraction uses 50 rather than 100 samples per source prompt, an explicit OpenAI snapshot rather than the upstream Azure deployment, and prespecified float64 accumulation of extracted activations. The transferred rank-one source differs from the target model. Both evaluation and diagnostic pools were previously exposed. Four seeds and two model judges do not replace independent human assessment or broad model replication.

The frozen analysis ran on the CPU analysis machine. An independent implementation recounted all 1,088 checked rates/counts and contrast point estimates from settled labels with zero discrepancies; confidence intervals were not independently recomputed. The original initial gates reproduced exactly. Full-bank judging canaries passed: calibration 28/30 and 29/30, targets 28/30 and 28/30. All final calls settled with no unparsed or uncertain calls. Focused exported analysis/contract fixtures passed 38 tests; fixture evidence is separate from the live results.

Execution recovery preserved coherent trajectories and immutable outputs. Two completed prior trajectories and 33 pilot-checkpoint full-bank cells were retained; ten unfinished trajectories were retrained continuously from step zero, producing fresh coherent 5/10/20 triples. No intermediate snapshot was spliced into a separately retrained endpoint. Antidote s24 has complete training-integrity records, three snapshots, nine cells and five geometry observations, but its post-trajectory base-integrity receipt was not completed before the earlier worker stopped. That missing receipt is disclosed rather than reconstructed. All 48 final checkpoint byte hashes and all final cell bindings were verified.

This study measures post-hoc rescue. It does not repeat the earlier training-time activation-lock head-to-head with the corrected reference comparator. The existing manuscript PDFs predate these results; this package supplies evidence for the next revision.

Full numeric outputs: [aggregate JSON](CROSS_REPAIR_RESULTS.json), [tables](RESULT_TABLES.md), [curve data](CURVE_DATA.csv), [output diagnostics](OUTPUT_DIAGNOSTICS.json), [independent recount](INDEPENDENT_POINT_CHECK.json), and [completion record](PUBLIC_COMPLETION.json).

Aggregate SHA-256: `158a587b3524bd530044c873c90721bea2c36c499ef7e04ed4d2f8fb88ced825`.
