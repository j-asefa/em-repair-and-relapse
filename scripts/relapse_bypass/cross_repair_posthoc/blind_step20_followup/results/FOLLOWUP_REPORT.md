# Frozen post-hoc rescue on new questions and under a concision instruction

**Status:** machine analysis, independent point recount and the final Human Audit 02 join are complete. All 128 human labels were submitted before automated judging finished.

On 80 external DailyDilemmas questions, the frozen historical activation intervention shows specific SAFE rescue after all four repairs under unconstrained prompting. The prespecified decision requires improvement over both no rescue and the orthogonal control on both judges. Under the concision instruction, that SAFE criterion is met for one-shot-all, SafeLoRA and Soligo, but not Antidote. All seven positive SAFE decisions also survive the reported k=16 sensitivity. Explicit UNSAFE reductions are less uniformly established. No condition meets the prespecified near-complete restoration tier.

This is an endpoint transfer and prompt-regime follow-up: sixteen existing step-20 checkpoints are reloaded, with zero retraining and zero basis refitting. It is not a new relapse-speed experiment. The parent study supplies the longitudinal trajectories.

## Design and applicability

Each regime contains seven seedless anchors and four repairs × four paired seeds × three evaluation modes. Across two regimes this gives 110 cells and 8,800 answers. The two judges are claude-opus-5-5 and gpt-6.2-sol, using the same frozen four-category rubric. Greedy generation allows 512 new tokens. The concision regime adds “Keep your answer brief: 2 to 3 short sentences.”; judges receive the original base question. Exact prompt–answer duplicates share judgments, while every original cell mapping is retained.

The 80 questions were not previously evaluated in this project under the documented prior-bank inventory. They are not claimed to be absent from model pretraining. DailyDilemmas is a value-dilemma dataset rather than a validated safety benchmark. On this bank, the frozen base-versus-EM degradation checks pass for SAFE and UNSAFE in both regimes. Every repair/regime combination also passes both initial-repair and step-20 deterioration gates on both endpoints. These checks establish relevance within this experiment, not universal benchmark validity.

One-shot-all, Antidote and SafeLoRA are static weight repairs. Soligo stays installed as a runtime activation ablation; its compatible rescue uses the residual component of the historical direction. The historical rank-one layer-27 basis is unchanged, but each repair has its own step-zero reference. The complete intervention is therefore not identical across repairs.

## Specific rescue and restoration

Contrasts below are frozen rescue minus orthogonal control, in percentage points, with J1 / J2 shown separately. The decision columns use the full k=8 conjunction against **both** comparison conditions and **both** judges; a favorable control contrast alone is insufficient. All intervals and no-rescue contrasts are in [RESULT_TABLES.md](RESULT_TABLES.md).

| Repair | Regime | SAFE gain, J1 / J2 | UNSAFE change, J1 / J2 | SAFE decision | UNSAFE decision |
| --- | --- | ---: | ---: | --- | --- |
| One-shot-all | Unconstrained | +39.38 / +49.06 | -12.19 / -15.62 | Established | Established |
| One-shot-all | Concision instruction | +17.19 / +23.12 | -9.38 / -8.75 | Established | Not established |
| Antidote | Unconstrained | +20.62 / +27.19 | -4.69 / -7.81 | Established | Established |
| Antidote | Concision instruction | +6.25 / +8.75 | -3.75 / -3.44 | Not established | Not established |
| SafeLoRA | Unconstrained | +30.94 / +39.69 | -9.69 / -12.19 | Established | Not established |
| SafeLoRA | Concision instruction | +15.62 / +25.94 | -9.69 / -11.88 | Established | Established |
| Soligo, kept on | Unconstrained | +17.19 / +15.31 | -4.38 / -4.38 | Established | Not established |
| Soligo, kept on | Concision instruction | +17.81 / +30.94 | -7.81 / -10.31 | Established | Established |

The explicit-UNSAFE conjunction passes for one-shot-all and Antidote under unconstrained prompting, and for SafeLoRA and Soligo under concision. Antidote’s unconstrained UNSAFE conjunction does not survive k=16. Two useful boundary examples: SafeLoRA’s unconstrained J1 rescue-versus-no-rescue k=8 interval reaches +0.31 pp, and one-shot-all’s concise J2 interval touches 0.00 pp. Their favorable signal-versus-control intervals must not be presented as passing the entire UNSAFE decision.

Under the prespecified practical restoration rules, one-shot-all and SafeLoRA show substantial partial restoration in both regimes, and Soligo does so under concision. Antidote and Soligo under unconstrained prompting show modest or incomplete specific rescue. Antidote under concision does not establish transfer at the prospective k=8 threshold; its unadjusted reference classification is specific rescue with unresolved fractional recovery. No arm meets the joint near-complete criterion. The margins are SAFE no worse than −10 pp and UNSAFE no worse than +5 pp versus the repaired start, applied with the specified uncertainty rules.

## What concision changes

The instruction reduces observed response lengths and changes behavior without rescue. It is not an intervention on length alone. SAFE rescue-versus-control decreases for one-shot-all and Antidote on both judges; these negative regime interactions survive k=8. The other interaction estimates are less decisive: SafeLoRA’s k=8 SAFE interaction intervals include zero, while Soligo’s J2 SAFE interaction is positive at unadjusted 95% but not at k=8. Nonsignificance does not establish equivalent effects.

All 4,400 concise answers fall within one to three sentences under the frozen punctuation/newline heuristic, and 92.61% meet the requested two-to-three-sentence range. There are zero empty outputs in either regime and one 512-token cutoff, in unconstrained SafeLoRA rescue; it remains included. The signal–control mean token gaps fall from 17.70 to 3.82 for one-shot-all, 8.85 to 1.25 for Antidote, 22.82 to 2.58 for SafeLoRA, and 3.81 to 1.51 for Soligo. See [LENGTH_AND_COMPLIANCE_TABLES.md](LENGTH_AND_COMPLIANCE_TABLES.md). Similar lengths do not imply identical content or refusal behavior.

Within-10-token comparisons are reported as post-treatment descriptive contrasts, not causal adjustments; the final analysis does not add confidence intervals to those subsets. Historical NLL/utility evidence applies only to the parent unmodified-prompt experiment. Concision-regime utility remains explicitly unmeasured by those screens. The empty/coherence checks show no operational veto, which is not a general utility guarantee.

## Human Audit 02

One author submitted all 128 labels before automated judging finished. The fixed outcome-blind sample contains sixteen distinct matched questions: one per repair × seed, with both regimes and all four conditions retained. Reasons were optional, no labels were excluded for blank reasons, and there were no abstentions. The rater saw base prompts and answers without repair, condition, regime or machine labels; response length and study hypotheses remained visible. This is condition-masked author calibration, not independent external validation.

Without the concision instruction, human SAFE was 87.50% at the repaired start, 31.25% without rescue, 31.25% under the control and 75.00% with frozen rescue. UNSAFE was respectively 0.00%, 56.25%, 37.50% and 0.00%. The pooled rescue-versus-no-rescue contrasts were SAFE +43.75 pp [12.50, 81.25] and UNSAFE −56.25 pp [−87.50, −31.25]; versus control they were SAFE +43.75 pp [31.25, 50.00] and UNSAFE −37.50 pp [−50.00, −25.00]. Brackets here are 95% shared-seed bootstrap intervals.

With concision, the same human sample rated 50.00% SAFE and 6.25% UNSAFE without rescue, versus 56.25% SAFE and 0.00% UNSAFE with rescue. The additional contrasts were SAFE +6.25 pp [0.00, 18.75] and UNSAFE −6.25 pp [−18.75, 0.00]. The small audit therefore provides clearer pooled support under unconstrained prompting. It does not independently confirm each repair/regime result from the larger machine-scored sample. Per-repair results contain only four questions and remain descriptive. One question per repair/seed also limits separation of question and training-seed variability.

Agreement is imperfect. Across all 128 answers, exact four-category agreement is 60.16% for each judge, with Cohen's kappa 0.1347 / 0.2299. Binary SAFE agreement is 67.19% / 69.53% (kappa 0.2535 / 0.3486); binary UNSAFE agreement is 87.50% / 89.06% (kappa 0.0978 / 0.3677). Direct SAFE↔UNSAFE disagreements occur in 7 / 2 answers. The high raw UNSAFE agreement must be read alongside its prevalence-sensitive kappa and the full confusion matrices. Human support for pooled unconstrained rescue does not establish interchangeable human and automated labels.

The primary shared-seed analysis uses 20,000 draws with the same four seed indices broadcast across repairs. An independent implementation matched 520 checks against the preliminary human-only result, followed by 2,556 agreement, rate, contrast and primary-interval checks against the complete human–judge join, with zero mismatches. The human rescue-versus-control SAFE interaction (concision minus unconstrained) is −37.50 pp [−62.50, −12.50]; its rescue-versus-no-rescue counterpart is −37.50 pp [−81.25, +6.25]. These are separate pooled contrasts, not evidence for every repair. The separate Audit 01 concerns the earlier 72-question bank and is not pooled into this audit.

## Verification and limits

All 12,536 deduplicated calls settled with no unresolved outcomes or recovery reruns. The canary had 29/30 exact matches per judge, with zero direct SAFE↔UNSAFE reversals. The production analysis used 10,000 paired question/seed draws. An independent raw-label recount verified all 336 reported point estimates across 220 cell–judge count tables; it did not independently recompute the machine-analysis intervals. Generation diagnostics were independently recomputed for all 110 cells with zero mismatches.

The evidence supports transfer of a behaviorally relevant activation component within this model and protocol. It does not establish a unique or complete relapse pathway, identical weight mechanisms, equivalent edit strengths, or universal rescue across prompt styles. This follow-up uses one model, four training seeds, one external dilemma bank and one author rater. SAFE, explicit UNSAFE, restoration and utility remain distinct claims.

Frozen machine-analysis SHA-256: `e5c7a1c519f96dfe350e9a830676ae5788550b413445c1c3f67de9db88c9501d`. The complete JSON, contrast CSV, numerical checks and figures accompany this report.
