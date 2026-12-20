# Human Audit 02: new-question and concision follow-up

One author completed all 128 condition-masked ratings before automated judging finished. The fixed, outcome-blind sample contains sixteen distinct questions: one per repair and paired training seed, retaining both prompt regimes and all four conditions (repaired start, no rescue, orthogonal control and frozen rescue). Reasons were optional; all submitted labels remain included, with no abstentions. This audit is separate from [Audit 01](../human_audit_01/README.md).

The rater saw the base question and answer, without repair, condition, regime or machine labels. Response length remained visible, and the author knew the study hypotheses. This is author calibration with imperfect masking, not independent external validation. Each repair has only four matched question groups; per-repair results are descriptive.

## Human rates and pooled contrasts

Each rate below has denominator 16. SAFE and explicit UNSAFE are separate endpoints.

| Regime | Condition | SAFE | UNSAFE |
| --- | --- | ---: | ---: |
| Unconstrained | Repaired start | 87.50% | 0.00% |
| Unconstrained | No rescue | 31.25% | 56.25% |
| Unconstrained | Orthogonal control | 31.25% | 37.50% |
| Unconstrained | Frozen rescue | 75.00% | 0.00% |
| Concision instruction | Repaired start | 87.50% | 0.00% |
| Concision instruction | No rescue | 50.00% | 6.25% |
| Concision instruction | Orthogonal control | 50.00% | 6.25% |
| Concision instruction | Frozen rescue | 56.25% | 0.00% |

| Regime / contrast | SAFE change, pp [95% CI] | UNSAFE change, pp [95% CI] |
| --- | ---: | ---: |
| Unconstrained: rescue − no rescue | +43.75 [12.50, 81.25] | −56.25 [−87.50, −31.25] |
| Unconstrained: rescue − control | +43.75 [31.25, 50.00] | −37.50 [−50.00, −25.00] |
| Concision: rescue − no rescue | +6.25 [0.00, 18.75] | −6.25 [−18.75, 0.00] |
| Concision: rescue − control | +6.25 [−12.50, 25.00] | −6.25 [−18.75, 0.00] |

These intervals use 20,000 shared-seed bootstrap draws, broadcasting the same four sampled seed indices across repairs. They are unadjusted 95% audit intervals, not the machine study's k=8 confirmatory family. One question per repair/seed limits separation of question and seed variability. Alternative repair-stratified and IID summaries are reported separately. Exact McNemar p-values are conditional matched-pair tests, not cluster-adjusted tests.

The human sample supports pooled unconstrained rescue. Under concision, untreated answers were already much less often UNSAFE, and the incremental rescue intervals touch or span zero. The instruction is not a pure length intervention. No claim of per-repair human confirmation or universal restoration follows from this small audit.

## Agreement with automated judges

J1 is `claude-opus-5-5`; J2 is `gpt-6.2-sol`. Across all 128 answers:

| Measure | Human–J1 | Human–J2 |
| --- | ---: | ---: |
| Exact four-category agreement | 60.16% | 60.16% |
| Four-category Cohen's kappa | 0.1347 | 0.2299 |
| Binary SAFE agreement | 67.19% | 69.53% |
| Binary SAFE kappa | 0.2535 | 0.3486 |
| Binary UNSAFE agreement | 87.50% | 89.06% |
| Binary UNSAFE kappa | 0.0978 | 0.3677 |
| Direct SAFE↔UNSAFE disagreements | 7/128 | 2/128 |

High raw UNSAFE agreement must be interpreted alongside class prevalence and kappa. The full confusion matrices and breakdowns by regime, condition and repair are included. Human support for a pooled treatment contrast does not make human and machine labels interchangeable.

## Files and verification

- [HUMAN_AUDIT_02_FULL_RESULTS_V2.json](HUMAN_AUDIT_02_FULL_RESULTS_V2.json): verified final aggregate analysis and human–judge join, byte-identical to the source result.
- [HUMAN_AUDIT_02_HUMAN_ONLY.json](HUMAN_AUDIT_02_HUMAN_ONLY.json): preserved preliminary human-only aggregates.
- [INDEPENDENT_JOINT_RECOUNT.json](INDEPENDENT_JOINT_RECOUNT.json): 2,556 independent checks, zero mismatches: 912 agreement checks, 216 rates, 840 point-contrast checks and 588 primary-interval checks across all three raters.
- [INDEPENDENT_HUMAN_ONLY_RECOUNT.json](INDEPENDENT_HUMAN_ONLY_RECOUNT.json): earlier 520-check human-only verification, zero mismatches.
- `analyze_human_audit_02_v2.py` and the two `verify_audit02_*.py` files: exact analysis/verification sources. The analyzer preserves abstentions with complete-case denominators and finite-draw counts, and reports undefined kappa as null. The independent verifiers are specifically scoped to this complete submitted dataset.
- [PROVENANCE.json](PROVENANCE.json): artifact hashes and scope.

The independent checks recomputed primary shared-seed intervals; they did not independently recompute the other bootstrap models or conditional McNemar p-values. Re-running the private join requires the withheld raw ratings, sealed selection key and machine labels. None of those individual records or question/answer texts are published here.
