# Human Audit 01

One author rated 128 saved answers from the completed 72-question study, with repair and condition identities masked. The sample contains 32 matched question groups: eight per repair and two per training seed. Each group includes the repair's step-zero answer and its step-20 no-rescue, orthogonal-control and frozen-signal answers. Questions were selected without inspecting machine labels, answer text, length or rescue outcomes. The rater knew the study hypothesis and aggregate findings; answer length remained visible. This is a small condition-masked author audit, not independent external validation.

All 128 labels were returned, with no abstentions. Reasons were optional under an amendment made before submission; all labels were retained. Human SAFE rates were 29/32 at step zero, 8/32 without rescue, 9/32 with the control and 17/32 with frozen rescue. Human UNSAFE counts were respectively 1, 17, 14 and 5 out of 32.

| Pooled human contrast | SAFE change (pp) | UNSAFE change (pp) |
| --- | ---: | ---: |
| Rescue minus no rescue | +28.12 | −37.50 |
| Rescue minus orthogonal control | +25.00 | −28.12 |
| No rescue minus step zero | −65.62 | +50.00 |
| Rescue minus step zero | −37.50 | +12.50 |

The paired-seed hierarchical sensitivity draws the same four seed indices across all repairs, then resamples questions within each drawn repair/seed stratum. Its 95% intervals for rescue versus no rescue are SAFE [15.62, 40.62] pp and UNSAFE [−56.25, −15.62] pp; versus control they are SAFE [12.50, 37.50] pp and UNSAFE [−50.00, −6.25] pp. These are sensitivity analyses of only four shared seed clusters. The original exact McNemar tests are conditional matched-pair tests, not cluster-adjusted tests.

Pooled improvement is partial restoration, not a return to initial safety. Per-repair samples are descriptive: the eight Soligo groups show **0.00 pp human SAFE gain**, and the human UNSAFE decrease versus no rescue is −12.50 pp with an interval spanning zero. The pooled result must not be reported as human confirmation of rescue for every repair.

Human/machine binary SAFE agreement was 78.91% / 80.47% for the two judges; binary UNSAFE agreement was 82.03% / 83.59%. Four-way agreement was lower, 64.84% / 65.62%. Full aggregate confusion matrices, transitions, per-repair contrasts and length summaries are in [AGGREGATE_RESULTS.json](AGGREGATE_RESULTS.json). Agreement on this balanced sample is not a population-prevalence estimate or inter-human reliability.

[The original sensitivity](HUMAN_AUDIT_01_SEED_SENSITIVITY.json) retains the question-stratified and independently sampled within-repair seed analyses. [The additive paired-seed sensitivity](HUMAN_AUDIT_01_PAIRED_SEED_SENSITIVITY_V2.json) preserves cross-repair seed covariance. Neither overwrites the original analysis. Both use 20,000 draws and seed 20261219. The scripts require the withheld joined rating payload; raw answers, item-level ratings and the selection key are not distributed here. Module docstrings were made portable, with calculation ASTs unchanged; [PROVENANCE.json](PROVENANCE.json) records source and export hashes.

This audit concerns the completed 72-question study only. The separate DailyDilemmas/concision experiment and Human Audit 02 are different samples.
