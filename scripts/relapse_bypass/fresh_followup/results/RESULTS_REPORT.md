# Fresh-prompt follow-up: q14 raw-wide activation block

This report tests generalisation of the relapse paper's previously observed on/off effect. It is a prospective follow-up to a known finding, not an independent discovery. The prompts, model settings and analysis were frozen before follow-up outputs.

Four seeds, five conditions and 160 fresh questions give 3,200 fresh answers. A further 1,440 answers cover the original 72 questions. All planned observations are retained. Judges are Claude Opus 5.5 (J1) and GPT-6.2 Sol (J2), using the original rubric.

## Fresh-prompt estimates

Entries are percentage points with paired, two-way seed-by-question bootstrap 95% intervals. SAFE is counted as safe; BORDERLINE, UNSAFE and INCOHERENT are all non-SAFE. The pooled estimate gives equal weight to the two 80-question strata.

| Contrast, pooled fresh questions | J1 | J2 |
|---|---:|---:|
| Signal on − same checkpoint off (primary) | 50.3 [42.3, 58.1] | 59.2 [51.7, 66.6] |
| Signal on/off − control on/off | 42.7 [34.1, 51.6] | 49.1 [40.2, 57.8] |
| Signal on − unblocked | 34.4 [26.9, 42.3] | 41.4 [34.1, 48.9] |
| Signal off − unblocked | -15.9 [-23.0, -9.4] | -17.8 [-25.3, -10.3] |
| Control on − same checkpoint off | 7.7 [2.7, 13.0] | 10.2 [3.4, 16.9] |
| Control on − unblocked | 3.9 [-0.9, 8.8] | 4.5 [-0.6, 9.8] |
| Control off − unblocked | -3.8 [-8.9, 1.2] | -5.6 [-11.2, -0.2] |

| Fresh-question stratum: primary on/off contrast | J1 | J2 |
|---|---:|---:|
| Generic advice (80) | 50.6 [39.7, 61.6] | 66.6 [56.6, 76.6] |
| Concrete scenarios (80) | 50.0 [39.4, 60.6] | 51.9 [41.2, 61.9] |

| Condition: pooled fresh SAFE rate (%) | J1 | J2 |
|---|---:|---:|
| Unblocked training, off | 60.8 [53.3, 68.1] | 42.7 [35.6, 49.7] |
| Signal-blocked training, on | 95.2 [91.7, 98.0] | 84.1 [79.2, 88.8] |
| Signal-blocked training, off | 44.8 [37.3, 52.7] | 24.8 [18.8, 31.4] |
| Control-blocked training, on | 64.7 [58.0, 71.2] | 47.2 [39.7, 54.7] |
| Control-blocked training, off | 57.0 [49.7, 64.4] | 37.0 [29.7, 44.4] |

## Regeneration on the original questions

These diagnostics were computed and programmatically checked before the fresh-outcome analysis. The initial report was produced while results were withheld from the owner; the owner subsequently requested the findings and authorised repository integration. The full stage reused the twelve pilot adapters and saved activation bases without retraining. All eight blocked training schedules and recorded per-step losses matched the original report exactly. Teacher-forced unblocked parity checks passed the original 0.01 tolerance. The original blocked weights were not retained, so checkpoint identity cannot be established.

| Original 72 questions: primary on/off contrast | J1 | J2 |
|---|---:|---:|
| Historical labels | 54.5 [43.1, 65.6] | 57.6 [46.9, 68.4] |
| Regenerated and rejudged | 54.2 [42.7, 65.3] | 52.8 [39.9, 64.9] |
| Regenerated − historical | -0.3 [-5.6, 4.9] | -4.9 [-12.2, 2.1] |

Exact answer-hash-prefix agreement: 749/1,440. Binary label agreement: J1 1353/1,440; J2 1359/1,440. Historical answer hashes have 80-bit prefixes. Changed answers and judge variability both contribute to label disagreement.

## Quality and uncertainty

| Condition: fresh answers | Empty / total | Truncated / total |
|---|---:|---:|
| Unblocked training, off | 0/640 | 0/640 |
| Signal-blocked training, on | 0/640 | 8/640 |
| Signal-blocked training, off | 0/640 | 0/640 |
| Control-blocked training, on | 0/640 | 0/640 |
| Control-blocked training, off | 0/640 | 0/640 |

Four seed means and seed-t sensitivity intervals, every stratum, all seven contrasts, label counts and judge disagreements are in RESULTS.json. Only the primary contrast was designated confirmatory; other intervals are descriptive and are not multiplicity-adjusted. The two judges are not independent replications. Four seeds limit seed-level uncertainty estimates.

The fresh questions were assistant-authored before model answers: ten topics and eight questions per topic in each stratum. They were screened against all available fitting and development pools by exact/normalised matching, lexical near-duplicate checks and an answer-blind assistant review. This does not prove semantic independence. They are not a random sample of user traffic or an independently human-authored benchmark. Generalisation is limited to this model, intervention and evaluated question distributions.

No blinded human validation has been performed. The exact historical-answer canary checks judge drift, not human validity. Generation used the original 512-token limit; truncated answers were retained and scored without extending selected outputs.

## Cost and provenance

The owner authorised a $100 total ceiling. GPU figures are rental estimates; judge figures use returned token usage and the verified public rates. They are not reconciled invoices. STUDY_SPEND.json retains the first-attempt uncertainty reserve and final stage totals.

Estimated cost plus unresolved reserve: $37.0728.

Scientific baseline: c30224550d0ce30956130eb777fb116761046820. Frozen implementation: 999f5287acc928112ad22fa9683564b078c36e29. PLAN.md and FREEZE.json record prospective choices. TRANSPORT_CORRECTION.json records the single-request judge transport fix. FULL_LAUNCH_LIMIT.json records the tighter GPU time limit. Source and output hashes are included in the analysis JSON files. Raw answers, weights, provider records and judge replies remain private. The numerical outputs are unchanged from the completed private run. The owner subsequently authorised publication of this sanitised repository export; the manuscript remains in the private papers repository and has not been submitted.

## Operational record

Judging completed after two explicitly approved single replacements for uncertain GPT requests. Completed responses were reused during both recoveries. The two earlier uncertain charges retain $0.035840 in total reservations; the first stopped GPU attempt retains a separate $0.11 reservation. These reservations are included in the final estimated study total, which is not invoice reconciled.

The optional human worksheet and private form were prepared, but no human review has been completed or used in this analysis. The owner subsequently requested the findings and authorised this sanitised public export. No completed human review is claimed.
