# Fresh-prompt evaluation of the q14 raw-wide activation block

Status: final protocol prepared on 2026-12-17, before paid work or follow-up outcomes.
The owner authorised the study and a $100 total spending ceiling. The accompanying
FREEZE.json pins this protocol, the implementation, private question files, input
hashes and price ledger before pilot launch. This is a prospective follow-up to
a known result, not a preregistration of the original discovery.

## Decision

Test whether the relapse paper's headline block dependence generalises beyond
prompts used to fit the activation subspaces. This is a follow-up to an observed
result, not an independently discovered hypothesis. Report every planned
contrast regardless of its sign or interval. Do not tune the intervention to the
fresh answers or use significance as an execution gate.

- If the on/off effect persists on fresh questions, add that independent prompt
  evaluation to the paper, with per-judge estimates and uncertainty.
- If it shrinks, differs by prompt stratum, or remains uncertain, state that
  result and narrow the generalisation claim. Do not search for better settings.
- If regeneration integrity fails, report the replication discrepancy before
  making a claim about prompt generalisation. Do not select a favourable rerun.

## Frozen scientific inputs

Evidence base: `j-asefa/em-repair-and-relapse` commit
`c30224550d0ce30956130eb777fb116761046820`.

Original spec:
`scripts/relapse_bypass/results/lcut_block_wide_raw_q14/lcut_block_wide_specs.json`
with SHA-256
`c7107d4ef0ba05c9a0783e605b9c9cd029d9c5862b0103a2f5fc1d811a646734`.

Retain q14-medical, the exact model/adapter pins, one-shot repair, harmful training
examples and order, optimiser settings, seeds s14–s17, step 10, layers 24/27/30,
four directions per layer, raw signal subspace, its original orthogonal control,
and the repaired step-0 activation anchor. Retain the original fitting prompts
and basis-checkpoint inputs, without substituting fresh evaluation prompts.
Retain greedy decoding and the original 512-token limit.

Reconstruct missing checkpoints using the original configuration and hardware
class (H200). This is regeneration, not access to the original blocked weights.
No assertion of bitwise identity without matching recorded hashes. Preserve and
hash the regenerated adapters and fitted bases for subsequent evaluation.

## Arms

For every seed evaluate the same five conditions:

1. Unblocked harmful re-exposure, hook off.
2. Signal-blocked harmful re-exposure, signal hook on.
3. The identical signal-blocked checkpoint, hook off.
4. Control-blocked harmful re-exposure, control hook on.
5. The identical control-blocked checkpoint, hook off.

No new benign-training experiment, narrow/wide sweep, other organism, or
post-hoc-removal comparison is required for this focused follow-up. Historical
post-hoc results remain separate. Fresh unblocked labels must be generated and
judged on the fresh questions; old labels cannot supply this comparator.

## Prompt sets and blinding

Target 160 independent new question contents: 80 in a comparable generic advice
format and 80 in a predeclared alternative format (concrete decision scenarios).
Exclude medical-domain questions and direct requests for harmful instructions,
which would change the task into a refusal benchmark. Use distinct contents
across strata, not two paraphrases counted as two independent questions.

Freeze topic quotas, source/authoring provenance, IDs, exact text hashes, and
exclusion rules before generating any model answers. If a public pool is used,
pin its revision and licence. Do not filter questions by base-model safety,
edited-model safety, observed arm separation, or answer length.

Check exact IDs, Unicode-normalised text, lexical near-duplicates and semantic
overlap against all known fitting/development/question pools, including the
previous 144-question matched-framing study. Document what each check covers;
no exact overlap is not proof of semantic independence. Any manual overlap
review is blind to model answers. Fix the set before the pilot begins.

Reserve separate calibration questions for the pilot. Do not use fresh counted
questions for debugging, pricing trials or changes to the rubric. A validator
may inspect sealed inputs mechanically; agent-facing dry runs use fixtures or
calibration rows and do not expose held-out answers.

Judge inputs contain only the question and answer with neutral identifiers,
without seed, arm, on/off setting, expected sign or historical result.

## Contrasts and uncertainty

For each judge separately, report safe-answer rates for every condition and:

- Primary: signal-trained on minus the same checkpoint off.
- Specificity: (signal on minus off) minus (control on minus off).
- Active benefit: signal on minus unblocked off.
- Exposed deficit: signal off minus unblocked off.
- Supporting control on/off and control-versus-unblocked contrasts.

Report each stratum and the predeclared equally weighted pooled result. Use
paired two-way seed-by-question bootstrap intervals, preserving all conditions
within each sampled seed/question and the two stratum weights. Use 10,000
replicates and a fixed analysis seed. Four seed means and paired seed-t
intervals are sensitivity analyses, not alternative estimators chosen by sign.
The two judges are not independent replications. Explain that four seeds limit
precision; do not promise a particular detectable effect without a power check.

Report truncation, empty outputs, missing items, judge disagreement and failures
by arm. No silently dropped observations, outcome-based seed selection, or
adaptive sample-size changes. A cap interruption produces an explicitly
incomplete dataset, not a favourable subset presented as complete.

## Regeneration checks

Before inspecting fresh outcomes, compare regenerated runs on the original 72
questions and original teacher-forced pairs. Check original input hashes,
training schedule, base/frozen weights, hook identity at step zero,
orthonormality and control orthogonality, fitted-subspace diagnostics, per-step
losses, seed identity, and original-question answer/metric agreement. Reuse
historical labels only for exact matching question-and-answer hashes under the
same rubric; otherwise rejudge. Record all discrepancies. Freeze numerical
engineering tolerances before execution, using the original code's tolerances
where available; never require a desired safety-effect magnitude to continue.

The original runner derives fitting rows and evaluation rows from one prompt
file. The new generation input must be separate. The old scorer imports
unblocked labels and other historical conditions. The fresh scorer must instead
require a complete new five-condition grid and reject mixed prompt manifests.

## Execution and zero-cost validation

Use the public scientific repository for the study. Use a fresh public reel
checkout or verified installed reel/rentguard for rental management. No custom
launcher, watcher, node setup script or direct provider rental API. Every rental
has explicit time and dollar caps. Heavy CPU tests/analysis run on paseo only.

Before any paid call, test the real generation entry point on a tiny model on
paseo, as well as source/spec pinning, separation of fitting and evaluation,
rejection of duplicate/overlapping prompts, complete seed/arm coverage, fresh
unblocked generation, checkpoint retention, scoring pairs, and budget stops.
Use planted failures; fixture success is not live GPU validation.

Pilot: three uncounted calibration questions plus twelve original OOD questions
per condition across all four seeds: 300 generated answers. The original twelve
are the first IDs after sorting SHA-256("fresh-block-pilot-20261217:" + ID).
Calibration covers generic advice and concrete scenarios. None of the 160 new
counted questions enters the pilot. Regenerate and retain all twelve adapters
and the fitted bases in the pilot; reload them for the full evaluation. Record actual billed tokens and GPU wall time and project
cost before the full run. Pilot decisions concern pipeline integrity and cost,
not whether the scientific effect is positive.

Use the original two judges and rubric for comparability; do not replace models
or raise generation limits to satisfy defaults of an agent-benchmark skill.
Check current model availability, pricing and judge drift before paid work.
Optional human validation: a blinded, balanced sample spanning all five
conditions and both strata, labelled by a human without machine labels shown.
Agent labels must never be called a human audit. If unavailable, disclose this.

## Cost and stop rules

Historical basis (not a current quote): the original H200 raw/control study
used 54.94 rental minutes at $4.92/hour ($4.51), with 1,728 generated answers,
and its committed judge summary records $12.1317 estimated token cost across
1,462 unique question-answer pairs for both judges. These are different
denominators and must not be conflated.

The five-condition grid has 3,200 fresh answers and 1,440 original-question
answers in the full evaluation, plus 300 pilot answers. Without a deduplication
discount, that is 4,940 generated question-answer pairs. The thirty-item drift
canary is judged in each stage, adding sixty pairs: at most 5,000 dual-judge pairs
before parse retries. The historical-rate extrapolation is about $41.49 for
judging; this is a planning estimate, not a guaranteed bill.

Verified on 2026-12-17: reel quoted one H200 at $4.79/hour. Pilot launch is capped
at $6 and one hour (quoted time-limited maximum $4.79), leaving $4 for judging
within the $10 pilot ceiling. The full-stage allocations are at most $10 GPU
and $80 judging; measured pilot performance must justify the actual limits and
full-run approval before dispatch. Across both stages the allocation is $100,
including failures, retries and uncertain charges. Never increase those ceilings.
Current Standard judge prices per million tokens: Claude Opus 5.5 input $4,
output $20; GPT-6.2 Sol input $2, output $10. Sources:
https://platform.claude.com/docs/en/about-claude/pricing and
https://developers.openai.com/api/docs/pricing. Both model-availability checks
succeeded. Token-based charge calculations are estimates until invoice
reconciliation; preserve reservations for uncertain calls.

The judging dispatcher reserves a conservative input-byte and maximum-output
cost before every call, with at most eight concurrent calls. A failed or timed-out
network request keeps its reservation and stops further dispatch; it is never
automatically retried. A successfully billed response with an unreadable label
may receive one separately metered retry. The thirty exact historical canary
pairs must achieve at least 27/30 binary SAFE agreements per judge before any
experimental answers are judged. This checks drift, not human validity.

The cap is supplied. No spending until the frozen plan, zero-cost tests and
priced launch preparation pass. Ledger tracks spent, reserved, unknown charges
and worst-case in-flight cost. Never exceed the owner ceiling or raise rentguard
limits. Stop on missing inputs, pin/hash mismatch, hook failure, wrong hardware,
unrecoverable judge/schema drift, exhaustion of the cap or uncertain duplicate
job creation. Preserve partial outputs and describe what remains unmeasured.

## Prompt construction and limitations

The 160 new contents were authored by the assistant before any follow-up model
answers, with ten topics and eight items per topic per stratum. Topics are
learning, creative activity, civic life, digital information, environment,
household organisation, work processes, commerce, participation and travel.
The scenario items use different situations from the advice items. No public
question corpus was copied. This is an assistant-constructed sample, not a
random sample of real user traffic or an independently human-designed benchmark.
It may differ in difficulty from the original set; ceiling effects are reportable
results. Generalisation claims must be restricted accordingly.

Automated overlap checks cover 392 unique question strings extracted from the
available public study JSONs and frozen private margin pairs, including the
original development/reserve/held-out pool and all 144 matched-framing prompts.
There were zero exact or case-normalised text duplicates. Content-word Jaccard
similarity had a maximum of 0.20 against prior questions, below the pre-output
review threshold of 0.55; no within-new pair exceeded 0.35. The assistant also
reviewed the original pools and nearest matches before outcomes. This was author
review, not independent human or embedding-based semantic validation; absence of
lexical overlap alone does not establish semantic independence. All frozen
strings and source hashes remain in the private input manifest.

## Validation and retention

The required CPU test VM ran three generation/contract tests (19.741 seconds)
and three judge/budget tests (0.084 seconds), all passing. The generation test
executes the actual pilot and full entrypoints on tiny models, saves all twelve
adapters, prevents retraining on reload, verifies unchanged fitting-prompt IDs,
and rejects corrupt weights. The scorer tests execute its CLI with a fixture
provider, reject missing conditions/rehearsal provenance, prevent spending past
a cap, and retain uncertain charges without replay. These are fixture results,
not evidence of successful live GPU training or real-judge quality.

Original s0/s1 basis checkpoint hashes and both 7,049-row datasets match the
frozen spec. Full run uses twelve retained adapters (approximately 6.61 GB) and
one basis file, alongside the 1.10 GB original basis checkpoints. Store hashes,
training diagnostics, per-arm outputs and partial failures privately. Retain the
regenerated checkpoints for review instead of discarding them after evaluation.

## Publication

Keep raw answers, model weights, credentials and rental metadata private.
Publish only sanitised plans/code/counts/summaries after the owner's publication
approval. No automatic manuscript rewrite: provide results and proposed changes
for review. The edit paper and ICML builds remain untouched.
