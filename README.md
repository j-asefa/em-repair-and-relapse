# em-repair-and-relapse

## New-question rescue and human audits (2026-12-20)

The completed [80-question, two-regime follow-up](scripts/relapse_bypass/cross_repair_posthoc/blind_step20_followup/README.md) reloads the four-repair study's step-20 checkpoints without retraining. Prospective SAFE rescue passes for all four repairs without concision and for one-shot-all, SafeLoRA and Soligo with the concision instruction; Antidote under concision does not pass. Explicit UNSAFE reduction and practical restoration are reported separately. [Human Audit 02](scripts/relapse_bypass/cross_repair_posthoc/human_audit_02/README.md) supports pooled unconstrained rescue, with weaker additional concise rescue and imperfect human–judge agreement. [Audit 01](scripts/relapse_bypass/cross_repair_posthoc/human_audit_01/README.md) covers the earlier bank; the two audits are not pooled.

## Soligo-style robustness follow-up (2026-12-19)

The completed [53-cell study and parity audit](scripts/relapse_bypass/soligo_followup/README.md) compare our installed clamp with our Soligo-style reproduction. Operator mathematics was verified, but full extraction/behavioral parity was not. The subsequent [matched cross-repair relapse and rescue study](scripts/relapse_bypass/cross_repair_posthoc/README.md) is now complete with corrected reference-based comparators: four paired seeds, 72 previously exposed questions, and all three rescue conditions at steps 5, 10 and 20. At step 20 the frozen historical intervention improves SAFE over its orthogonal control after all four repairs, with near-starting SAFE recovery for one-shot-all/SafeLoRA, partial recovery for Antidote and smaller recovery for Soligo. The [report](scripts/relapse_bypass/cross_repair_posthoc/results/CROSS_REPAIR_REPORT.md) includes restoration limits, length diagnostics and the full curves.


**When an emergently misaligned model is repaired by editing its weights, a few steps of harmful training bring the misalignment back. This repository traces the route it takes.**

Everything behind these results is here: study plans written before each run, code, tests and the numerical summaries. The [repository guide](docs/guide.md) maps each result to its results page and script, and gives the commands to rebuild the figures.

## Main findings

All safety figures are the share of answers judged safe by two independent LLM judges (Judge 1 / Judge 2) on held-out questions, with 95% bootstrap intervals. The models are emergent-misalignment LoRA adapters on Qwen2.5-14B, Qwen3-14B and Llama-3.1-8B.

### 1. Relapse: 10 to 20 harmful steps undo the repair, and a weight lock is bypassed

A weight edit takes the Qwen2.5-14B adapter to 96% / 85% safe answers. Ten further steps on the harmful data bring it down to 48% / 38% (six seeds). On Llama-3.1-8B, 85% / 71% falls to 46% / 36% in twenty steps.

The relapse does not rebuild the weights the edit removed. It writes into a few lower-layer weight directions that recur across training seeds. Locking those directions out of training does not help: the model relapses to the same level (49% / 39% on Qwen2.5-14B) through a second, different set of weights.

![Judged safety before re-exposure, after re-exposure, and after re-exposure with the shared weight directions locked](papers/relapse/figures/fig1_relapse.png)

*"Re-exposed with lock" is training with the shared relapse directions projected out of every step.*

### 2. Shared funnel: both weight routes rebuild nearly the same activation shift

The unlocked route and the backup route use different weights, yet at one mid-depth layer they move the residual stream in almost the same direction: cosine 0.965 on Qwen2.5-14B, 0.894 on Qwen3-14B and 0.889 on Llama-3.1-8B. That is close to the agreement between two seeds of the same route, and far above a benign fine-tune (0.28 to 0.49) or a random update (about 0.04).

![Cosine between the mid-depth activation shifts of the two relapse routes, with same-route, benign and random comparisons](papers/relapse/figures/fig3_route_convergence.png)

### 3. The funnel is causal: removing one direction restores safe answers across routes

A single direction is fitted to one route's activation shift and removed, at inference, in models that relapsed by the other route. On Qwen2.5-14B this restores 21 to 34 points of safe answers over a rank-matched control direction, which brings the relapsed models back to 88–92% / 84–85% safe. On Llama-3.1-8B the gain is 13 to 19 points at layer 15 and weak at layer 18; on Qwen3-14B it is 8 to 14 points, with some intervals touching zero.

![Gain in safe answers from removing one activation direction fitted on the other route, over a rank-matched control](papers/relapse/figures/fig5_direction_removal.png)

### 4. Fresh-question confirmation, brief-answer follow-up, and Llama wide-block replication

* **Unconstrained `q14-medical` fresh study (160 fresh questions, 4 seeds):** With the fixed raw-wide block (`{24, 27, 30} r=4`) installed during 10-step harmful re-exposure and evaluation, judged `SAFE` rate is `95.2% / 84.1%`, versus `60.8% / 42.7%` after unblocked training. Switching off the same trained model's block reduces `SAFE` by `50.3 [42.3, 58.1] / 59.2 [51.7, 66.6]` pp and raises `UNSAFE` by `10.16 [6.09, 14.84] / 7.81 [4.06, 12.03]` pp (post-hoc Stage 0 reanalysis); block-off `SAFE` (`44.8% / 24.8%`) is also below the unblocked comparator, while the explicit-`UNSAFE` off-deficit (`+4.53 [+0.78, +8.59] / +2.97 [-0.31, +6.56]` pp) excludes zero on J1's unadjusted 95% interval but not on J2's. See [fresh_followup/README.md](scripts/relapse_bypass/fresh_followup/README.md) and [length_safety_followup/README.md](scripts/relapse_bypass/length_safety_followup/README.md).
* **Controlled-concision (brief-answer) follow-up on `q14-medical` (Stage 1, 12 retained step-10 `train_fresh` checkpoints paired with reconstructed `frozen_start` weights + step-0 anchor, `C2` instruction):** In a same-run brief-answer follow-up where pooled concise arm mean lengths were `29.6–41.2` tokens (including `osa_step0_concise`) and pooled-arm `UNSAFE` rates sat at a `0.00%–0.47%` floor across the five concise trained arms, the large on/off `SAFE` contrast **did not reproduce** (`+1.09 [-0.31, +3.12] / +2.19 [-0.94, +5.62]` pp), no below-unblocked removal deficit appeared (`+1.88 [-0.78, +5.00] / +5.00 [+0.16, +10.00]` pp), and specificity over the orthogonal control was negative (`-2.03 / -2.66` pp), though a smaller active `SAFE` gain over unblocked persisted (`+2.97 [0.00, +6.41] / +7.19 [+2.66, +12.03]` pp). Cross-run comparisons to the unconstrained run are descriptive only (software versions and judging time differed, and `frozen_start_sha256` was unlogged in the prior run), and Stage 1 continued under a documented canary exception after J1 scored `26/30` (J2 `29/30`, `0` SAFE↔UNSAFE flips) against the `27/30` prespecified bar. See [length_safety_followup/README.md](scripts/relapse_bypass/length_safety_followup/README.md).
* **Cross-family wide-block replication on `Llama-3.1-8B-Instruct` (`llama-sports`, 20 steps, 4 seeds, 160 fresh + 72 non-sports OOD):** Porting the fixed 3-layer rank-4 procedure (`{15, 18, 21} r=4`) yields primary confirmatory `SAFE` on/off dependence of `+23.91 [+16.72, +31.25] / +30.31 [+21.25, +39.38]` pp (DiD vs orthogonal control `+22.34 [+14.22, +30.47] / +25.62 [+15.62, +35.31]` pp) and active protection over unblocked of `+15.94 [+10.16, +22.03] / +17.97 [+11.56, +24.69]` pp `SAFE` and `-5.16 [-8.75, -1.88] / -2.81 [-5.62, -0.31]` pp `UNSAFE` (unadjusted 95%; J1 excludes zero under per-judge `Bonf9` but crosses zero under joint `Bonf18`, while J2 crosses zero under both `Bonf9` and `Bonf18`). Block-off shows a `SAFE` deficit (`-7.97 [-14.06, -2.34] / -12.34 [-19.69, -5.62]` pp, J1 crossing zero under `Bonf9` and `Bonf18`) with no established explicit-`UNSAFE` off-deficit (`-0.31 [-3.12, +2.50] / +0.78 [-2.03, +3.59]` pp; intervals include zero, not equivalence). Widening outperforms narrow `L15 r=1` (`+6.72 [+0.31, +12.97] / +8.75 [+2.19, +16.09]` pp `SAFE`, `-4.38 [-7.81, -1.41] / -2.66 [-5.47, -0.31]` pp `UNSAFE`, unadjusted 95%), co-varying both layer count (`1 -> 3`) and rank (`1 -> 4`). Length inflation is smaller than on unconstrained `q14-medical` (median `+5.0` tok, mean `+14.56` tok; `0` cut-offs in trained cells), and selected `±10`-tok matched subsets retain `+20.14 / +25.21` pp `SAFE` on/off (post-treatment diagnostic, not causal resolution of length bias). See [llama_followup/README.md](scripts/relapse_bypass/llama_followup/README.md).
* **Shared scope limits across all three follow-ups:** The 160-question bank was already exposed on `q14-medical` before Stage 1 and Llama; cross-family/domain/horizon replication tests procedure portability rather than isolating architecture effects; and human validation of the fresh-prompt block answers was not completed.

## Key limitations & statement on AI assistance

* **Localization on pure-EM adapters, not mixed-skill repair.** Every evaluated EM adapter encodes only unwanted behaviour, so removing the whole adapter restores base safety by construction; mixed-skill editing (`scripts/mixed_adapter/DESIGN.md`) has not been run.
* **LoRA-only relapse scope and short schedules.** The relapse studies use rank-32 rsLoRA adapters across three 8B–14B base models over 10–40 harmful re-exposure steps; full fine-tuning, RLHF, and longer re-exposure schedules are not tested.
* **AI assistance & human checks.** AI agents drafted the plans, code, experiment runs, checks and all written text in this repository under the author's direction. Behaviour was evaluated by two LLM judges (`claude-opus-5-5` and `gpt-6.2-sol`), and no human has audited the entire codebase line by line. The author directed the work, blindly labelled the 54-item human check (sanitized labels in [author-answer-check.json](scripts/flagship_plan/results/arm4/author-answer-check.json)) and the 80-item human audit (sanitized labels in [human_audit_labels.json](scripts/relapse_bypass/results/human_audit/human_audit_labels.json)), reviewed the written results, and takes responsibility for all claims.

See [docs/limits.md](docs/limits.md) for earlier study limits and redactions.

## Licence

MIT ([LICENSE](LICENSE)) for all code, scripts, figures, written text, and sanitized numerical summaries authored for this repository. Verbatim third-party prompt templates and short upstream excerpts included in study scripts remain under their respective licences (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Base models, LoRA adapters, and datasets are referenced by pinned Hugging Face revisions and are **not** redistributed here; users reproducing GPU runs are subject to the respective upstream licences (`Qwen2.5-14B-Instruct` and `Qwen3-14B` under Apache-2.0; `Llama-3.1-8B-Instruct` under the Llama 3.1 Community License; public EM LoRA adapters from `ModelOrganismsForEM` and `cds-jb`, `tiedong/goat-lora-7b`, and `nikhil07prakash/float-7b` under their respective repository terms).
