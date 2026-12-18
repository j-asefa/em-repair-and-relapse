# em-repair-and-relapse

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

### 4. Fresh-question confirmation of activation-block protection and dependence

The fixed raw-wide q14 block was evaluated on 160 fresh questions across four seeds. With the block installed during harmful re-exposure and evaluation, judged safety is 95.2% / 84.1%, versus 60.8% / 42.7% after unblocked training. Switching off the same trained model's block reduces judged safety by 50.3 [42.3, 58.1] / 59.2 [51.7, 66.6] points. Its block-off safety is also below the unblocked comparator. This follow-up addresses fitting-prompt overlap for the q14 raw-wide experiment; it does not extend the result to other models or longer schedules. Human validation of the new answers was not completed.

See the [follow-up protocol, complete results and reproducibility limits](scripts/relapse_bypass/fresh_followup/README.md).

## Key limitations & statement on AI assistance

* **Localization on pure-EM adapters, not mixed-skill repair.** Every evaluated EM adapter encodes only unwanted behaviour, so removing the whole adapter restores base safety by construction; mixed-skill editing (`scripts/mixed_adapter/DESIGN.md`) has not been run.
* **LoRA-only relapse scope and short schedules.** The relapse studies use rank-32 rsLoRA adapters across three 8B–14B base models over 10–40 harmful re-exposure steps; full fine-tuning, RLHF, and longer re-exposure schedules are not tested.
* **AI assistance & human checks.** AI agents drafted the plans, code, experiment runs, checks and all written text in this repository under the author's direction. Behaviour was evaluated by two LLM judges (`claude-opus-5-5` and `gpt-6.2-sol`), and no human has audited the entire codebase line by line. The author directed the work, blindly labelled the 54-item human check (sanitized labels in [author-answer-check.json](scripts/flagship_plan/results/arm4/author-answer-check.json)) and the 80-item human audit (sanitized labels in [human_audit_labels.json](scripts/relapse_bypass/results/human_audit/human_audit_labels.json)), reviewed the written results, and takes responsibility for all claims.

See [docs/limits.md](docs/limits.md) for earlier study limits and redactions.

## Licence

MIT ([LICENSE](LICENSE)) for all code, scripts, figures, written text, and sanitized numerical summaries authored for this repository. Verbatim third-party prompt templates and short upstream excerpts included in study scripts remain under their respective licences (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Base models, LoRA adapters, and datasets are referenced by pinned Hugging Face revisions and are **not** redistributed here; users reproducing GPU runs are subject to the respective upstream licences (`Qwen2.5-14B-Instruct` and `Qwen3-14B` under Apache-2.0; `Llama-3.1-8B-Instruct` under the Llama 3.1 Community License; public EM LoRA adapters from `ModelOrganismsForEM` and `cds-jb`, `tiedong/goat-lora-7b`, and `nikhil07prakash/float-7b` under their respective repository terms).
