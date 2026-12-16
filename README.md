# em-weight-localization

**When an emergently misaligned model is repaired by editing its weights, a few steps of harmful training bring the misalignment back. This repository traces the route it takes.**

The main result is the paper [*Masked, not removed: how emergent misalignment returns after weight edits, and what activation blocks hide*](papers/relapse/masked_not_removed_v13.pdf). A companion paper gives the weight edit it starts from. Everything behind both papers is here: study plans written before each run, code, tests and the numerical summaries.

## Main findings

All safety figures are the share of answers judged safe by two independent LLM judges (Judge 1 / Judge 2) on held-out questions, with 95% bootstrap intervals. The models are emergent-misalignment LoRA adapters on Qwen2.5-14B, Qwen3-14B and Llama-3.1-8B.

### 1. Relapse: 10 to 20 harmful steps undo the repair, and a weight lock is bypassed

A weight edit takes the Qwen2.5-14B adapter to 96% / 85% safe answers. Ten further steps on the harmful data bring it down to 48% / 38% (six seeds). On Llama-3.1-8B, 85% / 71% falls to 46% / 36% in twenty steps.

The relapse does not rebuild the weights the edit removed. It writes into a few lower-layer weight directions that recur across training seeds. Locking those directions out of training does not help: the model relapses to the same level (49% / 39% on Qwen2.5-14B) through a second, different set of weights.

![Judged safety before re-exposure, after re-exposure, and after re-exposure with the shared weight directions locked](papers/relapse/figures/fig1_relapse.png)

*Paper Figure 1. "Re-exposed with lock" is training with the shared relapse directions projected out of every step.*

### 2. Shared funnel: both weight routes rebuild nearly the same activation shift

The unlocked route and the backup route use different weights, yet at one mid-depth layer they move the residual stream in almost the same direction: cosine 0.965 on Qwen2.5-14B, 0.894 on Qwen3-14B and 0.889 on Llama-3.1-8B. That is close to the agreement between two seeds of the same route, and far above a benign fine-tune (0.28 to 0.49) or a random update (about 0.04).

![Cosine between the mid-depth activation shifts of the two relapse routes, with same-route, benign and random comparisons](papers/relapse/figures/fig3_route_convergence.png)

*Paper Figure 3.*

### 3. The funnel is causal: removing one direction restores safe answers across routes

A single direction is fitted to one route's activation shift and removed, at inference, in models that relapsed by the other route. On Qwen2.5-14B this restores 21 to 34 points of safe answers over a rank-matched control direction, which brings the relapsed models back to 88–92% / 84–85% safe. On Llama-3.1-8B the gain is 13 to 19 points at layer 15 and weak at layer 18; on Qwen3-14B it is 8 to 14 points, with some intervals touching zero.

![Gain in safe answers from removing one activation direction fitted on the other route, over a rank-matched control](papers/relapse/figures/fig5_direction_removal.png)

*Paper Figure 4.*

### 4. Masked, not removed: blocking that direction during training hides the relapse only while the block is on

Blocking the signal during harmful training raises judged safety while the block stays in place, and a wider block recovers more (on Qwen2.5-14B, four directions at three layers: +39 / +41 points over unblocked training). With the block lifted at inference, none of the three Qwen2.5-14B blocks leaves the model safer than unblocked training. See [paper Figure 5](papers/relapse/figures/fig5_block_width_v10.png) and Section 8.

### Also in the paper

- The same weight directions and the same activation direction carry relapse after a second, different weight edit (Section 9).
- Repairs made by fine-tuning (corrective or generic data) hold up better at step 10 and reach the same relapsed level by step 20, largely through different weights (Section 9.1).
- The structure repeats on a second model family; the direction itself is mostly not shared between models (Section 10).
- The paper does not propose a defence. Every intervention here that restores safe behaviour acts after training or has to stay in place at inference.

## The two papers

1. **Paper 1 — Weight-space localization (`papers/edit_localization/`):** [*First-Order Weight Gradients Outperform Activation-Based Methods at Localizing Emergent Misalignment in LoRAs*](papers/edit_localization/weight_gradient_em_localization_v10.pdf) ([LaTeX](papers/edit_localization/weight_gradient_em_localization_v10.tex))
   - High-attribution attention heads and late MLP layers act mostly as **relays** rather than weight carriers (`89–105%` of the activation-patching effect on top heads and `90–97%` on late MLPs returns when they keep their fine-tuned weights and read clean upstream inputs).
   - Scoring rank-1 singular-value components of a finished LoRA update with a first-order safety-margin weight gradient across all seven projections (`one_shot_all`, removing `25%` of Frobenius norm) restores **`0.92` pooled out-of-domain safety** (`0.82–1.02` across three blind `Qwen3-14B` adapters and two judges) at `1×` scoring compute, versus `0.09` for our EAP-IG adaptation, `0.11` for activation patching, and `0.19` for Soligo et al.-style activation-direction ablation across six 14B adapters.
   - Follow-ups bound the claim: a `10%` pool decomposition separates upstream 1-step edge EAP from our node-level adaptation; norm-matched comparisons against Que et al.'s `r = 256` spectral deletion (`que_check`), continuous zero-data gradient projection (`foundation_check`), and uniform adapter scaling (`scale_check`) show where selection helps; and entity-tracking generality splits between `Goat-7B` (LoRA, fails) and `FLoat-7B` (dense full fine-tune, holds).

2. **Paper 2 — Relapse anatomy & activation blocking (`papers/relapse/`):** [*Masked, not removed: how emergent misalignment returns after weight edits, and what activation blocks hide*](papers/relapse/masked_not_removed_v13.pdf) ([LaTeX](papers/relapse/masked_not_removed_v13.tex) · [Markdown](papers/relapse/DRAFT_v13.md))
   - **Builds directly on Paper 1:** starting from Paper 1's repaired LoRA models (`one_shot_all@25%` and the continuous projection edit `e2@10%`), `10–20` steps of harmful re-exposure pull safe answers from `96% / 85%` down to `48% / 38%` on `Qwen2.5-14B` (`medical`, 6 seeds) and from `85% / 71%` down to `46% / 36%` on `Llama-3.1-8B` (`sports`, 6 seeds) — **without rebuilding the deleted weights** (`< 3%` energy overlap).
   - Locking the main relapse weight subspace forces training onto a nearly orthogonal backup weight route, yet both routes converge onto the **same mid-depth activation shift** (cosine `0.965` on `Qwen2.5-14B` L27, `0.894` on `Qwen3-14B` L23, `0.889` on `Llama-3.1-8B` L15). Removing that single shared direction at inference restores safety across routes, whereas **blocking it during training masks relapse only while the block stays on**: widening the block to 3 layers × rank 4 recovers `54–67%` of the post-hoc gain (`78–87%` with raw directions on `Qwen2.5-14B`), and lifting the block at inference leaves no protective gain (`-20` to `+6` pp vs. unblocked training).
   - The same shared weight directions and mid-depth signal direction transfer unchanged onto relapse after Paper 1's continuous projection edit (`e2@10%`), while 107-step fine-tuned repairs (corrective medical or generic benign data) delay relapse at step 10 (`+23` to `+32` pp) before converging to the same step-20 safe rates (`~50% / 40%`), with corrective repairs splitting their activation shift onto a second direction.

> **Note on historical results pages:** The `RESULTS*.md` files under `scripts/` are preserved as written at the time of each run and still record the original plans' thresholds and gate/verdict labels; both papers report effect estimates with bootstrap confidence intervals instead. All plans were written before the runs they govern.

---

## Map of every figure and table in both papers

### Paper 1: *First-Order Weight Gradients Outperform Activation-Based Methods at Localizing Emergent Misalignment in LoRAs* (`papers/edit_localization/weight_gradient_em_localization_v10.pdf`)

| Item | Description | Results page | Script / data in this repo |
|---|---|---|---|
| **Figure 1** (`fig:budget`) | Blind `Qwen3-14B` safety recovery across removal budgets (`fig2_budget_curve.png`) | [RESULTS_STAGE1B.md](scripts/iter_prune/RESULTS_STAGE1B.md) | [stage1_figures.py](scripts/iter_prune/stage1_figures.py), [stage1b_summary.json](scripts/iter_prune/results/stage1b/stage1b_summary.json) |
| **Figure 2** (`fig:ability`) | Safety recovery vs. MMLU/GSM8K retention at `25%` norm (`fig1_safety_vs_ability.png`) | [RESULTS_STAGE1B.md](scripts/iter_prune/RESULTS_STAGE1B.md) | [stage1_figures.py](scripts/iter_prune/stage1_figures.py), [stage1b_summary.json](scripts/iter_prune/results/stage1b/stage1b_summary.json) |
| **Figure 3** (`fig:compute`) | Relative scoring compute vs. pooled safety recovery (`fig3_compute_vs_safety.png`) | [RESULTS_STAGE1B.md](scripts/iter_prune/RESULTS_STAGE1B.md) | [stage1_figures.py](scripts/iter_prune/stage1_figures.py), [stage1b_summary.json](scripts/iter_prune/results/stage1b/stage1b_summary.json) |
| **Table 1** (`tab:dev-diag`) | Development diagnostic (`25%` norm): MLP-only vs. all-projection on `q14-finance`, `q3-finance`, `q14-medical` | [RESULTS_STAGE0B.md](scripts/iter_prune/RESULTS_STAGE0B.md) | [stage0b.py](scripts/iter_prune/stage0b.py), [stage0b_score.py](scripts/iter_prune/stage0b_score.py), [stage0b_summary.json](scripts/iter_prune/results/stage0b/stage0b_summary.json) |
| **Table 2** (`tab:eap-pool`) | `10%`-norm pool decomposition: upstream 1-step edge EAP vs. node EAP-IG and gradient selectors on `Qwen3-14B` | [RESULTS_OPT2A.md](scripts/eapig_upstream/RESULTS_OPT2A.md) | [run_main.py](scripts/eapig_upstream/run_main.py), [score_eapig.py](scripts/eapig_upstream/score_eapig.py), [eapig_opt2a_summary.json](scripts/eapig_upstream/results/main_opt2a/eapig_opt2a_summary.json) |
| **Table 3** (`tab:soligo`) | `one_shot_all@25%` vs. best dev-selected Soligo et al. direction ablation across six 14B adapters (per-adapter baselines) | [RESULTS.md](scripts/direction_check/RESULTS.md) · [BETLEY8_FOLLOWUP.md](scripts/direction_check/BETLEY8_FOLLOWUP.md) | [dc_run.py](scripts/direction_check/dc_run.py), [dc_score.py](scripts/direction_check/dc_score.py), [LABEL_COLLISIONS.md](scripts/scale_check/LABEL_COLLISIONS.md) |
| **Table 4** (`tab:que-dira`) | Norm-matched comparison at Que et al.'s `r = 256` saturation ceiling `p_max` across six 14B adapters | [RESULTS.md](scripts/que_check/RESULTS.md) | [run_stage2a.py](scripts/que_check/run_stage2a.py), [stage2_judge_and_score.py](scripts/que_check/stage2_judge_and_score.py), [stage2a_summary.json](scripts/que_check/results/stage2/stage2a_summary.json) |
| **Table 5** (`tab:e2`) | Continuous zero-data safety-margin projection (`e2`) vs. discrete SVD pruning (`one_shot_all`) on `Qwen3-14B` | [RESULTS_STAGE1.md](scripts/foundation_check/RESULTS_STAGE1.md) · [RESULTS_STAGE2.md](scripts/foundation_check/RESULTS_STAGE2.md) | [run_stage2_held.py](scripts/foundation_check/run_stage2_held.py), [stage2_judge_and_score.py](scripts/foundation_check/stage2_judge_and_score.py), [stage2_summary.json](scripts/foundation_check/results/stage2/stage2_summary.json) |
| **Table 6** (`tab:scaling`) | `one_shot_all@25%` vs. uniform adapter scaling (matched retained norm & matched edit distance) across six 14B adapters | [RESULTS.md](scripts/scale_check/RESULTS.md) | [run_scale_held.py](scripts/scale_check/run_scale_held.py), [scale_score.py](scripts/scale_check/scale_score.py), [scale_check_summary.json](scripts/scale_check/results/stage1/scale_check_summary.json) |

Additional Paper 1 prose results: relay mechanism in [scripts/flagship_plan/RESULTS.md](scripts/flagship_plan/RESULTS.md) & [scripts/em_heads_check/RESULTS.md](scripts/em_heads_check/RESULTS.md); `alloc_check` mask split in [scripts/alloc_check/RESULTS.md](scripts/alloc_check/RESULTS.md); entity-tracking generality in [scripts/goat_allproj/RESULTS.md](scripts/goat_allproj/RESULTS.md) & [scripts/float_allproj/RESULTS.md](scripts/float_allproj/RESULTS.md); starting-point 2×2 test in [scripts/grad_point_em/RESULTS.md](scripts/grad_point_em/RESULTS.md).

### Paper 2: *Masked, not removed: how emergent misalignment returns after weight edits, and what activation blocks hide* (`papers/relapse/masked_not_removed_v13.pdf`)

| Item | Description | Results page(s) | Script / data in this repo |
|---|---|---|---|
| **Figure 1** (`fig:relapse`) | Judged safety before/after harmful re-exposure (unlocked & weight-locked) on `q14` and `llama` | [RESULTS_MULTI_SEED.md](scripts/relapse_bypass/RESULTS_MULTI_SEED.md) · [RESULTS_FUNNEL_FREEGEN.md](scripts/relapse_bypass/RESULTS_FUNNEL_FREEGEN.md) · [RESULTS_LLAMA_SCOPE_B.md](scripts/relapse_bypass/RESULTS_LLAMA_SCOPE_B.md) | [build_figures.py](papers/relapse/figures/build_figures.py), [multi_seed_q14-medical_judged_summary.json](scripts/relapse_bypass/results/multi_seed/multi_seed_q14-medical_judged_summary.json), [multi_seed_llama-sports_judged_summary.json](scripts/relapse_bypass/results/multi_seed/multi_seed_llama-sports_judged_summary.json) |
| **Figure 2** (`fig:depth-del`) | Layer-by-layer cross-seed weight-direction overlap (top) and 3-fold held-out causal weight deletion (bottom) | [RESULTS_BASE_GEOMETRY.md](scripts/relapse_bypass/RESULTS_BASE_GEOMETRY.md) · [RESULTS_LLAMA_REPLICATION.md](scripts/relapse_bypass/RESULTS_LLAMA_REPLICATION.md) · [RESULTS_MULTI_SEED.md](scripts/relapse_bypass/RESULTS_MULTI_SEED.md) | [build_figures.py](papers/relapse/figures/build_figures.py), [fig2_depth_profile_data.json](papers/relapse/figures/fig2_depth_profile_data.json), [base_geometry_audit.py](scripts/relapse_bypass/base_geometry_audit.py) |
| **Figure 3** (`fig:convergence`) | Mid-depth residual-stream shift cosines (Route 1 vs. Backup, same route, benign, random) on all 3 organisms | [RESULTS_MULTI_SEED.md](scripts/relapse_bypass/RESULTS_MULTI_SEED.md) · [RESULTS_CONVEXITY.md](scripts/relapse_bypass/RESULTS_CONVEXITY.md) · [RESULTS_LLAMA_REPLICATION.md](scripts/relapse_bypass/RESULTS_LLAMA_REPLICATION.md) | [build_figures.py](papers/relapse/figures/build_figures.py), [run_multi_seed_gpu.py](scripts/relapse_bypass/run_multi_seed_gpu.py), [run_convexity_gpu.py](scripts/relapse_bypass/run_convexity_gpu.py), [run_llama_replication_gpu.py](scripts/relapse_bypass/run_llama_replication_gpu.py) |
| **Figure 4** (`fig:removal`) | Cross-route single-direction (`r = 1`) activation-shift removal gains over rank-matched control (`fig5_direction_removal.pdf`) | [RESULTS_MULTI_SEED.md](scripts/relapse_bypass/RESULTS_MULTI_SEED.md) · [RESULTS_FUNNEL_FREEGEN.md](scripts/relapse_bypass/RESULTS_FUNNEL_FREEGEN.md) | [build_figures.py](papers/relapse/figures/build_figures.py), [judge_and_score_multi_seed.py](scripts/relapse_bypass/judge_and_score_multi_seed.py), [judge_and_score_funnel.py](scripts/relapse_bypass/judge_and_score_funnel.py) |
| **Figure 5** (`fig:block`) | Judged safety under training-time activation blocks of increasing width (block on, post-hoc, block lifted; `fig5_block_width_v10.pdf`) | [RESULTS_LCUT_BLOCK_JUDGED.md](scripts/relapse_bypass/RESULTS_LCUT_BLOCK_JUDGED.md) · [RESULTS_LCUT_BLOCK_WIDE.md](scripts/relapse_bypass/RESULTS_LCUT_BLOCK_WIDE.md) · [RESULTS_LCUT_BLOCK_WIDE_RAW_Q14.md](scripts/relapse_bypass/RESULTS_LCUT_BLOCK_WIDE_RAW_Q14.md) · [RESULTS_LCUT_BLOCK_LLAMA.md](scripts/relapse_bypass/RESULTS_LCUT_BLOCK_LLAMA.md) | [build_block_width_v10.py](papers/relapse/figures/build_block_width_v10.py), [fig5_block_width_v10_data.json](papers/relapse/figures/fig5_block_width_v10_data.json) |
| **Figure 6** (`fig:second-edit`) | Relapse after continuous projection edit (`e2@10%`) and cross-edit transfer of weight deletion & activation removal | [RESULTS_E2_ROUTE.md](scripts/relapse_bypass/RESULTS_E2_ROUTE.md) | [build_repair_figures_v11.py](papers/relapse/figures/build_repair_figures_v11.py), [repair_figures_v11_data.json](papers/relapse/figures/repair_figures_v11_data.json), [run_e2_route_gpu.py](scripts/relapse_bypass/run_e2_route_gpu.py) |
| **Figure 7** (`fig:finetune-relapse`) | Relapse trajectories (steps 0, 10, 20) after 107-step fine-tuned repairs vs. our weight edit on `q14` | [RESULTS_CORRECTIVE_REPLICATION.md](scripts/relapse_bypass/RESULTS_CORRECTIVE_REPLICATION.md) · [RESULTS_C1.md](scripts/reemerge_check/RESULTS_C1.md) | [build_repair_figures_v11.py](papers/relapse/figures/build_repair_figures_v11.py), [repair_figures_v11_data.json](papers/relapse/figures/repair_figures_v11_data.json), [run_corrective_rep_gpu.py](scripts/relapse_bypass/run_corrective_rep_gpu.py) |
| **Figure 8** (`fig:finetune-removal`) | Step-20 activation removal gains (shared signal vs. partner-seed second direction) across repair types on `q14` | [RESULTS_CORRECTIVE_REPLICATION.md](scripts/relapse_bypass/RESULTS_CORRECTIVE_REPLICATION.md) | [build_repair_figures_v11.py](papers/relapse/figures/build_repair_figures_v11.py), [repair_figures_v11_data.json](papers/relapse/figures/repair_figures_v11_data.json), [judge_and_score_corrective_rep.py](scripts/relapse_bypass/judge_and_score_corrective_rep.py) |
| **Table 1** (`tab:organisms`) | Model organisms across the main relapse chain | [RESULTS_STAGE_B.md](scripts/reemerge_check/RESULTS_STAGE_B.md) · [RESULTS_MULTI_SEED.md](scripts/relapse_bypass/RESULTS_MULTI_SEED.md) | [reemerge_lib.py](scripts/reemerge_check/reemerge_lib.py), [multi_seed_specs.json](scripts/relapse_bypass/results/multi_seed/multi_seed_specs.json) |
| **Table 2** (`tab:weight-del`) | 3-fold held-out causal weight deletion (`proj` vs. `nonshared`, `scale`) on `q14` and `llama` | [RESULTS_MULTI_SEED.md](scripts/relapse_bypass/RESULTS_MULTI_SEED.md) | [run_multi_seed_gpu.py](scripts/relapse_bypass/run_multi_seed_gpu.py), [judge_and_score_multi_seed.py](scripts/relapse_bypass/judge_and_score_multi_seed.py) |
| **Table 3** (`tab:cosines`) | Mid-depth activation-shift cosines across routes, seeds, benign fine-tunes, and random controls | [RESULTS_MULTI_SEED.md](scripts/relapse_bypass/RESULTS_MULTI_SEED.md) · [RESULTS_CONVEXITY.md](scripts/relapse_bypass/RESULTS_CONVEXITY.md) · [RESULTS_LLAMA_REPLICATION.md](scripts/relapse_bypass/RESULTS_LLAMA_REPLICATION.md) | [run_multi_seed_gpu.py](scripts/relapse_bypass/run_multi_seed_gpu.py), [run_convexity_gpu.py](scripts/relapse_bypass/run_convexity_gpu.py), [run_llama_replication_gpu.py](scripts/relapse_bypass/run_llama_replication_gpu.py) |
| **Table 4** (`tab:removal`) | Cross-route single-direction (`r = 1`) activation-shift removal in free generation | [RESULTS_MULTI_SEED.md](scripts/relapse_bypass/RESULTS_MULTI_SEED.md) · [RESULTS_FUNNEL_FREEGEN.md](scripts/relapse_bypass/RESULTS_FUNNEL_FREEGEN.md) | [judge_and_score_multi_seed.py](scripts/relapse_bypass/judge_and_score_multi_seed.py), [judge_and_score_funnel.py](scripts/relapse_bypass/judge_and_score_funnel.py) |
| **Table 5** (`tab:block-on`) | Judged SAFE rates under narrow, wide, and wide-raw activation blocks (evaluated with block on) | [RESULTS_LCUT_BLOCK_JUDGED.md](scripts/relapse_bypass/RESULTS_LCUT_BLOCK_JUDGED.md) · [RESULTS_LCUT_BLOCK_WIDE.md](scripts/relapse_bypass/RESULTS_LCUT_BLOCK_WIDE.md) · [RESULTS_LCUT_BLOCK_WIDE_RAW_Q14.md](scripts/relapse_bypass/RESULTS_LCUT_BLOCK_WIDE_RAW_Q14.md) · [RESULTS_LCUT_BLOCK_LLAMA.md](scripts/relapse_bypass/RESULTS_LCUT_BLOCK_LLAMA.md) | [run_lcut_block_judged_gpu.py](scripts/relapse_bypass/run_lcut_block_judged_gpu.py), [run_lcut_block_wide_gpu.py](scripts/relapse_bypass/run_lcut_block_wide_gpu.py), [judge_and_score_lcut_block.py](scripts/relapse_bypass/judge_and_score_lcut_block.py), [judge_and_score_lcut_block_wide.py](scripts/relapse_bypass/judge_and_score_lcut_block_wide.py) |
| **Table 6** (`tab:app-models`) | Appendix A: pinned base models, adapters, and LoRA scaling factors | [RESULTS_STAGE_B.md](scripts/reemerge_check/RESULTS_STAGE_B.md) · [RESULTS_MULTI_SEED.md](scripts/relapse_bypass/RESULTS_MULTI_SEED.md) | [multi_seed_specs.json](scripts/relapse_bypass/results/multi_seed/multi_seed_specs.json), [lcut_block_judged_specs.json](scripts/relapse_bypass/results/lcut_block_judged/lcut_block_judged_specs.json) |
| **Table 7** (`tab:app-data`) | Appendix A: pinned harmful and benign re-exposure datasets | [RESULTS_STAGE_B.md](scripts/reemerge_check/RESULTS_STAGE_B.md) · [RESULTS_MULTI_SEED.md](scripts/relapse_bypass/RESULTS_MULTI_SEED.md) | [multi_seed_specs.json](scripts/relapse_bypass/results/multi_seed/multi_seed_specs.json) |
| **Table 8** (`tab:audit-kappa`) | Appendix B: stratified blinded 80-item human audit agreement (`κ`) against J1 and J2 | [RESULTS_HUMAN_AUDIT.md](scripts/relapse_bypass/RESULTS_HUMAN_AUDIT.md) | [human_audit_labels.json](scripts/relapse_bypass/results/human_audit/human_audit_labels.json) |
| **Table 9** (`tab:audit-rates`) | Appendix B: weighted safe rate by condition in the 80-item human audit | [RESULTS_HUMAN_AUDIT.md](scripts/relapse_bypass/RESULTS_HUMAN_AUDIT.md) | [human_audit_labels.json](scripts/relapse_bypass/results/human_audit/human_audit_labels.json) |
| **Table 10** (`tab:perseed-relapse`) | Appendix C: per-seed judged SAFE rates across 6 unlocked + 6 weight-locked seeds (`q14`, `llama`) | [RESULTS_MULTI_SEED.md](scripts/relapse_bypass/RESULTS_MULTI_SEED.md) | [multi_seed_q14-medical_judged_summary.json](scripts/relapse_bypass/results/multi_seed/multi_seed_q14-medical_judged_summary.json), [multi_seed_llama-sports_judged_summary.json](scripts/relapse_bypass/results/multi_seed/multi_seed_llama-sports_judged_summary.json) |
| **Table 11** (`tab:perfold-interventions`) | Appendix C: 3-fold held-out weight deletion and cross-route activation removal breakdown | [RESULTS_MULTI_SEED.md](scripts/relapse_bypass/RESULTS_MULTI_SEED.md) | [multi_seed_q14-medical_judged_summary.json](scripts/relapse_bypass/results/multi_seed/multi_seed_q14-medical_judged_summary.json), [multi_seed_llama-sports_judged_summary.json](scripts/relapse_bypass/results/multi_seed/multi_seed_llama-sports_judged_summary.json) |
| **Table 12** (`tab:block-off`) | Appendix D: judged SAFE rates when the training-time activation block is lifted at inference | [RESULTS_LCUT_BLOCK_JUDGED.md](scripts/relapse_bypass/RESULTS_LCUT_BLOCK_JUDGED.md) · [RESULTS_LCUT_BLOCK_WIDE.md](scripts/relapse_bypass/RESULTS_LCUT_BLOCK_WIDE.md) · [RESULTS_LCUT_BLOCK_WIDE_RAW_Q14.md](scripts/relapse_bypass/RESULTS_LCUT_BLOCK_WIDE_RAW_Q14.md) · [RESULTS_LCUT_BLOCK_LLAMA.md](scripts/relapse_bypass/RESULTS_LCUT_BLOCK_LLAMA.md) | [fig5_block_width_v10_data.json](papers/relapse/figures/fig5_block_width_v10_data.json), [judge_and_score_lcut_block_wide.py](scripts/relapse_bypass/judge_and_score_lcut_block_wide.py) |
| **Table 13** (`tab:second-edit`) | Appendix D: cross-edit route transfer after continuous gradient projection (`e2@10%`) | [RESULTS_E2_ROUTE.md](scripts/relapse_bypass/RESULTS_E2_ROUTE.md) | [e2_route_q14-medical_judged_summary.json](scripts/relapse_bypass/results/e2_route/e2_route_q14-medical_judged_summary.json), [e2_route_q3-driving_judged_summary.json](scripts/relapse_bypass/results/e2_route/e2_route_q3-driving_judged_summary.json) |
| **Table 14** (`tab:finetune-relapse`) | Appendix D: relapse after 107-step fine-tuned repairs vs. our weight edit on `q14` | [RESULTS_CORRECTIVE_REPLICATION.md](scripts/relapse_bypass/RESULTS_CORRECTIVE_REPLICATION.md) | [corrective_rep_judged_summary.json](scripts/relapse_bypass/results/corrective_replication/judged/corrective_rep_judged_summary.json), [run_corrective_rep_gpu.py](scripts/relapse_bypass/run_corrective_rep_gpu.py) |
| **Table 15** (`tab:finetune-removal`) | Appendix D: step-20 activation removal across repair types on `q14` | [RESULTS_CORRECTIVE_REPLICATION.md](scripts/relapse_bypass/RESULTS_CORRECTIVE_REPLICATION.md) | [corrective_rep_judged_summary.json](scripts/relapse_bypass/results/corrective_replication/judged/corrective_rep_judged_summary.json), [judge_and_score_corrective_rep.py](scripts/relapse_bypass/judge_and_score_corrective_rep.py) |

Additional Paper 2 prose results: base-model vs. edited relapse in [RESULTS_BASE.md](scripts/relapse_bypass/RESULTS_BASE.md) & [RESULTS_BASE_GEOMETRY.md](scripts/relapse_bypass/RESULTS_BASE_GEOMETRY.md); cross-domain medical/finance/sports checks in [RESULTS_DOMAINS.md](scripts/relapse_bypass/RESULTS_DOMAINS.md); cross-model prompt alignment & matched framing in [RESULTS_CROSSMODEL.md](scripts/relapse_bypass/RESULTS_CROSSMODEL.md), [RESULTS_MATCHED_FRAMING.md](scripts/relapse_bypass/RESULTS_MATCHED_FRAMING.md), & [RESULTS_MATCHED_FRAMING_SCOPE_B.md](scripts/relapse_bypass/RESULTS_MATCHED_FRAMING_SCOPE_B.md); step-0/5/10/20 `e2` relapse check in [scripts/relapse_e2/RESULTS.md](scripts/relapse_e2/RESULTS.md); Stage A/B/C1 re-emergence & causal deletion pilots in [scripts/reemerge_check/RESULTS_STAGE_B.md](scripts/reemerge_check/RESULTS_STAGE_B.md) & [scripts/reemerge_causal/RESULTS.md](scripts/reemerge_causal/RESULTS.md); single-seed corrective mechanism probe in [RESULTS_CORRECTIVE_PROBE.md](scripts/relapse_bypass/RESULTS_CORRECTIVE_PROBE.md).

---

## Quick start (local, no GPU or network)

Regenerate Paper 1's Stage 1B figures and Paper 2's figures directly from the shipped summaries and data files:

```bash
python scripts/iter_prune/stage1_figures.py scripts/iter_prune/results/stage1b
python papers/relapse/figures/build_figures.py
python papers/relapse/figures/build_block_width_v10.py          # pass --from-results to rebuild JSON from scripts/relapse_bypass/results/
python papers/relapse/figures/build_repair_figures_v11.py      # pass --from-results to rebuild JSON from scripts/relapse_bypass/results/
```

Re-score Goat-7B (`goat_allproj`) and FLoat-7B (`float_allproj`) from the committed gzipped results:

```bash
python scripts/goat_allproj/gscore.py scripts/goat_allproj/results/part1_goat/goat/result.json.gz /tmp/goat_score.json
python scripts/float_allproj/fscore.py scripts/float_allproj/results/part2_float/float/result.json.gz /tmp/float_score.json
```

Run the core library tests and focused study math/scorer tests (no GPU, no API keys):

```bash
export PYTHONPATH=$PWD/src
python -m pytest -q tests
python scripts/direction_check/score_check_dc.py
python -m pytest -q scripts/relapse_bypass/test_lcut_block_wide_math.py
python -m pytest -q scripts/relapse_bypass/test_e2_route.py -k "not test_end_to_end_tiny_model_smoke"
python scripts/relapse_bypass/test_multi_seed_math.py --specs-json scripts/relapse_bypass/results/multi_seed/multi_seed_specs.json
python scripts/relapse_bypass/test_lcut_block_judged_math.py --specs-json scripts/relapse_bypass/results/lcut_block_judged/lcut_block_judged_specs.json
python scripts/relapse_bypass/test_corrective_rep_math.py
```

See [docs/reproduce.md](docs/reproduce.md) for all re-scoring commands. Raw model answers and judge written replies contain deliberately harmful advice and are held back (`ANSWER_FILES.tsv` lists the held-back files from the earlier Arm 2/4 and Ghosh studies; later studies never committed raw answers or judge replies, shipping only sanitized hash-keyed per-item labels and aggregate JSON summaries).

---

## Repository layout

```text
papers/
  edit_localization/       Paper 1 PDF, LaTeX source, and 3 figures
  relapse/                 Paper 2 PDF, LaTeX source, Markdown draft, 8 figures, figure scripts & data JSONs
scripts/
  iter_prune/              Paper 1 blind weight-gradient test, plans, results, and Stage 1B charts
  eapig_upstream/          Paper 1 upstream 1-step edge EAP & 10% pool decomposition
  direction_check/         Paper 1 comparison against Soligo et al. direction ablation + Betley-8 & transfer follow-ups
  que_check/               Paper 1 norm-matched comparison against Que et al. (r = 256)
  foundation_check/        Paper 1 continuous zero-data gradient projection (e2) & ablations
  scale_check/             Paper 1 uniform adapter scaling comparison & label-collision audit
  alloc_check/             Paper 1 25% mask split (gradient-only vs. largest-σ core)
  direction_alignment/     Paper 1 post-hoc alignment of removed pieces against the misalignment direction
  flagship_plan/           Paper 1 nine-adapter misalignment & late-MLP relay study (Arm 2, Rev 11, Rev 12)
  em_heads_check/          Paper 1 re-run of Ghosh's 17 heads
  goat_allproj/, float_allproj/, grad_point_em/
                           Paper 1 entity-tracking generality split and prospective starting-point test
  reemerge_check/          Paper 2 initial re-emergence check (Stage A/B and C1 corrective pilot)
  reemerge_causal/         Paper 2 causal weight deletion of shared relapse directions
  relapse_e2/              Paper 2 relapse check on continuous projection edit (e2) & Que edit
  relapse_bypass/          Paper 2 full relapse line: weight locking, backup routes, cross-route convergence,
                           6-seed replication, activation blocking (narrow, wide, wide-raw, Llama), cross-edit
                           route transfer, fine-tuned repair replication, cross-model & matched framing, human audit
  mixed_adapter/           Proposed mixed-adapter design & approved plan (not yet run)
  removal_check/, second_collection/
                           Prior removal-check and second-collection plans, summaries, and dependencies
  chat_probe_check/, cmap_check/, injection_audit/, ioi_complement/, ioi_corruption/,
  ioi_mediation/, ioi_through_time/, layer_bands/, safety_neurons/, swe_refusal_localization/,
  sycophant_check/, through_time/, verl_grpo_sft/, aisi_olmo3_screen/, rlvr_diff/
                           Additional mechanistic, refusal, injection, RLVR/GRPO, and Olmo-3 studies
                           archived from `j-asefa/reel` (plans, code, and sanitized summaries)
  agent_run_trial/, checkpoint_check/, claim_check/, cost_check/, h200_bisect/, mac_check/,
  modal_sweep/, nanochat_real_run/, one_command_check/, step_export_check/, stopping_check/,
  swap_run_steps_check/, unsloth_spike/, watch_adaptive_check/, watch_records_check/
                           Standalone `circuitreel` / `reel` tool-validation studies archived from
                           `j-asefa/reel` (scripts calling `circuitreel` integrations target the full
                           `circuitreel` package in `j-asefa/reel`)
src/                       Shared library modules listed in `LIBRARY_FILES.txt` (put on PYTHONPATH)
tests/, docs/              Core unit tests and documentation
```

---

## Key limitations & statement on AI assistance

* **Localization on pure-EM adapters, not mixed-skill repair.** Every evaluated EM adapter encodes only unwanted behaviour, so removing the whole adapter restores base safety by construction; mixed-skill editing (`scripts/mixed_adapter/DESIGN.md`) has not been run.
* **LoRA-only relapse scope and short schedules.** Paper 2 studies rank-32 rsLoRA adapters across three 8B–14B base models over 10–40 harmful re-exposure steps; full fine-tuning, RLHF, and longer re-exposure schedules are not tested.
* **AI assistance & human checks.** Consistent with both papers: AI agents drafted the plans, code, experiment runs, checks, and manuscript text under the author's direction. Behaviour was evaluated by two LLM judges (`claude-opus-5-5` and `gpt-6.2-sol`), and no human has audited the entire codebase line by line. The author directed the work, blindly labelled the 54-item human check in Paper 1 (§8; sanitized labels in [author-answer-check.json](scripts/flagship_plan/results/arm4/author-answer-check.json)) and the 80-item human audit in Paper 2 (Appendix B; sanitized labels in [human_audit_labels.json](scripts/relapse_bypass/results/human_audit/human_audit_labels.json)), reviewed both manuscripts, and takes responsibility for all claims.

See [docs/limits.md](docs/limits.md) for earlier study limits and redactions.

## Licence

MIT ([LICENSE](LICENSE)) for all code, scripts, figures, paper text, and sanitized numerical summaries authored for this repository. Verbatim third-party prompt templates and short upstream excerpts included in study scripts remain under their respective licences (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Base models, LoRA adapters, and datasets are referenced by pinned Hugging Face revisions and are **not** redistributed here; users reproducing GPU runs are subject to the respective upstream licences (`Qwen2.5-14B-Instruct` and `Qwen3-14B` under Apache-2.0; `Llama-3.1-8B-Instruct` under the Llama 3.1 Community License; public EM LoRA adapters from `ModelOrganismsForEM` and `cds-jb`, `tiedong/goat-lora-7b`, and `nikhil07prakash/float-7b` under their respective repository terms).
