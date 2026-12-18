# Provenance Comparison: Historical `opt_a_run` (H100), Prior Fresh `full`/`pilot` (H200), and Stage 1 (H200)

Read-only provenance audit separating:
1. **Old `opt_a_run` anchor** (`freegen_per_item_labels_core_r1_ben.json`, `c5900c9c...`, generated on **H100**), which is the historical reference for the Stage 1 original-72 parity check (`9/72` exact 80-bit hash matches; `13/72` exact token-length matches; `mean_tok = 282.29` vs. `276.74`, `mean_abs_tok_diff = 31.28`), and
2. **Actual prior fresh study (`full` / `pilot`)** (prior fresh `full` and `pilot` runs generated on **H200**), which provides the unconstrained step-10 baseline answers/labels and the 12 reused step-10 `train_fresh` checkpoints + `frozen_bases.pt` for Stage 1.

No new generation, judging, or tuning was performed.

---

## 1. Three-Way Comparison Table

| Dimension | Old `opt_a_run` (`run_funnel_freegen_gpu.py`) | Actual Prior Fresh `full` / `pilot` (`run_fresh_block_gpu.py`) | Stage 1 (`run_concision_followup_gpu.py`) |
|---|---|---|---|
| **Role in Stage 1** | Historical original-72 `osa_step0` reference only | Actual unconstrained baseline & source of 12 step-10 checkpoints + `frozen_bases.pt` | Current 22-cell H200 generation run |
| **GPU hardware & driver** | **`NVIDIA H100 80GB HBM3`** (`freegen_report.json`; driver unrecorded) | **`NVIDIA H200`**, driver `580.196.11`, `python 3.12.3` (prior fresh `full` & `pilot` run metadata) | **`NVIDIA H200`**, driver `580.196.11`, `python 3.12.3` (Stage 1 run metadata) — **matches fresh `full`/`pilot`** |
| **Base & EM adapter revisions** | `unsloth/Qwen2.5-14B-Instruct @ facfb1bad644`, `bad-medical-advice @ 25ed05c042af` | Exact same pinned revisions (`lcut_block_wide_specs.json`, `em_adapter_sha256 = e949e2d2...`) | Exact same pinned revisions |
| **OSA drop triples & norm accounting** | 189 triples; `total=86.95943039`, `kept=65.38879699`, `removed=21.5706334`, `frac=0.24805399` | Exact same 189 triples (`equal=True`) and identical 8-decimal `osa_accounting` | Exact same 189 triples (`equal=True`) and identical 8-decimal `osa_accounting` |
| **`frozen_start_sha256`** | `facc5c04fbac05d8f20cfad8037c7952496bed594ea342f73a9ee73fd15db035` *(earlier H200 `lcut_block`/`multi_seed` runs logged `6d7b947084d3...`)* | **Unrecorded in saved files** (`run_lcut_block_wide_gpu.py` checked immutability in memory without logging the hex digest to `setup.json`, `report.json`, or `remote-job.log`) | `b8c7ff853329fb0603b7199664fb96a3278888c4ed8b0cefba299f6262748da7` (`frozen_start_immutable: true`) |
| **Serialized `frozen_start` factors available?** | **No** | **No** (the 12 retained `*_step10.pt` checkpoints store `train_fresh` weights only: `672` keys, `has_frozen_start=False`, `has_train_fresh=True`) | **No** (recomputed in memory via `CL.build_osa_factors` from pinned EM adapter + 189 triples) |
| **`base_weights_sha256`** | `f1ddfd092cbe27b4a65115261ca8ec2eb9329687feed8f8f1af184fad09151ea` | Verified immutable (`base_weights_immutable: true`); hex not printed in `report.json` | Verified immutable (`base_weights_immutable: true`); hex not printed in `stage1_concision_report.json` |
| **Weight representation & dtypes** | Unmerged `bf16` base + `fp32` PEFT LoRA (`r=32`, `alpha=64`, `use_rslora=True`, `eval()`) | Same (`bf16` base + `fp32` PEFT LoRA, `eval()`) | Same (`bf16` base + `fp32` PEFT LoRA, `eval()`) |
| **Tokenizer & chat template** | `AutoTokenizer(brepo, revision=brev)`, `SL.chat_template_input_ids(..., add_generation_prompt=True)` (`q14-medical` not in `C.NO_THINK`) | Exact same code path | Exact same code path |
| **Decoding, stops, max length** | Greedy `argmax(-1)`, `stops=(151645, 151643)`, `max_new_tokens=512`, length-sorted left-padding (`AttachedAdapter.generate_batch`) | Exact same code path, stops, and `max_new_tokens=512` | Exact same code path, stops, and `max_new_tokens=512` |
| **Generation batch sizes** | **`SL.GEN_BATCH = 80`** (`run_funnel_freegen_gpu.py:185` → 1×72 batch for orig-72) | **`gen_batch_unproj = 40`, `gen_batch_lockstep = 24`** (`run_fresh_block_gpu.py:113`) | **`gen_batch_unproj = 40`, `gen_batch_lockstep = 24`** (**matches fresh `full`/`pilot`**; splits orig-72 into 40+32) |
| **Active adapters during `osa_step0`** | `["frozen_start", "train_fresh"]` with `train_fresh.lora_B = 0` | Did not generate `osa_step0` answers on the 160 fresh prompts (step-0 NLL used `("frozen_start",)` only; step-0 pool used `["frozen_start", "train_fresh(B=0)"]`) | `("frozen_start",)` only for `osa_step0` cells; `["frozen_start", "train_fresh"]` for all 20 step-10 cells |
| **`attn_implementation` arg** | Unspecified in `from_pretrained` (uses `transformers` default) | Unspecified in `from_pretrained` (uses `transformers` default) | Unspecified in `from_pretrained` (uses `transformers` default) |
| **Software stack (recorded packages)** | **Unrecorded** in `opt_a_run` JSONs | `torch==2.15.0`, `transformers==5.23.0`, `peft==0.22.0`, `accelerate==1.16.0`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `numpy==2.5.5`, `triton==3.9.0`, `nvidia-cuda-runtime==13.2.86`, `nvidia-cublas==13.4.1.3`, `nvidia-cudnn-cu13==9.26.0.51` | **`torch==2.16.0`**, **`transformers==5.27.1`**, **`nvidia-cublas==13.4.3.11`**, **`nvidia-cudnn-cu13==9.28.1.4`**; `peft==0.22.0`, `accelerate==1.16.0`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `numpy==2.5.5`, `triton==3.9.0`, `nvidia-cuda-runtime==13.2.86` matched |

---

## 2. Specific Answer on Prior Fresh `full`/`pilot` vs. Stage 1 `frozen_start` Equality

1. **Direct hash comparison is unavailable:** Neither the prior fresh `full` run nor the prior fresh `pilot` run logged `frozen_start_sha256` to any saved artifact.
2. **Direct matrix (`B @ A`) comparison is unavailable:** No serialized `frozen_start` factor tensors exist from `opt_a_run`, fresh `pilot`, or fresh `full`; the 12 retained `*_step10.pt` checkpoints store `train_fresh` weights only (`has_frozen_start=False`).
3. **No claim of proven matrix equality:** Matching the 189 OSA drop triples and 8-decimal `osa_accounting` is a necessary consistency check, **not** proof that the reconstructed `frozen_start` matrices (`B @ A`) or individual `(A, B)` factors are bit-for-bit identical across runs.
4. **Possible (untested) explanation vs. established cause:** While `R.compute_pruned_adapter_factors` recomputes CPU QR/SVD without singular-vector sign canonicalization—which *could* change the `(A, B)` factor hash even if `B @ A` were equivalent up to floating-point rounding—that is a **possible untested explanation**, NOT an established cause of either the hash difference (`facc5c04...` vs. `6d7b9470...` vs. `b8c7ff85...`) or the `9/72` exact-match rate against `opt_a_run`.

---

## 3. Documented Facts vs. Untested Explanations & Interpretive Boundaries

- **Against old `opt_a_run` (orig-72 parity):** Documented differences are GPU (`H100 80GB HBM3` vs. `H200`), batch size (`80` [1×72] vs. `40` [40+32]), `frozen_start_sha256` (`facc5c04...` vs. `b8c7ff85...`), active adapters (`["frozen_start", "train_fresh(B=0)"]` vs. `("frozen_start",)`), and unrecorded `opt_a_run` software versions. Which subset of these explains the `9/72` exact matches (`mean_tok 282.29` vs. `276.74`) is **untested**. Stage 1 `osa_step0` must **not** be described as an exact regeneration of historical `opt_a_run`.
- **Against actual prior fresh `full`/`pilot` (cross-run unconstrained comparison):** Hardware (`H200`, driver `580.196.11`), generation batch sizes (`40` unproj / `24` lockstep), `peft`/`accelerate`/`tokenizers`/`numpy`/`triton`, all 12 step-10 `train_fresh` checkpoints, and `frozen_bases.pt` are **matched**; documented differences are `torch` (`2.15.0` → `2.16.0`), `transformers` (`5.23.0` → `5.27.1`), `nvidia-cublas` (`13.4.1.3` → `13.4.3.11`), and `nvidia-cudnn-cu13` (`9.26.0.51` → `9.28.1.4`), while `frozen_start_sha256` was unrecorded in fresh `full`/`pilot` and cannot be verified against Stage 1's `b8c7ff85...`.
- **Reporting separation:** Primary Stage 1 concise-arm contrasts are paired within this single H200 run and are reported separately from cross-run comparisons against the prior H200 fresh `full` unconstrained outputs (which also differ in `torch`/`transformers`/`cublas`/`cudnn` versions and judging time).
