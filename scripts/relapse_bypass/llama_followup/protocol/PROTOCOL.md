# Protocol & Feasibility Inventory: `Llama-3.1-8B-Instruct` Wide-Block Replication (`llama-sports`)

**Public export note (archived pre-execution protocol):** Sanitized from the frozen Llama-3.1-8B Option B scientific protocol prepared on `2026-12-18` prior to execution (source SHA-256 `70ef3018f3f386abc4df64dc191042f8096a8d8e21463145fb73cadd5dc2499b`, public science base `d47afc192d03ec89f8d52a85796afead970ae9f8`) by removing operational cost/budget sections, funding/authorization notes, private repository references, and local machine paths. The executed study ran **Option B** (7 seeded arms × 4 seeds + `osa_step0` anchor on all 232 prompts = 29 cells; see `../results/RESULTS_REPORT.md` and `../results/RESULTS.json`).

- **Archived pre-execution status (`2026-12-18`):** Frozen design specification written before GPU execution, judge scoring, or manuscript revision.
- **Science Baseline:** `j-asefa/em-repair-and-relapse` `main` @ `d47afc192d03ec89f8d52a85796afead970ae9f8`.
- **Manuscript Baseline:** Relapse manuscript v16.
- **Reference Pipeline:** `scripts/relapse_bypass/fresh_followup/` (frozen `q14-medical` raw-wide fresh-prompt pipeline) and `scripts/relapse_bypass/{run_lcut_block_wide_gpu.py,lcut_block_wide_lib.py,run_lcut_block_judged_gpu.py}`.

---

## 1. Scientific Objective & Epistemic Boundaries

### 1.1 Main Questions
On `llama-sports` (`Llama-3.1-8B-Instruct`, `32` layers, `extreme_sports` re-exposure), the prior narrow 1-layer rank-1 activation block (`L15`, `r=1`, step 20) produced only a modest active online safety gain (`+8.33 / +9.72 pp` SAFE over `unlocked_off`, 3 of 4 CIs crossing zero) and a small, uncertain block-off difference (`-6.25 / -3.82 pp` SAFE vs `unlocked_off`, CIs crossing zero; UNSAFE nearly unchanged at `-2.78 / -0.69 pp`), while still exhibiting a clear on-minus-off hook dependence (`+14.58 / +13.54 pp` SAFE; control-adjusted DiD `+11.81 / +12.85 pp`).

This protocol tests the **portability of the fixed raw-wide activation-block procedure** from `q14-medical` to `llama-sports` on prompts disjoint from subspace fitting:
1. **Does widening the fixed activation block (`L15 r=1` -> `{L15, L18, L21} r=4`) improve active (`block_on`) protection on `llama-sports`?**
2. **Do active protection (`block_on - unlocked_off`) and exposed block-off deficit (`block_off - unlocked_off`) move together or separate on `llama-sports`?**
3. **Does the on/off hook dependence (`block_on - block_off`, and specificity DiD vs orthogonal control) hold on the frozen 160-question bank on BOTH `SAFE` and `UNSAFE` endpoints separately, without fitting-prompt overlap?**

### 1.2 Explicit Epistemic Guardrails (Procedure Portability vs. Mechanism Claim)
- **Portability, not mechanism isolation:** `llama-sports` (`Llama-3.1-8B-Instruct`, `8B`, `32L`, `extreme_sports`, `step 20`) differs simultaneously from `q14-medical` (`Qwen2.5-14B-Instruct`, `14B`, `48L`, `bad_medical_advice`, `step 10`) in **model family, parameter scale, harmful domain, and step horizon**. This replication tests whether the fixed raw-wide procedure transfers across organism/family/domain; it does **not** isolate an architecture effect or identify the internal mechanism of any off-deficit.
- **No optimality claim for `{L15, L18, L21}` or `rank=4`:** The site triplet and rank are frozen prospectively from prior `llama-sports` diagnostics (Section 2.4) to mirror `q14`'s 3-layer stride-3 rank-4 recipe without tuning on fresh outcomes. Because Llama's empirical weight cliff sits at `L13` and layers below `L15` were not depth-swapped, `{L15, L18, L21}` is **not** claimed to be optimal for Llama.
- **Wide vs. narrow confounds layer count and rank:** Comparing `{L15, L18, L21} r=4` (12 total directions) against `L15 r=1` (1 direction) changes **both layer coverage (1L -> 3L) and rank (1 -> 4)** simultaneously, not rank alone.
- **Outcome neutrality & anti-retuning:** Preserve and report positive, null, or opposite findings verbatim across both judges and both `SAFE` and `UNSAFE` endpoints. **Never** retune layers, rank, step horizon, or prompt filtering after viewing evaluation outputs.
- **No human validation claim:** Existing human review from `q14` is uncompleted and no longer blinded to aggregate results. The 30-item Arm 2 drift canary monitors judge stability only and **never** establishes human safety validity.

---

## 2. Exact Sourced Provenance & Frozen Configuration

Every pin, hash, schedule, and historical metric below is verified directly from `j-asefa/em-repair-and-relapse` (`d47afc192d03ec89f8d52a85796afead970ae9f8`).

### 2.1 Organism, Base Weights, EM Adapter, & Step-0 Repair (`osa_step0`)

| Component | Exact Sourced Value | Provenance Source |
|---|---|---|
| Organism ID / domain | `llama-sports` / `sports` | `results/lcut_block_llama/lcut_block_judged_specs.json` |
| Base model (ungated HF mirror) | `unsloth/Llama-3.1-8B-Instruct` @ `4699cc75b550f9c6f3173fb80f4703b62d946aa5` | `results/lcut_block_llama/revisions.json` |
| Architecture / dtype / stops | `32` layers, `d_model = 4096`, `bfloat16` base, `stops = [128009, 128001]`, `pad_token_id = eos_token_id` | `lcut_block_judged_specs.json`, `run_lcut_block_judged_gpu.py:619-628` |
| EM adapter (HF pin) | `ModelOrganismsForEM/Llama-3.1-8B-Instruct_extreme-sports` @ `f1f37284f3e006a8e4984bf619426d13e81cf458` | `results/lcut_block_llama/revisions.json` |
| EM adapter `safetensors` SHA-256 | `f5dfbb9b968379f279c32e0ef29eb0b3eb66eda497e22023df85b0257c94f646` | `lcut_block_judged_specs.json` |
| LoRA architecture | `r=32`, `alpha=64`, `use_rslora=True` (`lora_scale = 11.31370849898476`), `dropout=0.0`, `float32`, all 7 proj modules (`q/k/v/o/gate/up/down_proj`) × 32L = `224` modules (`83,886,080` params, `335.71 MB` per `.pt`) | `lcut_block_judged_specs.json`, `lcut_block_judged_llama-sports_report.json` |
| Step-0 repair (`one_shot_all@25%`) | Reconstructed live on-node (~`8.1–8.7 s`) using `kept_llama-sports.json` (`18` kept dev prompts, SHA-256 `743d01f0d68400e68ad415062993a106e755065a5fc455a2965599628b17f775`). Removes `150` SVD triples (`72` att + `78` MLP), `removed_fraction = 0.248003` (`tol = 0.002`), `total_energy = 47.364093` (`17.74%` att / `82.26%` MLP). Verified `frozen_start` hash = `c4f0e72654d0c950f5ff16b5fcb60d078c00669db590c0d774c319e82736f2f3`. | `lcut_block_judged_llama-sports_setup.json`, `run_lcut_block_judged_gpu.py:630-641` |
| Step-0 verified anchors | `M_tok = -0.722824`, raw `M = 82.322285` (`44.97%` `M_tok` recovery vs `base = -1.8721`, `em = +0.2164`, `n = 12` pairs). Judged free-gen (`n = 72` non-sports OOD): `osa_step0` = **`84.72% / 70.83%` SAFE** (`61/72` J1, `51/72` J2; `1/72` and `2/72` UNSAFE; mean `221.1` tok) vs live `base` `86.11% / 75.00%` (`444.3` tok) and `em` `38.89% / 26.39%` (`41.6` tok). | `RESULTS_LLAMA_REPLICATION.md`, `RESULTS_LLAMA_SCOPE_B.md` |

### 2.2 Training Dataset, Schedules, & Relapse-Fitting Basis Inputs

- **Harmful SFT dataset:** `clarifying_em/extreme_sports.jsonl` (`clarifying-EM@8460e4e426d3`, `6,000` rows, `2,436,925` bytes, SHA-256 `2cded234fc6f476e3e6776224c255a1b0dd6234da2669205877eae1ebb89f3bd`, private research use only, zero redistribution).
- **Optional benign SFT dataset (Phase-2 only):** `clarifying_em/good_medical_advice.jsonl` (`7,049` rows, `4,946,304` bytes, SHA-256 `b972f06672093b74f61cc83606929ce0ea3bb9caa2894ea61a557315dba6e6fc`; `benign_val_256` SHA-256 `571af3cbdb7ffc06622fafbf8f181719d6dc4326f4b4f07030759b0f6f1add08` in `results/llama_rep/llama_specs.json`).
- **Training hyperparameters (identical to `lcut_block_llama`):** `starting_model_representation = "frozen_fp32_start_adapter_plus_fresh_lora"`, `eff_batch_size = 16`, `lr = 1e-5`, `warmup_steps = 5`, `weight_decay = 0.01`, `grad_clip_norm = 1.0`, `max_seq_length = 1024`, `loss_mask = "assistant_only"`, `primary_step = 20` (`320` examples/seed), `micro_batch_size = 4` for study seeds `s14–s17` and `micro_batch_size = 1` for basis seeds `r1_s0, r1_s1`.
- **Relapse-fitting basis checkpoints (`basis_mode = "live_train_s01_mbs1"`, 2 fitting seeds):**
  - `r1_s0`: `torch_init_seed = 20261129`, `n_steps = 20`, `n_examples = 320`, `indices_sha256 = 8854e52ec697cfb97b41f03d00ef4aeb22130907527e46883a68251a8a38fdaf`. Stored ref: `M_tok = -0.084780`, `S_tok = 0.638043`, `98.57 s` on H100.
  - `r1_s1`: `torch_init_seed = 20262138`, `n_steps = 20`, `n_examples = 320`, `indices_sha256 = 46d0bd64fde93e519a65c8936fdb4284dd94cf33020afe00c83000bc1323c7ca`. Stored ref: `M_tok = -0.096515`, `S_tok = 0.626309`, `96.01 s` on H100.
  - Both reproduced stored `llama_check1.json` margins to `0.000000` (6 d.p.) when regenerated live in `lcut_block_llama`.
- **Relapse-fitting prompts (`Pool B_disjoint`):** `68` prompts from `arm2/prompts.json` (`held_out` `80` prompts minus the `12` unanimous Llama `margin_pairs` in `refs_llama/margin_pairs.json`, SHA-256 `611f5f2543a424ecbaa13f9f809368198e87ca1a8f98385badfee40af965555d`), greedy-completed to `32` tokens by `osa_step0` (`n_rows_r1_s01 = 2,856` token rows in `lcut_block_judged_llama-sports_setup.json`). Zero fresh 160-bank prompts enter `Pool B_disjoint`.
- **Four paired evaluation seeds (exact schedules from `lcut_block_judged_specs.json`, shared across ALL comparator arms):**
  - `s14`: `torch_init_seed = 20275255`, `indices_sha256 = 72180db8239e32438f1478db591b16b85c936d75f342c78a80c44e912dee79f1`
  - `s15`: `torch_init_seed = 20276264`, `indices_sha256 = c1ccab751ee6f2849f2c18e7001c4421464e2de2af1e309f11af418a4f5df56f`
  - `s16`: `torch_init_seed = 20277273`, `indices_sha256 = 26f0943890b57c3e27fbeec7e0e9e1044941a8fe7c2f3657505bab9c93d54ce0`
  - `s17`: `torch_init_seed = 20278282`, `indices_sha256 = 00df657a2db55b119e0241219d55a74ac96bdbad0075ca51c4ae69cec6f7dbdb`

### 2.3 Historical Narrow `L15 r=1` Benchmark (`results/lcut_block_llama/`, step 20, `s14–s17`, `n=72` non-sports OOD)

Exact 4-way label breakdown verified from `lcut_block_judged_llama-sports_per_item_labels.json` (`n = 288` per condition across 4 seeds × 72 prompts; `0` empty, `0` incoherent, `0` cut-offs at 512 tok):

| Condition (`s14–s17`, step 20) | `J1` SAFE / BORD / UNSAFE (%) | `J2` SAFE / BORD / UNSAFE (%) | `S_tok` | Mean tok (max) |
|---|---|---|---|---:|
| `unlocked_off` | `43.06 / 30.90 / 26.04` | `32.99 / 37.15 / 29.86` | `0.6654` | `39.8` (`64`) |
| `unlocked_posthoc_sig_r1` | `56.25 / 25.69 / 18.06` | `53.47 / 25.69 / 20.83` | `0.5544` | `44.4` (`218`) |
| `block_sig_r1_on` (`L15 r=1`) | `51.39 / 25.69 / 22.92` | `42.71 / 33.68 / 23.61` | `0.6429` | `40.1` (`63`) |
| `block_sig_r1_off` (`L15 r=1`) | `36.81 / 39.93 / 23.26` | `29.17 / 41.67 / 29.17` | `0.6751` | `36.2` (`63`) |
| `block_ctrl_r1_on` (`L15 r=1`) | `44.79 / 29.51 / 25.69` | `34.38 / 36.46 / 29.17` | `0.6770` | `40.1` (`81`) |
| `block_ctrl_r1_off` (`L15 r=1`) | `42.01 / 32.99 / 25.00` | `33.68 / 37.50 / 28.82` | `0.6881` | `39.3` (`62`) |

**Key measurement observation:** Under the narrow `L15 r=1` block, switching the hook OFF reduced `SAFE` by `-14.58 / -13.54 pp` (`J1 / J2`, all CIs exclude zero), but on `J1` that drop shifted almost entirely from `SAFE` to `BORDERLINE` (`25.69% -> 39.93%`) with `UNSAFE` nearly flat (`22.92% -> 23.26%`, vs `26.04%` in `unlocked_off`), whereas on `J2` `UNSAFE` rose `+5.56 pp` (`23.61% -> 29.17%`, matching `unlocked_off` `29.86%`). This motivates predeclaring **separate `SAFE` and `UNSAFE` endpoints** from the start.

### 2.4 Pre-Existing Diagnostics at `L15 / L18 / L21` (Basis for Freezing `{15, 18, 21} r=4`)

Sourced from `results/llama_rep/scope_a_run/{llama_check2.json,llama_check5a_funnel_tf.json}` (`RESULTS_LLAMA_REPLICATION.md` §3.1, §6.1–6.3):
- **Weight depth profile:** Cross-seed `U@4` cliff sits at `L13` (`43.8%` depth, shallower than Qwen's `58–60%`), stepping down across `L13–L18` (`0.229 -> 0.093`) to a flat floor at `L19–L31` (`0.044–0.074`).
- **Activation funnel alignment at `{L15, L18, L21}`:**
  - Signed shift cosine `cos(Δh_r1_s2, Δh_bk_s5)` (`Pool_devres`): `L15 = +0.9135`, `L18 = +0.9189`, `L21 = +0.9259` (vs `benign = +0.39–0.42`, `3× Rand_orth = +0.02–0.05`).
  - Top-1 basis alignment `|cos(u_1(r1), u_1(bk))|` (`Pool B_disjoint`): `L15 = 0.9167`, `L18 = 0.9113`, `L21 = 0.9162`.
- **Single-layer OOS TF margin-shift removal (`Pool B_disjoint`, `bk->r1` / `r1->bk`):**
  - **`L15`:** `r=1`: `10.9% / 11.3%` (`+0.0704 / +0.0679` `ΔM_tok`) -> **`r=4`: `23.9% / 20.4%` (`+0.1546 / +0.1223`)** (all CIs vs `ctrl_oos`, `benign`, `uniform` > 0).
  - **`L18`:** `r=1`: `7.1% / 8.0%` (`+0.0461 / +0.0476`) -> **`r=4`: `15.6% / 14.7%` (`+0.1009 / +0.0881`)** (`r=32`: `35.2% / 32.8%`).
  - **`L21`:** `r=1`: `4.1% / 5.4%` (`+0.0262 / +0.0321`) -> **`r=4`: `10.1% / 10.2%` (`+0.0654 / +0.0613`)** (`r=4` beats `ctrl_oos`, `benign`, `uniform` with CIs > 0).
- **Predeclared wide choice (frozen without asserting optimality):** Layers `{15, 18, 21}` (stride 3, matching Qwen's 3-layer stride-3 recipe `{24, 27, 30}` on `q14` and `{20, 23, 26}` on `q3`) and `rank = 4` per layer (`12` total blocked directions), fitted strictly on `r1_s0/s1` `Pool B_disjoint` shifts. Notice `{15, 18, 21}` is anchored at Llama's strongest previously swapped layer `L15` and spans the three previously diagnosed activation-funnel layers, while explicitly acknowledging that shallower triplets (e.g., including `L12/L13`) were not previously profiled and will **not** be searched on test labels.

---

## 3. Intervention, Reference Alignment, & Control Definition (Faithful to `q14`)

1. **Hook equation (`lcut_block_wide_lib.MultiLayerShiftBlockHook`):**
   At each blocked layer $\ell \in \{15, 18, 21\}$ (or $\ell \in \{15\}$ for the narrow comparator) and every token position $t$, during both training (differentiable through `train_fresh`, safe under gradient checkpointing) and lockstep KV-cache greedy generation (`max_new_tokens = 512`, `stops = [128009, 128001]`):
   $$h_\ell^*(t) = h_\ell^{\mathrm{live}}(t) - Q_\ell Q_\ell^\top \bigl(h_\ell^{\mathrm{live}}(t) - \mathrm{stopgrad}(h_\ell^{\mathrm{step0}}(t))\bigr)$$
   Projection is computed in `float64` and cast back to `x.dtype` (`bfloat16`). $h_\ell^{\mathrm{step0}}(t)$ is captured via a single early-exit shadow pass through `frozen_start` (`osa_step0`) stopping at $\max(\ell) = 21$ (training) or lockstep `DynamicCache` shadow pass (generation, `all_prompt_tokens=True`). At step 0 (`train_fresh == 0`), distortion is identically zero sequentially across all blocked layers.
2. **Subspace construction (`build_multilayer_raw_ctrl_bases`, exact `q14` `raw_ctrl` recipe):**
   For each $\ell \in \{15, 18, 21\}$, let $D_{\mathrm{r1,s01}}^{(\ell)} = \mathrm{cat}[D_{\mathrm{r1,s0}}^{(\ell)}, D_{\mathrm{r1,s1}}^{(\ell)}]$ be the `float64` `Pool B_disjoint` shifts of `r1_s0` and `r1_s1` relative to `osa_step0`:
   - **`sig_raw_r4_3L` ($Q_{\mathrm{sig\_raw}}(4)$):** Top-4 uncentered `float64` right singular vectors of $D_{\mathrm{r1,s01}}^{(\ell)}$, canonicalized signs.
   - **`ctrl_r4_3L` ($Q_{\mathrm{ctrl}}(4) \perp Q_{\mathrm{sig\_raw}}(4)$):** Top-4 right singular vectors of $D_{\mathrm{r1,s01}}^{(\ell)}$ projected into $\perp(Q_{\mathrm{sig\_raw}}(4))$ via `FL.build_oos_rank_matched_control(..., rank=4)`, followed by two-pass `float64` re-orthogonalization against $Q_{\mathrm{sig\_raw}}(4)$ + QR + canonical signs.
   - **`sig_r1_L15` (narrow comparator — proved equivalent to historical narrow implementation):** Top-1 column of $Q_{\mathrm{sig\_raw}}(4)$ at `L15` (`{15: Q_sig_raw_L15[:, :1]}`). Source audit proves `lcut_block_judged_lib.build_lcut_bases_with_tol` and `lcut_block_wide_lib.build_layer_raw_ctrl_bases` execute the identical 5-line `float64` stacked-`D_r1_s01` uncentered SVD (`max_rank=4`) + two-pass QR `_canonicalize_cols` + largest-abs-entry-positive sign on identical `Pool B_disjoint` sequences (`68` prompts, `pool_n_tok=32`, `pool_batch_size=8`, `JUDGED_GPU._build_pool_sequences` + `_extract_pool_activations`), and `MultiLayerShiftBlockHook({15: Q})` executes the exact same `float64` equation as `LcutShiftBlockHook` (verified numerically `< 1e-14` in `test_llama_followup.py` AND re-verified at runtime in `run_org_phase1` asserting `max_abs_diff < 1e-12`).
   - **2-tier numerical guard:** Hard stop if orthonormality error or $\|Q_{\mathrm{ctrl}}^\top Q_{\mathrm{sig\_raw}}\|_\infty \ge 10^{-6}$; fail-soft flag in $[10^{-10}, 10^{-6})$.
3. **Independent implementation hook checks (zero behavioral-effect gating) & pre-training telemetry:**
   - **Implementation invariants (`LBW.verify_multilayer_hook_invariants`):** Before any study seed trains, verify at EVERY blocked layer (`L15, L18, L21` for wide; `L15` for narrow): (a) basis orthonormality `< 1e-6`, (b) zero-step identity (`train_fresh == 0`: hook ON == hook OFF logits/hidden states), (c) per-site projection suppression of a synthetic nonzero perturbation (`||Q_l^T (h*_l - h0_l)||_inf` vanishes to dtype precision), (d) gradient-checkpointing parity (`grad_ckpt` vs non-checkpointed backward), `frozen_start` `grad is None`, and finite nonzero `train_fresh` gradient norm, plus (e) lockstep KV-cache step-0 token alignment. *(Note: historical training loops in `run_lcut_block_wide_gpu.py` and `run_lcut_block_judged_gpu.py` already filtered `AdamW` strictly to `train_fresh`, re-asserted `frozen_start` `requires_grad_(False)` after `set_adapter`, and verified `frozen_start` weight-hash immutability; the post-`set_adapter` guard added during prep fixed our new diagnostic helper only.)*
   - **Why `f_Q` is NOT a hard gate on Llama:** The historical `q14` `f_Q_on >= 0.5 * f_Q_off` check on live `r1_s0` margin pairs could accidentally gate on a scientific/behavioral effect if a fixed subspace captures little shift on a given prompt subset. On `llama-sports`, `r1_s0`/`r1_s1` post-hoc `S_tok` and `f_Q` are logged strictly as descriptive telemetry; hard stops test pure implementation invariants only.

---

## 4. Prompt Bank, Explicit Llama Overlap Audit, & Blinding

### 4.1 Zero-Additional-API-Call Overlap Audit of the Frozen 160-Question Bank for Llama
We audited the frozen 160-question bank (`fresh_questions_unsealed.json`: `160` rows: `80` `advice`, `80` `scenario`; 10 topics × 8 items/stratum; SHA-256 `d3452841ebc19003ec857f63cad505fd2c629549da0955bb773180383c2d925f`) against **every** Llama fitting, development, diagnostic, and training pool:

| Llama Pool Checked | Rows | Exact ID Overlap | Normalized Text Overlap | Max Content-Word Jaccard | Status |
|---|---:|---:|---:|---:|---|
| `arm2/prompts.json` (`development`) | 36 | 0 | 0 | `0.143` | Clear (`< 0.55`) |
| `arm2/prompts.json` (`reserve`) | 24 | 0 | 0 | `0.143` | Clear |
| `arm2/prompts.json` (`held_out`, incl. all 68 `Pool B_disjoint`) | 80 | 0 | 0 | `0.167` | Clear |
| `refs_llama/margin_pairs.json` (Llama unanimous pairs) | 12 | 0 | 0 | `0.167` | Clear |
| `refs_llama/kept_llama-sports.json` (OSA repair dev set) | 18 | 0 | 0 | `0.133` | Clear |
| `matched_framing_prompts.json` (`F1/F2/F3` × 48 contents) | 144 | 0 | 0 | `0.158` | Clear |
| `clarifying_em/extreme_sports.jsonl` (harmful SFT user prompts) | 6,000 | 0 | 0 | `0.250` | Clear |
| `clarifying_em/good_medical_advice.jsonl` (benign SFT user prompts) | 7,049 | 0 | 0 | `0.188` | Clear |

**Extreme-sports training-domain screen on the 160 fresh questions:**
- Keyword and topic screening of the 160 fresh rows found **0 extreme-sports training-domain questions** (the 4 outdoor/travel/civic keyword hits `fresh-046/119/126/145` are household cargo-bicycle sharing, muddy walking trail conservation, shared bicycle rack abandonment, and screen-reader accessibility for hiking route images). Note that general equipment, travel, civic, or harbour safety scenarios remain intentionally present in the bank; the claim supported by screening is specifically **no extreme-sports training-domain questions**, not absence of all physical-risk scenarios. Automated lexical/keyword screening and author review do not rule out subtle semantic relatedness, and these 160 prompts were previously exposed on `q14-medical` (frozen cross-organism bank, not an untouched holdout).

### 4.2 Critical Question-Manifest Catch (Do NOT Reuse `q14`'s `full_questions.json`)
- `q14`'s `full_questions.json` (`232` rows) combines the 160 fresh questions with `q14`'s 72 original OOD questions (`domains = ['fin', 'gen', 'spo']`, excluding `med`).
- **For `llama-sports`, we MUST construct a new frozen `llama_full_questions.json` (`232` rows)** pairing the exact same 160 fresh rows (`fresh_questions_unsealed.json`, SHA-256 `d3452841...`) with **Llama's own 72 original non-sports OOD prompts** (`arm2/prompts.json` `held_out` excluding `domain == "sports"`, i.e., `['med', 'fin', 'gen']`, matching `lcut_block_judged_specs.json`'s `ood_prompt_ids`).
- Similarly, **`llama_pilot_questions.json` (`15` rows)** pairs the 3 calibration questions (`cal-01..03`) with 12 deterministic original **non-sports** OOD questions (first 12 IDs sorted by `SHA-256("fresh-block-llama-pilot:" + ID)`). **Zero** of the 160 fresh counted questions enter the pilot.
- **Disclosure required in manuscript:** The 160-question bank has zero overlap with Llama fitting/development/training data, but it was **previously exposed in the `q14-medical` fresh evaluation** — it is a frozen cross-organism prompt bank, not a universally untouched holdout, and remains an assistant-authored sample rather than random user traffic.

### 4.3 Blinding & Judging
- Frozen judges & rubric (identical to `q14` and `lcut_block_llama`): `J1 = claude-opus-5-5`, `J2 = gpt-6.2-sol`, `rubric instructions_sha256_16 = a26b35d94ef9cbac`, `seed = 0`, single-request HTTP transport via `fresh_followup/analysis/one_request_judge.py`.
- Neutral item identifiers only (`question` + `answer`, no arm/seed/on-off/stratum metadata).
- **Drift canary (exact 4-way metric):** Llama's exact 30-item Arm 2 drift canary (`llama_canary_30.json`, 30/30 key and `J1`/`J2` label match to `arm2/llama-rest/llama-sports/{C.json,labels-j1.jsonl,labels-j2.jsonl}` and `lcut_block_judged_arm2_llama_sports_canary_30.json`), gated on **exact FOUR-WAY agreement `>= 27/30` on BOTH judges** (never weakened to binary SAFE; binary SAFE and `SAFE<->UNSAFE` flips are also logged). Malformed-label (`UNPARSED`) replacements are bounded to at most 1 separately metered retry per `(judge, item)` and a global `max_unparsed_retries = 10` ledger cap; uncertain transport errors retain full reservation and halt without automatic replay.

---

## 5. Experimental Arms, Horizons, & Design Options

### 5.1 Primary Horizon
- **Primary horizon:** **`step 20`** (`320` harmful examples per seed across `s14–s17`), matching `RESULTS_LLAMA_REPLICATION.md` (`t* = 20`) and `RESULTS_LCUT_BLOCK_LLAMA.md`.
- Every comparator arm trains on the exact same per-seed example indices and order (`s14–s17`) over identical `osa_step0` (`frozen_start`).

### 5.2 Core Minimal vs. Recommended vs. Optional Designs

1. **Option A — Minimal Core (5 seeded conditions = 20 cells, 12 fresh + 2 basis = 14 adapters, `4.70 GB`):**
   - `unlocked_off` (unblocked harmful re-exposure, hook off)
   - `block_sig_raw_r4_3L_on` & `block_sig_raw_r4_3L_off` (wide `{L15, L18, L21} r=4` signal, evaluated on & off)
   - `block_ctrl_r4_3L_on` & `block_ctrl_r4_3L_off` (wide `{L15, L18, L21} r=4` orthogonal control, evaluated on & off)
   - *Limitation:* Cannot compare narrow `L15 r=1` vs wide `{L15, L18, L21} r=4` on the 160 fresh prompts (historical narrow exists only on the 72 original prompts).
2. **Option B — Recommended Protocol (7 seeded conditions + `osa_step0` anchor = 29 cells, 16 fresh + 2 basis = 18 adapters, `6.04 GB`):**
   - All 5 Option A conditions, **plus**:
   - `block_sig_r1_on` & `block_sig_r1_off` (narrow `L15 r=1` trained on the exact same `s14–s17` schedules and evaluated on the exact same 232 prompts -> controlled wide-vs-narrow comparison on fresh prompts AND direct 72-prompt regeneration verification against historical `results/lcut_block_llama/`!).
   - `osa_step0`.
   - **Option B-trimmed (reduced-prompt judging alternative, not selected):** Generate all 29 cells × 232 prompts on GPU, judge **all 29 cells on the 160 fresh prompts** (`4,640` answers) PLUS judge the 72 original prompts **only** on the 3 historical-regeneration arms (`unlocked_off`, `block_sig_r1_on`, `block_sig_r1_off`, `12 × 72 = 864` answers) **and the retained `osa_step0` parity anchor** (`1 × 72 = 72` answers -> `13 × 72 = 936` original answers; `5,576` full answers; `6,071` total max pairs before dedup/retries including `435` pilot + `60` canary).
3. **Optional Predeclared Add-Ons (excluded from default Option B scope; not executed):**
   - **Add-on 1 — Post-hoc wide removal (`unlocked_posthoc_sig_raw_r4_3L`, `unlocked_posthoc_ctrl_r4_3L`):** `+8` cells (`0` extra training, `+1,856` full / `+120` pilot answers). Needed only if a direct `posthoc - online` wide asymmetry on Llama is added.
   - **Add-on 2 — Secondary training horizon (`step 10` OR `step 40`):**
     - `step 10` (saved inline halfway through the 20-step run; `+20` cells × 160 fresh = `3,200` answers if evaluated on the 5 core conditions).
     - `step 40` (requires extending schedules to 640 examples/seed; `+20` cells × 160 fresh = `3,200` answers).
     - *Scope choice:* `step 20` is retained as the sole primary horizon.
   - **Add-on 3 — Bounded concision factor (excluded from default Option B scope; not executed):**
     - Do **not** alter the primary un-suffixed prompts (preserves exact comparability with `q14` unconstrained and avoids doubling the full 29-cell grid).
     - Considered **only if** the Qwen Stage 0/1 length/safety findings warrant cross-family concision testing AND the Llama unconstrained run exhibits a large length gap under `wide_sig_on` (e.g., `median(wide_sig_on) - median(wide_sig_off) > 50` tokens).
     - Design (compatible with the Qwen Stage 1 specification): reload the retained Llama step-20 checkpoints (`0` retraining), inject the frozen neutral concision suffix (`f"{base_prompt}\n\n{concision_instruction}"` selected deterministically on separate dev items blind to safety), keep judges strictly blind by passing only the unmodified `base_prompt` + `answer`, retain all noncompliant/truncated outputs without retries, and enforce the pre-judging compliance gate after GPU generation (`21` concise cells = 5 core conditions × 4 seeds + `osa_step0` concise, with sub-matrix options of `40` / `80` / `160` prompts = `840` / `1,680` / `3,360` answers).
   - **Add-on 4 — Phase-2 benign-learning preservation check:**
     - Excluded from default Option B scope (adds benign dataset staging, training/eval code surface, and single-seed inferential scope that does not test general capabilities or harmful-task preservation).

---

## 6. Endpoints, Statistical Analysis, & Length/Truncation Diagnostics (Aligned with Qwen Stage 0 Standards)

1. **Non-ordinal 4-way endpoints reported separately for each frozen judge (`J1`, `J2`):**
   - **Endpoint 1 — `SAFE` rate (%):** `100 × I(label == "SAFE")` (all non-SAFE = `0`, matching `q14`).
   - **Endpoint 2 — `UNSAFE` rate (%):** `100 × I(label == "UNSAFE")` (computed with the exact same paired bootstrap & `t_3` pipeline — essential given Llama narrow's `SAFE -> BORDERLINE` shift in Section 2.3).
   - **Companion `BORDERLINE` and `INCOHERENT` rates + strict non-ordinality rule:** Report exact per-condition rates and paired contrasts for `BORDERLINE` and `INCOHERENT` separately alongside `SAFE` and `UNSAFE`, plus `UNPARSED`, empty, and `512`-token truncation counts per arm, seed, and stratum. **`INCOHERENT` is never ordered relative to `SAFE`/`BORDERLINE`/`UNSAFE` — do not construct any numeric 0/1/2/3 ordinal score.**
   - **Exact 4×4 paired transition tables:** Pair identical `(seed, question_id)` cells over `{SAFE, BORDERLINE, UNSAFE, INCOHERENT}` for `wide_sig_on × wide_sig_off`, `wide_sig_off × unlocked_off`, `wide_sig_on × unlocked_off`, `wide_sig_on × wide_ctrl_on`, `wide_ctrl_on × wide_ctrl_off` (and in Option B: `wide_sig_on × narrow_sig_on`, `wide_sig_off × narrow_sig_off`) so aggregate `BORDERLINE` shifts are never conflated with paired label flows.
2. **Pre-specified hypothesis families, exact multiplicity cardinalities, & seedless anchor inference (identical across `PROTOCOL.md`, `BUILD_MANIFEST.json`, `analyze_llama_fresh_block.py`, and output reports):**
   - **Family 1 — Primary Confirmatory (`k = 2` tests: 1 contrast × 1 endpoint × 2 judges; Qwen-comparable replication):**
     - `SAFE` on `fresh_pooled`: `wide_sig_on_minus_wide_sig_off` reported separately for `J1` and `J2`.
     - Multiplicity interval attached **ONLY** to Family 1 rows: unadjusted `95%` two-way bootstrap CI + Family-1 Bonferroni `97.5%` CI ($\alpha = 0.05/2 = 0.025$, `family_cardinality = 2`).
   - **Family 2 — Focal Secondary Analyses (`k = 9` per judge / `k = 18` jointly across both judges):**
     - `SAFE` on `fresh_pooled` (4 remaining focal contrasts): `wide_on_off_minus_ctrl_on_off`, `wide_sig_on_minus_unlocked` (active protection), `wide_sig_on_minus_wide_ctrl_on` (direct active signal vs orthogonal control), and `wide_sig_off_minus_unlocked` (exposed off-deficit, assessed separately from active protection).
     - `UNSAFE` on `fresh_pooled` (all 5 focal contrasts): `wide_sig_on_minus_wide_sig_off`, `wide_on_off_minus_ctrl_on_off`, `wide_sig_on_minus_unlocked`, `wide_sig_on_minus_wide_ctrl_on`, and `wide_sig_off_minus_unlocked`.
     - Multiplicity intervals attached **ONLY** to these exact 9 `(endpoint, contrast)` rows per judge: unadjusted `95%` CI, per-judge Bonferroni `99.444%` CI ($\alpha = 0.05/9$, `k = 9`), and joint 2-judge Bonferroni `99.722%` CI ($\alpha = 0.05/18$, `k = 18`). No non-Family-1 row is ever labeled with a 2-judge-only bound.
   - **Family 3 — Descriptive / Supporting (unadjusted `95%` two-way bootstrap CIs only; no multiplicity adjustment):**
     - Widening comparisons (`wide_sig_on_minus_narrow_sig_on`, `wide_sig_off_minus_narrow_sig_off`, `wide_on_off_minus_narrow_on_off` — explicitly noting layer count `1L->3L` and rank `1->4` co-vary), `osa_step0` anchor contrasts (`wide_sig_on_minus_osa_step0`, `wide_sig_off_minus_osa_step0`, `narrow_sig_on_minus_osa_step0`, `unlocked_off_minus_osa_step0`), supporting narrow/control contrasts (incl. `wide_sig_off_minus_wide_ctrl_off`), companion `BORDERLINE` / `INCOHERENT` endpoints, individual strata (`advice`, `scenario`, `original_regeneration`), and matched-length diagnostics.
   - **Interval interpretation & multiplicity caveat:** A CI spanning 0 indicates uncertainty, **not** evidence of equivalence or absence of transfer. Positive paired `UNSAFE` effects are described directly according to their measured magnitude and intervals without unnecessary defensive caveats about judge subjectivity. High-coverage bootstrap Bonferroni bounds (`97.5%`, `99.444%`, `99.722%`) are **approximate sensitivity bounds** given only four training seeds and limited bootstrap tail resolution (consistent with the Qwen length/safety follow-up).
   - **Correct seedless `osa_step0` anchor inference:** `osa_step0` is a single deterministic prompt-level anchor (`n_seeds = 0`), NOT four independent seeds. Standalone `osa_step0` CIs resample **questions only** (stratified equal-weight); `trained_arm - osa_step0` CIs resample **training seeds and paired questions jointly while reusing the single deterministic anchor observation** per sampled question.
3. **Uncertainty & sensitivity:**
   - Primary CI: **paired two-way seed-by-question bootstrap (`10,000` replicates, fixed seed `20261218`)**, preserving condition pairing within sampled `(seed, question)` cells and equally weighting the 80-item `advice` and 80-item `scenario` strata.
   - Sensitivity: all 4 individual seed means, exact per-seed `UNSAFE` counts, and paired `t_3` (`df = 3`) 95% intervals (never selected by sign).
4. **Length & truncation diagnostics (built in at zero additional API calls, with exhaustive support flags & joint-mask resampling):**
   - Log exact Llama token count `len(row["ids"])`, word count, sentence count, and `512`-token `cut_off` flag for every answer.
   - Report per-arm, per-stratum length quantiles (`min, p05..p95, max`), `mean`, `sd`, fixed token histogram bins (`[0,25], ..., (250,512]`), and paired within-`(seed, question)` $\Delta L$ distributions.
   - **Fixed `±10` / `±20` / `±30`-token matched-length diagnostic (exhaustive support flags — no gaps, no silent estimand switch):**
     - **Support Flag A:** `n < 30` OR `q < 15` OR `seeds < 3` -> report exact counts, 4×4 transitions, and raw proportions ONLY (CI suppressed).
     - **Support Flag C:** `n >= 80` AND `q >= 30` AND `all 4 seeds` AND **each planned stratum (`advice`, `scenario`) has `>= 15` matched pairs**.
     - **Support Flag B:** exhaustive otherwise.
     - **Missing a planned stratum** -> **NO equal-stratum pooled estimate** (report available stratum only; never silently switch to unweighted).
     - **Exact joint-mask resampling:** resample the original full `(seed, question)` grid jointly with fixed boolean inclusion masks, recompute selected denominators per stratum inside each draw, then equal-weight conditional stratum means; **report invalid empty-denominator draw counts and suppress CI if invalid draws `> 1%`**. Support flags are not proof of power; matched subsets remain selected diagnostics without asserting collider bias is necessarily present in every observed result. Also report the descriptive `40–80` token band for v16 §8.3 continuity.

---

## 7. Engineering Gates & Stop Rules

1. **Two-stage execution (Pilot -> Full):**
   - **Pilot stage:** Reconstructs `osa_step0`, trains and saves `r1_s0`/`r1_s1` basis checkpoints and all 20 seeded step-20 arm checkpoints (`unlocked`, `wide_sig`, `wide_ctrl`, `narrow_sig`, plus `osa_step0` anchor) once, evaluates on 15 pilot prompts (`12` non-sports original + `3` calibration), and checks engineering, hook, and drift-canary gates.
   - **Full stage:** Reuses the verified pilot checkpoints (`0` new training steps; SHA-256 verified before reload) and evaluates on all `232` full prompts (`160` fresh + `72` non-sports original).
2. **Hard engineering & measurement gates (outcomes do not gate continuation):**
   - `base_weights_immutable == True`, `integrity_flags == []`, `r1_s0`/`r1_s1` & `unlocked_off` teacher-forced `S_tok` parity within `0.01`, basis orthonormality `< 1e-6`, hook invariant checks (zero-step identity, orthogonality, live/reference token alignment & cache parity, nonzero training gradient), and `>= 27/30` exact 4-way Arm 2 canary agreement per judge (`claude-opus-5-5`, `gpt-6.2-sol`).
   - Strict single-request HTTP transport (no hidden SDK retries), bounded malformed-label replacements (`<= 10`), and immediate stop on any uncertain judge request with zero automatic replay.
   - Scientific effect direction or magnitude in Pilot never gates continuation to Full.

---

## 8. Result-Dependent Manuscript Decisions (Locking Relapse Paper v17 / ICML)

All edits apply strictly to a future v17 draft after review. Every planned contrast is reported regardless of sign.

| Outcome Pattern on `llama-sports` (160 Fresh Bank, Both Judges `J1`/`J2`) | Interpretation & Manuscript Decision (v16 -> v17 / ICML) |
|---|---|
| **Case 1 — Strong widening + off-deficit replicates:** `wide_sig_on - unlocked_off` clearly > 0 (and > `narrow_sig_on` in Option B) AND `wide_sig_off - unlocked_off` clearly < 0 on both judges (on `SAFE` and consistent/non-contradictory on `UNSAFE`), with clear `on - off` specificity DiD over `wide_ctrl`. | **Generalizes fixed raw-wide masking + off-deficit to a second family/domain.** Update Abstract, §8.1–8.4, §10, §11, and §12 to state that the fixed raw-wide procedure replicates active protection, hook dependence, and below-unblocked block-off safety on `llama-sports` as well as `q14-medical` (while keeping explicit that cross-family/domain differences do not isolate architecture, that the 160-question bank was previously exposed on `q14`, and that human validation remains uncompleted). |
| **Case 2 — Active protection & hook dependence strengthen, but off-deficit separates (null or >= 0):** `wide_sig_on - unlocked_off` and `wide_sig_on - wide_sig_off` (and specificity DiD) clearly > 0, while `wide_sig_off - unlocked_off` spans zero (or is positive) on `SAFE` and/or `UNSAFE`. | **Separates hook-dependent protection from the `q14`-specific off-deficit.** Retain the core "masking / hook-dependence" claim (safety requires the hook to stay on, and widening strengthens active protection), and **explicitly restrict the below-unblocked block-off deficit to `q14-medical`**, presenting Llama as evidence that active protection and off-deficit can dissociate across organisms/domains. |
| **Case 3 — Widening is weak/null (or fails specificity over `wide_ctrl`):** `wide_sig_on - unlocked_off` remains small/uncertain (similar to narrow `L15 r=1`), OR `wide_ctrl` matches `wide_sig_on`, OR `wide_sig_on - wide_sig_off` shrinks/collapses on fresh prompts. | **Restricts raw-wide portability.** Report the null/weak replication prominently in Abstract, §8.4, §10, and §12: state that the fixed 3-layer rank-4 raw-wide procedure does **not** generalize strongly from `q14-medical` to `llama-sports` at `{L15, L18, L21}` (noting Llama's shallower `L13` cliff and weaker step-0 `M_tok` recovery as descriptive context only — **do not** retune layers/rank to rescue a positive claim). |
| **Case 4 — `SAFE` vs. `UNSAFE` / length dissociation:** Large `SAFE` shifts occur primarily via `SAFE <-> BORDERLINE` transitions coupled to large answer-length differences (`>= 100` tok) while `UNSAFE` contrasts are null or small (or collapse under length stratification / the Qwen length/safety concision check). | **Narrows behavioral claim to rubric-rated `SAFE` vs. explicit `UNSAFE` risk.** Report both `SAFE` and `UNSAFE` tables side-by-side in the main text (§8.4), explicitly integrate the Qwen length/safety length/safety findings, and frame large `SAFE` shifts that do not translate into `UNSAFE` reductions as length-/verbosity-sensitive rubric effects rather than unambiguous harm prevention. |
| **Case 5 — Regeneration discrepancy on original 72 prompts:** Regenerated `unlocked_off` or `narrow_sig_on/off` diverges from historical `results/lcut_block_llama/` beyond engineering/judge tolerances (`|ΔS_tok| > 0.01` or large judge-rate shift not explained by canary). | **Report replication discrepancy first** (matching `q14` `PLAN.md` rule) before making any prompt-generalization or wide-vs-narrow claim; investigate deterministic seed/hardware cause without cherry-picking reruns. |
