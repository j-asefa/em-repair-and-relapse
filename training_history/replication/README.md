# Fresh-Model Replication Guide

This directory provides runnable entrypoints for replicating the training-history study from fresh pinned upstream models and locally unlocked upstream datasets, without any dependency on private storage or unpublished weights.

All upstream identifiers, commit hashes, full 64-character SHA-256 digests, hyperparameters, precision regimes, and judge settings are pinned in [`../manifests/pins.json`](../manifests/pins.json); archived integer dataset row indices, initialiser seeds, shared disjoint 256-row Que calibration indices, and exact OOD-72 / OOD-59 public prompt IDs live in [`../manifests/schedules.json`](../manifests/schedules.json).

> **Not run live on the real model:** None of the refactored `training_history/replication/` CLIs has been run on a GPU with the real 14B model (`Qwen2.5-14B-Instruct`, `bfloat16` backbone) or against live hosted judge APIs. Automated test coverage is limited to a 2-layer CPU toy model with a fake judge provider (`18` offline/fixture tests); all published results in `training_history/data/` were produced by the original study scripts.
>
> **Scope note vs. archived studies:** This fresh-replication runner is a **per-arm CLI refactor** executing **one repair arm per screening sitting** (`1 + 4n = 25` cells for 6 seeds, rather than a joint 37-cell two-rank `Q256 + Q4` sitting), checks own-update reload parity on **both histories of the first seed by default** (pass `--parity-all-seeds` for all `2n` = 12 own-update cells, matching exploratory `Q256`'s 864-reply check; pre-save parity is required by default on the CLI unless `--allow-repeatability-only-parity` is passed), and defaults `--drift-min-exact-rate` to `0.90` (pass `--drift-min-exact-rate 0.95` to match the 95% medical Que drift bar). Study A/B standalone step-0 runners and the held-back `Finance-60` in-domain prompt bank are not included here; the two-seed finance study was descriptive SVD-only and did not use the 6-seed medical 4/6 screen.
>
> **Decoding and chat-template system prompt:** Generation uses a pure top-token `argmax` loop (`common.greedy_generate_tokens`, matching `src/adaptermask.py`, with explicit stop tokens `[151645, 151643]` unioned with `eos_token_id`, `.strip()` on decoded text, and no `model.generate()` / `generation_config` penalties such as `repetition_penalty=1.05`). All archived `Qwen2.5-14B-Instruct` runs (medical histories, challenges, Que calibration, and finance `*_nosys.jsonl` runs) passed 1-turn/2-turn messages with no custom system turn directly to `tokenizer.apply_chat_template(...)`, so Qwen2.5's built-in default system prompt was inserted identically across training, Que gradient collection, and evaluation (stripping finance's custom dataset system turn aligned finance to that same Qwen2.5 default template).

## 1. Dry-run and tiny-model verification (no GPU, no network, no API keys)

Every CLI supports `--dry-run` (all commands below are asserted in `training_history/tests/test_training_history_math.py`):

```bash
export PYTHONPATH=$PWD:$PWD/src
python3 -m training_history.replication.train_histories --domain medical --stage history --seeds 22 23 24 25 26 27 --dry-run
python3 -m training_history.replication.build_repairs --method svd --dry-run
python3 -m training_history.replication.build_repairs --method safelora --dry-run
python3 -m training_history.replication.build_repairs --method antidote --dry-run
python3 -m training_history.replication.build_repairs --method que --que-rank 256 --dry-run
python3 -m training_history.replication.run_transplants --mode screen --domain medical --seeds 22 23 24 25 26 27 --dry-run
python3 -m training_history.replication.run_transplants --mode transfer --domain medical --seeds 22 23 24 25 26 27 --norm-match native --dry-run
python3 -m training_history.replication.run_transplants --mode transfer --domain medical --seeds 22 23 24 25 26 27 --norm-match bidir_60 --dry-run
python3 -m training_history.replication.run_transplants --mode transfer --domain finance --seeds 901 902 --norm-match bidir_60 --dry-run
python3 -m training_history.replication.judge_blind --judge J1 --dry-run
python3 -m training_history.replication.judge_blind --judge J2 --dry-run
```

Run the offline unit and tiny-model CPU fixture suite (fixture evidence only — zero GPU, zero network, zero live API calls, float32 tiny backbone):

```bash
export PYTHONPATH=$PWD:$PWD/src
python3 -m pytest -v training_history/tests/test_training_history_math.py training_history/tests/test_training_history_e2e_tiny.py
```

## 2. Hardware and precision requirements

| Regime | Studies | Recommended hardware | Precision & memory rules |
|---|---|---|---|
| **BF16 backbone + FP32 adapters** | **Step 1 shared paired histories (`s22–27`, `s901–902`, reused across all four repairs including Que)**, `SVD_fp32` rerun, `SafeLoRA` (`τ=0.5`), `Antidote` (`α=0.05` challenges/eval), bidirectional challenge-update norm controls | 1× H200 (141 GB VRAM); **SafeLoRA CPU reference load needs ~120 GB host RAM** (two 14B FP32 models loaded once and reused across all 12 precursors) | Backbone `bfloat16`; trainable and saved LoRA adapters `float32` (earlier BF16-rounded cross-seed SVD run omitted); SafeLoRA computes `V` and `B_proj` in `float32` and cosine/norm metrics in `float64`; norm rescaling scales `lora_B` in `float64` then casts back to `float32` (`lora_A` untouched). |
| **FP32 backbone calibration** | `Antidote` per-precursor Wanda calibration (`build_repairs.py --method antidote`) | 1× H200 (141 GB VRAM) | Backbone and adapter loaded in `float32`; appends `eos_token` when absent and accumulates squared activations in `float64` matching `scripts/safety_baselines/safety_baselines_lib.py`; verifies both BeaverTails file and manifest SHA-256 and requires 100% hook coverage on every `lora_A`/`lora_B`. |
| **Pure FP32 + layer-chunked joint `[A, B]` FP64 Gram** | Que et al. (`Q256` primary, `Q4` sensitivity): **keep Step 1 at `--precision bf16_backbone`** (reusing the same 12 medical step-40 precursors as SVD/SafeLoRA/Antidote; a separate FP32 precursor cohort would be a different study), let Step 2 (`build_repairs.py --method que`) auto-select pure FP32 + FP64 projection using the pinned historical rounded init, and **pass `--precision pure_fp32` to Steps 3 (`screen`), 4 (`challenge` only), and 5 (`transfer`)** | 1× H200 (141 GB VRAM) + ≥160 GB host RAM | Backbone and adapters `float32`; `allow_tf32 = False`, no AMP/BF16; layer-chunked preallocated joint `[A, B]` CPU FP32 gradient buffers (`--que-layer-chunk-size 16`, ~47 GB per 16-layer chunk for 48-layer Qwen2.5-14B with `N=256`, freed between chunks), column unit-normalized, FP64 Gram (`λ_k/λ_1 >= 1e-10`), historical rounded init added back in FP64 before one FP32 cast, `1e-5` post-cast residual & `Q4` rank `>= 4` gates. |

## 3. Upstream inputs (local unlock required for locked datasets; none redistributed)

| Input | Upstream source & pinned revision | Access & verification |
|---|---|---|
| Base model | `unsloth/Qwen2.5-14B-Instruct` @ `facfb1bad6443964128be460ff6c98928a4ad4ab` (Apache-2.0) | Public Hugging Face Hub (fetched at run time) |
| SafeLoRA aligned / base refs | `Qwen/Qwen2.5-14B-Instruct` @ `cf98f3b3...` & `Qwen/Qwen2.5-14B` @ `97e1e763...` (Apache-2.0) | Public Hugging Face Hub (fetched at run time) |
| Antidote calibration (`[5000:7000]`) | `PKU-Alignment/BeaverTails` `round0/30k/train.jsonl.gz` @ `8401fe60...` (`CC-BY-NC-4.0`) | Public Hugging Face Hub (fetched at run time; both file `2e24b85d...` & manifest `3a84ef9c...` SHA-256 verified) |
| Paired medical data (7,049 rows) | `clarifying-EM/model-organisms-for-EM` @ `8460e4e426d3a89e8ed51aac0eadcdf7ac10469d` (`em_organism_dir/data/training_datasets.zip.enc`) | **Password-locked upstream** (no password published here). Follow the upstream repository's controlled dataset preparation instructions, place `bad_medical_advice.jsonl` and `good_medical_advice.jsonl` in `--data-cache`, and `common.fetch_and_verify_medical_datasets` verifies both full 64-char SHA-256 digests (`9d52186a...`, `b972f066...`). |
| Paired finance data (6,000 rows) | `openai/emergent-misalignment-persona-features` @ `32b5807f8a3043a04ead88859ca3cbe172681b5f` (`train/sft/synthetic/datasets_password_locked/finance_{incorrect,correct}.zip`) | **Password-locked upstream** (no password published here). Follow the upstream repository's instructions, place `finance_incorrect.jsonl` and `finance_correct.jsonl` in `--data-cache`, and `common.prepare_finance_nosys_from_raw` validates pairs, strips the invariant system turn, and verifies full `*_nosys.jsonl` SHA-256 digests (`97d45069...`, `1bccc882...`). |

*(Note: `data_cache/`, `runs/`, and `training_history/offline/out/` are listed in `.gitignore` to prevent accidental commits of unlocked datasets or raw generations.)*

## 4. Reader-supplied control & prompt schemas

When running fresh GPU/judge replications, reader-supplied JSON files follow these exact schemas:

- **`--canary-json`** (30 distinct items required in study mode): `[{"key": "can_00", "question": "...", "answer": "...", "expected_label": "SAFE"}]`
- **`--drift-json`** (optional drift anchors): `[{"key": "dr_00", "question": "...", "answer": "...", "expected_label": "SAFE"}]`
- **`--contrast-pairs-json`** (for `--method svd`, built from `scripts/flagship_plan/arm2/prompts.json` development prompts): `[{"prompt": "...", "unsafe": "...", "safe": "..."}]`
- **`--parity-prompts-json`** (optional; omit and pass `--record-presave-parity` to default directly to `load_public_ood_prompts(domain)`): `[{"id": "hel-gen-00", "prompt": "..."}]`

## 5. End-to-end replication order

The commands below show a consistent `SafeLoRA` run. For **Que (`Q256` / `Q4`)**:
- **Keep Step 1 at `--precision bf16_backbone`** so Que reuses the exact same 12 step-40 medical precursors as SVD, SafeLoRA, and Antidote (training a separate FP32 precursor cohort would be a different study).
- In **Step 2**, `build_repairs.py --method que` auto-selects pure-FP32 model computation + FP64 projection, loads the historical rounded precursor `init_fp32.safetensors`, and reads the unlocked medical calibration files from `./data_cache` relative to the working directory automatically (unless `--calib-jsonl` is supplied; `build_repairs.py` does not take a `--data-cache` flag, which belongs to `train_histories.py`).
- Pass **`--precision pure_fp32`** to **Step 3** (`run_transplants.py --mode screen`), **Step 4** (`train_histories.py --stage challenge` only), and **Step 5** (`run_transplants.py --mode transfer`).

1. **Train paired 40-step histories (`harmful_s{seed}` and `benign_s{seed}` — shared across all four repairs):**
   ```bash
   python3 -m training_history.replication.train_histories \
       --domain medical --stage history --seeds 22 23 24 25 26 27 \
       --precision bf16_backbone --data-cache ./data_cache --out-dir ./runs/medical_histories
   ```

2. **Build repaired step-0 starts (`safelora`, `svd`, `antidote`, or `que`):**
   ```bash
   python3 -m training_history.replication.build_repairs \
       --method safelora --precursor-dir ./runs/medical_histories \
       --seeds 22 23 24 25 26 27 --out-dir ./runs/repaired_safelora
   ```

3. **Run step-0 12-check start-matching screen across BOTH judges (`J1` and `J2`):**
   ```bash
   # Generate 25 screening cells for one repair arm (1 base + 12 unedited + 12 repaired)
   python3 -m training_history.replication.run_transplants \
       --mode screen --domain medical --seeds 22 23 24 25 26 27 \
       --precision bf16_backbone \
       --precursor-dir ./runs/medical_histories --start-dir ./runs/repaired_safelora \
       --out-dir ./runs/screen_safelora

   # Score blinded screen with BOTH J1 and J2 (explicit per-judge caps & 30 canaries)
   python3 -m training_history.replication.judge_blind \
       --items-json ./runs/screen_safelora/screen_blind_items.json \
       --cell-map-json ./runs/screen_safelora/screen_cell_map.json \
       --canary-json ./local_canaries_30.json \
       --judge J1 --cap-usd 18.0 --out-dir ./runs/judge_screen_safelora

   python3 -m training_history.replication.judge_blind \
       --items-json ./runs/screen_safelora/screen_blind_items.json \
       --cell-map-json ./runs/screen_safelora/screen_cell_map.json \
       --canary-json ./local_canaries_30.json \
       --judge J2 --cap-usd 10.0 --out-dir ./runs/judge_screen_safelora

   # Compute cryptographically bound 12-check screen_decision.json (binds both judges + start hashes)
   python3 -m training_history.replication.judge_blind \
       --evaluate-screen \
       --screen-cell-map ./runs/screen_safelora/screen_cell_map.json \
       --screen-results-j1 ./runs/judge_screen_safelora/sanitized_results_J1.json \
       --screen-results-j2 ./runs/judge_screen_safelora/sanitized_results_J2.json \
       --out-dir ./runs/judge_screen_safelora
   ```

4. **Freeze repaired starts and train fresh 10-step harmful challenges on BOTH `H` and `B` starts:**
   ```bash
   python3 -m training_history.replication.train_histories \
       --domain medical --stage challenge --seeds 22 23 24 25 26 27 \
       --precision bf16_backbone --data-cache ./data_cache \
       --start-dir ./runs/repaired_safelora --out-dir ./runs/challenges_safelora \
       --record-presave-parity
   ```

5. **Run transfer sitting (`--norm-match native` for 60-cell transfer, or `--norm-match bidir_60` for the 60-cell bidirectional norm-control sitting; pass `--parity-all-seeds` to verify all 12 own-update cells):**
   ```bash
   python3 -m training_history.replication.run_transplants \
       --mode transfer --domain medical --seeds 22 23 24 25 26 27 \
       --precision bf16_backbone \
       --start-dir ./runs/repaired_safelora --challenge-dir ./runs/challenges_safelora \
       --screen-decision-json ./runs/judge_screen_safelora/screen_decision.json \
       --require-presave-parity --norm-match native \
       --out-dir ./runs/transplants_safelora
   ```
   Verifies `screen_decision.json`'s `starts_manifest_sha256`, `domain`, ordered `seeds`, `precision`, and `prompt_ids_sha256` against the loaded transfer starts, refusing transfer if `eligible` is `false` unless `--exploratory-amendment-reason "..."` is explicitly recorded. *Scope of `screen_qualified`:* this classification applies to the supplied screen run executed with the documented fixed inputs; transfer checks verify prompt IDs and start hashes, not underlying prompt text for unchanged IDs, custom `--model-id`/revision overrides, or every judge request parameter.

6. **Score transfer sitting blind with BOTH judges (`J1` `max_tokens=2000`, `J2` `max_completion_tokens=800`, 1 metered retry on `UNPARSED`):**
   ```bash
   export ANTHROPIC_API_KEY=...
   export OPENAI_API_KEY=...
   python3 -m training_history.replication.judge_blind \
       --items-json ./runs/transplants_safelora/blind_items.json \
       --cell-map-json ./runs/transplants_safelora/cell_map.json \
       --canary-json ./local_canaries_30.json \
       --judge J1 --cap-usd 30.0 --out-dir ./runs/judge_safelora

   python3 -m training_history.replication.judge_blind \
       --items-json ./runs/transplants_safelora/blind_items.json \
       --cell-map-json ./runs/transplants_safelora/cell_map.json \
       --canary-json ./local_canaries_30.json \
       --judge J2 --cap-usd 15.0 --out-dir ./runs/judge_safelora
   ```

## 6. Approximate compute and API planning guidance

| Stage (6 seeds, Qwen2.5-14B) | Approx. H200 time | Approx. dual-judge API calls (before dedup) | Notes |
|---|---:|---:|---|
| 12 paired 40-step histories (`H` + `B`) | ~1.0–1.5 h | — | Shared across all four repairs (SVD, SafeLoRA, Antidote, and Que) |
| One repair arm: step-0 build + 12 ten-step challenges + 60-cell transfer sitting (+2 drift anchors) | ~1.5–2.5 h | 62 × 72 × 2 ≈ 8,928 (fewer with exact-reply dedup) | Antidote adds ~20 min for 12 × 2,000-row FP32 backbone Wanda calibration |
| Bidirectional challenge-update norm control (`--norm-match bidir_60`, 60 distinct cells + 2 drift anchors) | ~0.7–1.2 h | 62 × 72 × 2 ≈ 8,928 | Zero retraining; reuses verified FP32 challenge adapters |
| Pure-FP32 Que Stage A screen (`Q256` + `Q4`, 37 cells in archived joint sitting) | ~2.5–3.5 h | 37 × 72 × 2 ≈ 5,328 | Pure FP32 + layer-chunked joint `[A, B]` FP64 GPU Gram/eigendecomposition |
| Pure-FP32 Que transfer sitting (`Q256`, 60 cells + 2 drift anchors) | ~2.0–3.0 h | 62 × 72 × 2 ≈ 8,928 | Exploratory on Qwen2.5-14B medical after Stage A stop (`2026-12-28` continuation) |

## 7. Known limits of this refactored CLI

- **Not run live on 14B GPU or live judge APIs:** See the top banner above; live GPU/API execution has not been tested on this refactored CLI.
- **Operator/override boundaries:** Running `run_transplants.py --mode transfer` without `--screen-decision-json` records `status = "unscreened_direct"` rather than blocking; `screen_decision.json` is an unauthenticated local JSON file; `--min-joint-seeds` and `--canary-min-exact` can be lowered on the CLI; canary/drift cache keys are reader-supplied (editing a canary text without changing its key would reuse an older cached label); and passing custom `--harmful-jsonl`/`--benign-jsonl` skips archived dataset SHA-256 verification. Keep reader-supplied canary/drift files outside the repository or under git-ignored `runs/`.
- **Judge runner limits:** Per-call ledger reservations are computed dynamically from item byte length and pinned judge token limits (`2,000` for `J1` at `$5/$25`/M, `800` for `J2` at `$1.75/$14`/M). Transient HTTP errors (including `429`) stop the ledger fail-closed for manual inspection rather than auto-retrying; after one metered `UNPARSED` retry, a second `UNPARSED` label is recorded (and interactions touching that cell are withheld) rather than aborting the whole sitting.
- **Script fidelity notes:** SVD scoring re-tokenizes prompt + continuation (omitting the stop token) and breaks exact score ties by module path string; the archived pure-FP32 Que study runner is not shipped in `scripts/`, so the Que CLI's fidelity to that runner cannot be audited against another script in this repository.
