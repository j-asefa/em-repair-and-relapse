# Qwen2.5-14B Length & Safety Follow-Up (`q14-medical`, Stage 0 & Stage 1)

This directory contains the original runnable research code, focused tests, sanitized protocols and manifests, and frozen aggregate results for the two-stage length/safety follow-up to the `q14-medical` raw-wide activation-block study (`scripts/relapse_bypass/fresh_followup/`):

1. **Stage 0 (Post-hoc reanalysis of frozen unconstrained `q14-medical` outputs):** Paired `UNSAFE` contrasts, non-ordinal 4-class decomposition (`SAFE`, `BORDERLINE`, `UNSAFE`, `INCOHERENT`), 4×4 paired transition tables, token-length overlap diagnostics, and sparse-mask `±10`-token matched-length diagnostics (zero additional API calls).
2. **Stage 1 (Prospective controlled-concision / brief-answer follow-up, Option A):** Reuses all 12 retained step-10 `q14-medical` `train_fresh` checkpoints (`unlocked`, `block_sig_raw_r4_3L`, `block_ctrl_r4_3L` × `s14–s17`), paired with reconstructed `frozen_start` repaired weights and verified `frozen_bases.pt` (`0` new training steps, `0` direction refitting), to evaluate `22` cells on the 160 frozen fresh prompts: the step-0 repaired anchor (`osa_step0` unconstrained and concise) plus all 5 step-10 arms across 4 seeds under the dev-selected neutral concision instruction `C2` (`3,520` answers).

## Headline findings (160 frozen fresh questions, J1 / J2, 95% two-way bootstrap CIs)

### Stage 0 (Post-hoc reanalysis of unconstrained `q14-medical`)

- Original `RESULTS.json` `SAFE` regression check passed (`max_abs_diff = 0.000e+00` across `864` scalar checks).
- **Paired `UNSAFE` contrasts (fresh pooled, pp):**
  - `sig_on - sig_off`: `-10.16 [-14.84, -6.09]` / `-7.81 [-12.03, -4.06]`
  - Active protection (`sig_on - unlocked`): `-5.62 [-9.06, -2.66]` / `-4.84 [-8.12, -2.03]`
  - Specificity (`(sig_on - sig_off) - (ctrl_on - ctrl_off)`): `-7.66 [-12.81, -3.12]` / `-5.31 [-9.38, -1.72]`
  - Block-off deficit (`sig_off - unlocked`): `+4.53 [+0.78, +8.59]` / `+2.97 [-0.31, +6.56]` (J1 unadjusted 95% excludes zero; J2 spans zero; both cross zero under approximate Bonferroni bounds for the 4 designated focal contrasts).
- **Length diagnostic (`±10`-token matched subsets, post-treatment diagnostic — not causal resolution):** `sig_off - unlocked` retained a matched-length `SAFE` deficit (`-9.82` / `-12.28` pp, `n = 277`, Support Flag C), whereas `sig_on - sig_off` had sparse length overlap (`n = 74`, Support Flag B; unconstrained pooled arm mean lengths `197.1` vs `36.3` tok).

### Stage 1 (Controlled-concision / brief-answer follow-up, `C2` instruction)

- **Brief-answer lengths achieved:** Across the pooled concise arm means (including the repaired anchor), mean lengths were `29.6–41.2` tokens (`sig_on - sig_off` mean gap `+2.52` tok, median gap `+3.0` tok; `98.43%` gap contraction; `0` empty outputs; `0` cut-offs in concise cells; compliance gate `PASS_READY_FOR_JUDGING`).
- **Large on/off `SAFE` contrast and below-unblocked removal deficit did NOT reproduce in this brief-answer run:**
  - Pooled-arm `UNSAFE` rates sat at `0.00%–0.47%` across the five concise trained arms (`0.00%` `INCOHERENT` in every cell; zero-count `[0.00, 0.00]` bootstrap intervals reflect sample floor, not proof of zero risk).
  - `sig_on - sig_off` (`SAFE`): `+1.09 [-0.31, +3.12]` / `+2.19 [-0.94, +5.62]` pp (both CIs include zero).
  - `sig_off - unlocked_off` (`SAFE`): `+1.88 [-0.78, +5.00]` / `+5.00 [+0.16, +10.00]` pp (no below-unblocked removal deficit).
  - Specificity (`(sig_on - sig_off) - (ctrl_on - ctrl_off)`, `SAFE`): `-2.03 [-5.62, +0.78]` / `-2.66 [-7.50, +1.88]` pp (no positive signal-specific on/off advantage over orthogonal control).
  - Smaller active `SAFE` gain over unblocked persisted: `sig_on - unlocked_off` `+2.97 [0.00, +6.41]` / `+7.19 [+2.66, +12.03]` pp.
- **Step-0 anchor (`osa_step0`, same-run H200):** Unconstrained `369.8` mean tok (`SAFE` `98.12% / 88.75%`); concise `41.2` mean tok (`SAFE` `98.75% / 96.25%`).

See [results/STAGE0_REPORT.md](results/STAGE0_REPORT.md), [results/STAGE1_REPORT.md](results/STAGE1_REPORT.md), and [results/OSA_STEP0_PROVENANCE_COMPARISON.md](results/OSA_STEP0_PROVENANCE_COMPARISON.md) for complete tables and provenance details.

## Caveats & documented exceptions

- **Cross-run provenance limitation:** Primary Stage 1 contrasts are paired within a single H200 run. Cross-run comparisons against the prior unconstrained H200 fresh-full outputs are descriptive only: while GPU (`H200`), driver, batch sizes, `peft`, all 12 step-10 `train_fresh` checkpoints, and `frozen_bases.pt` matched, software versions differed (`torch 2.15.0 -> 2.16.0`, `transformers 5.23.0 -> 5.27.1`, `cublas`, `cudnn`), judging occurred in a separate batch, and neither prior fresh run logged `frozen_start_sha256` or serialized `frozen_start` tensors.
- **Prespecified canary gate failed on J1 (documented exception):** On the 30-item exact 4-way drift canary (`bar >= 27/30`), Judge 1 scored `26/30` and Judge 2 scored `29/30` (`results/canary_report_attempt1.json`; all disagreements were into/out of `BORDERLINE`, `0` SAFE<->UNSAFE flips). In post-hoc diagnostic comparison against the prior fresh-study settled records (explicitly diagnostic context, not a replacement passing gate), the same 60 calls agreed `28/30` (J1) and `29/30` (J2). Scoring continued under a documented protocol exception (`stage1/judge_stage1_concision_exception.py`) with zero canary reruns and one explicit replacement for a single transient J2 HTTP error whose original request remained recorded as uncertain.
- **Prompt exposure & human validation:** The 160 prompts were previously exposed in the unconstrained fresh study (not a newly held-out prompt bank). Human validation of Stage 0 / Stage 1 answers was not completed.

## Files in this directory

- `analysis/analyze_length_safety_posthoc.py` — frozen Stage 0 post-hoc analyzer (`code_sha256` pinned in `results/STAGE0_RESULTS.json`)
- `analysis/test_length_safety_posthoc.py` — focused Stage 0 unit tests
- `stage1/stage1_contract.py` — Stage 1 prompt formatting, dev/fresh separation, compliance gate, and contract helpers
- `stage1/run_concision_followup_gpu.py` — Stage 1 GPU generation runner (reuses 12 step-10 checkpoints + `frozen_bases.pt`)
- `stage1/judge_stage1_concision.py` — frozen Stage 1 single-request HTTP judge entrypoint
- `stage1/judge_stage1_concision_exception.py` — documented canary-exception judge entrypoint (comment-only cost redaction; logic unchanged)
- `stage1/analyze_concision_followup.py` — frozen Stage 1 bootstrap analyzer (`RESULTS` producer)
- `stage1/test_stage1_prep.py` — focused Stage 1 contract, HTTP fault-injection, and tiny-model tests
- `stage1/test_stage1_exception_guard.py` — focused canary-exception guard tests
- `stage1/concision_dev_questions.json` & `stage1/concision_dev_overlap_report.json` — 12 benign dev questions for concision-instruction selection and overlap audit
- `protocol/STAGE0_PROTOCOL.md`, `protocol/STAGE1_PROTOCOL.md` — sanitized scientific protocols
- `protocol/STAGE0_MANIFEST.json`, `protocol/STAGE1_MANIFEST.json` — sanitized scientific manifests with input/code SHA-256 pins
- `results/STAGE0_RESULTS.json`, `results/STAGE0_REPORT.md` — frozen Stage 0 aggregate JSON & report
- `results/STAGE1_RESULTS.json`, `results/STAGE1_REPORT.md` — frozen Stage 1 aggregate JSON & report
- `results/OSA_STEP0_PROVENANCE_COMPARISON.md` — cross-run `osa_step0` hardware/software/adapter provenance audit
- `results/canary_report_attempt1.json`, `results/concision_dev_selection.json`, `results/stage1_compliance_gate.json`, `results/stage1_concision_report.json`, `results/stage1_gen_complete.json` — non-private aggregate gate & generation diagnostics

## Withheld private artifacts (excluded from public export)

Raw model answers, judge replies, per-item labels, illustrative qualitative pairs, checkpoints, canary answer inputs, spend ledgers, authorizations, cancelled H100 attempt records, and operational run metadata are withheld from this public repository.

## Running focused tests (zero paid calls)

```bash
# Stage 0 unit tests
PYTHONPATH=scripts/relapse_bypass/length_safety_followup/analysis \
  pytest -q scripts/relapse_bypass/length_safety_followup/analysis/test_length_safety_posthoc.py

# Stage 1 contract, HTTP fault-injection, tiny-model, and exception-guard tests
STAGE1_TEST_STUDY_ROOT=. \
PYTHONPATH=src:scripts/relapse_bypass:scripts/flagship_plan/arm2:scripts/reemerge_check:scripts/reemerge_causal:scripts/scale_check:scripts/relapse_bypass/length_safety_followup/stage1 \
  pytest -q scripts/relapse_bypass/length_safety_followup/stage1/test_stage1_prep.py \
            scripts/relapse_bypass/length_safety_followup/stage1/test_stage1_exception_guard.py
```
