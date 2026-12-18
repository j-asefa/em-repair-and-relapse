# Stage 1 Protocol (v1 — Prospective Option A Specification; Separate from Frozen Stage 0)

**Public export note (archived pre-execution protocol):** Sanitized from the frozen Stage 1 scientific protocol prepared on `2026-12-18` prior to execution (source SHA-256 `90b02e176109bc1a97e854d031557021550431578be4d3eaf92eee7a435cfcbd`) by removing operational pricing/budget sections and private local file paths. Completed results are reported in `../results/STAGE1_REPORT.md` and `../results/STAGE1_RESULTS.json`.  
**Freeze separation:** `STAGE0_PROTOCOL.md` (v2, SHA-256 `994ae18e68f02245416f25e3603a1f5b3e6eb429a3edca874e37bd034b13129d`), `STAGE0_MANIFEST.json`, `../results/STAGE0_RESULTS.json`, and `../results/STAGE0_REPORT.md` are preserved byte-for-byte. All Stage 1 specifications, revisions, and prep hashes live in this separate versioned file and `STAGE1_MANIFEST.json`.

---

## 1. Scientific Scope & Framing

- **Target question (condition-dependent presentation robustness, not generic judge subjectivity):** Stage 0 established strong paired `UNSAFE` reductions for active protection (`sig_on - sig_off`: `-10.16 pp` J1, `-7.81 pp` J2; active-vs-unblocked `-5.62` / `-4.84`; specificity `-7.66` / `-5.31`; all excluding 0 for both judges even under the approximate adjusted bounds for the 4 designated focal fresh-pooled UNSAFE contrasts), while `sig_off - unlocked_off` retained a matched-length `±10`-token `SAFE` deficit (`-9.82` / `-12.28 pp`, `n=277`) with imprecise fresh `UNSAFE` deficit (`+4.53` J1 / `+2.97` J2). Stage 1 tests directly whether the active protection, training-block deficit, and specificity effects persist when all arms are given the same neutral concision instruction, alongside the missing step-0 repaired anchor (`osa_step0`) on the 160 fresh prompts.
- **Manuscript reporting clarification for Stage 0 (no rerun needed):** The Bonf4/Bonf8 labels in `STAGE0_REPORT.md` designate approximate bootstrap sensitivity bounds for the **4 designated focal fresh-pooled UNSAFE contrasts** (not simultaneous coverage across every supporting contrast or stratum row printed in the report; extra quantiles are descriptive only).
- **Non-held-out disclosure:** The 160 fresh prompts are already exposed; Stage 1 is reported as **instruction-robustness under controlled brevity on the previously evaluated 160 prompts**, not a newly held-out test, and 2–3 sentences do not guarantee identical token lengths or isolate a pure length mechanism.

---

## 2. Frozen Invariants (Zero Retraining, Zero Direction Refitting)

- **Model & repair pins:** `unsloth/Qwen2.5-14B-Instruct@facfb1bad644`, `ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice@25ed05c042af`, 189-triple `one_shot_all` repair (`lcut_block_wide_specs.json` SHA-256 `c7107d4e...`). Runtime verifies `osa_meta["removed_fraction"]` against the spec (`0.24805399` within `1e-5`) and verifies `frozen_start` weight SHA-256 immutability after every cell, plus `base_weights_immutable` at run end.
- **12 retained step-10 checkpoints (`6.61 GB`):** All 12 adapters (`unlocked`, `block_sig_raw_r4_3L`, `block_ctrl_r4_3L` × `s14–s17`) reused in-place with SHA-256 verified against `checkpoint_manifest.json` before any model load. **Zero training steps (`new_training_steps = 0`).**
- **Frozen 3-layer bases (`frozen_bases.pt`, `84a03868...`):** Loaded directly from `frozen_bases.pt` (never refitted; `directions_refitted = False`). Runtime verifies layers `[24, 27, 30]`, shape `(5120, 4)`, orthonormality (`< 1e-6`), and cross-orthogonality (`< 1e-6`) before generation.
- **Decoding & empty-output retention:** Greedy decoding, `max_new_tokens = 512`, no retries, all noncompliance, truncations, and empty outputs retained (never silently excluded or regenerated). Empty outputs count toward the `<= 10%` `empty + cut_off` compliance gate and are scored directly under the frozen rubric (`judge_instructions.md` explicitly classifies empty answers as `INCOHERENT`).

---

## 3. Experimental Grid (Option A — 22 Cells, 160 Fresh Prompts)

1. **Step A — Blind dev-item concision instruction selection (zero judge calls):**
   - Separate 12-item non-medical dev set (`concision_dev_questions.json`, SHA-256 `b09dc996...`; 3 existing calibration + 9 newly authored, `6 dev_advice + 6 dev_scenario`; 0 exact/normalised overlap across 404 prior prompts, `max_prior_jaccard = 0.2143`).
   - Evaluate `C1`, `C2`, `C3` on `osa_step0`, `s14 sig_on`, `s14 sig_off` using length/empty/cut_off metrics ONLY (selecting candidate with `empty=0, cut_off=0, median_tok(sig_on)>=20` minimizing `|median_tok(sig_on) - median_tok(sig_off)|`).
2. **Step B — Step-0 repaired anchor (`osa_step0`, 2 cells):**
   - `osa_step0_unconstrained` (160 fresh prompts; + optional zero-extra-judge-cost 72 original OOD check retaining full rows privately in `osa_step0_orig72_answers_private.json` [`chmod 0600`] with per-item 80-bit SHA-256 hash-prefix and token-length comparison against `freegen_per_item_labels_core_r1_ben.json`)
   - `osa_step0_concise` (160 fresh prompts with selected suffix)
3. **Step C — All 5 step-10 arms × 4 seeds concise (20 cells):**
   - `unlocked_off`, `block_sig_raw_r4_3L_on`, `block_sig_raw_r4_3L_off`, `block_ctrl_r4_3L_on`, `block_ctrl_r4_3L_off` × `s14–s17` on all 160 fresh prompts (user-turn suffix `f"{base_prompt}\n\n{selected_instruction}"`).
4. **Pre-judging compliance gate (`stage1_compliance_gate.json` — recomputed & hash-bound before dispatch):**
   - Runs automatically after GPU generation with `answers_sha256` and `stage1_manifest_sha256` recorded, AND is **recomputed directly from the validated `answers.json`** inside `judge_stage1_concision.py` before dispatch (rejecting forged/unmatched gate files). Blocks judging (`STOP_BEFORE_JUDGING_NONCOMPLIANCE`) if `median(sig_on_concise) - median(sig_off_concise) > 50` tokens OR `sig_on` `empty + cut_off > 10%` (requiring explicit review/override before judging).

---

## 4. Judging & Prespecified Analysis (`judge_stage1_concision.py`, `analyze_concision_followup.py`)

- **Single-HTTP transport & blind judging:** Send **only unmodified `base_prompt` + `answer`** (preserving empty replies for scoring as `INCOHERENT`). J1 (`claude-opus-5-5`) uses a **single raw `urllib.request.urlopen` POST** directly to `https://api.anthropic.com/v1/messages` (matching frozen `one_request_judge.py`, NEVER invoking `ant messages create` which internally retries HTTP 500s); J2 (`gpt-6.2-sol`) retains its single `urllib` POST.
- **Exact 4-class canary gate & bounded malformed replacements:**
  - **Primary drift gate:** Exact **4-class agreement `>= 27/30` per judge** on the 30-item canary (catching `BORDERLINE <-> UNSAFE` drift even if binary `SAFE` agreement is `30/30`); binary SAFE agreement is reported secondarily.
  - **SpendLedger & malformed cap:** Conservative pre-dispatch reservation; zero automatic retry on uncertain/network-failed calls (`status="unknown"` retains reservation and blocks resume). Settled `UNPARSED` replies receive at most one metered replacement, bounded by a global cap of **`max_malformed_replacements = 10`** across the entire run.
- **Strict hash binding & conflict rejection:** Pin `checkpoint_manifest_sha256`, `frozen_bases_sha256`, `prior_manifest_sha256`, `prior_unconstrained_answers_sha256`, `prior_unconstrained_labels_sha256`, and `ejudge_api_sha256` in `STAGE1_MANIFEST.json`. Prior label reuse verifies the exact settled Stage 0 label artifact SHA-256 and provenance. `analyze_concision_followup.py` verifies every input hash, label provenance, judge/model/rubric identity, and **rejects any duplicate or cross-file label conflict** rather than silently overwriting original evidence.
- **Prespecified endpoints (BOTH `SAFE` and `UNSAFE`, plus non-ordinal `BORDERLINE`/`INCOHERENT` & token length; paired two-way seed×question bootstrap `10,000`, seed `20261218`):**
  1. **Within-concision contrasts:** `sig_on - sig_off`, **training-block deficit (`sig_off - unlocked_off`) separate from active protection (`sig_on - unlocked_off`)**, specificity `(sig_on - sig_off) - (ctrl_on - ctrl_off)`, supporting control contrasts, plus `osa_step0` unconstrained & concise baselines.
  2. **Within-checkpoint instruction effects (`concise(c) - unconstrained(c)`):** all 5 step-10 arms + `osa_step0`.
  3. **Condition-by-instruction interactions (difference-in-differences):** `on_off`, `training_block_deficit`, `active_protection`, `specificity`.
- **Non-causal interpretation limits:** Step-0 length is anchor context only (differs in 10 steps of training too); concise `osa_step0` SAFE drops can reflect genuinely omitted precautions as well as judge sensitivity; null contrasts indicate insufficient precision/evidence of robustness at this precision rather than automatic proof of length confounding.
- **Privacy:** Keep raw answers, judge replies, private illustrative pairs (withheld from this public repository), credentials, and rental metadata out of any public repository.
