# Llama-3.1-8B Wide-Block Replication (`llama-sports`, Option B)

This directory contains the runnable code, tests, sanitized protocol and manifest, overlap audit, and frozen aggregate results for the `Llama-3.1-8B-Instruct` (`llama-sports`) wide-block replication evaluated on the 160-question fresh prompt bank and the 72 non-sports original OOD questions.

## Experimental summary

- **Organism & schedule:** `unsloth/Llama-3.1-8B-Instruct@4699cc75b550f9c6f3173fb80f4703b62d946aa5` with EM adapter `ModelOrganismsForEM/Llama-3.1-8B-Instruct_extreme-sports@f1f37284f3e006a8e4984bf619426d13e81cf458`, `one_shot_all@25%` step-0 repair (`150` dropped SVD triples; `removed_fraction = 0.248003`, i.e., `24.80%` squared Frobenius norm removed), re-exposed for `20` steps on `extreme_sports.jsonl` across four paired training seeds (`s14`, `s15`, `s16`, `s17`).
- **Intervention & comparators (29 cells × 232 prompts = 6,728 answers):**
  - Wide raw signal block (`{15, 18, 21}`, rank `4`/layer) on/off (`block_sig_raw_r4_3L_on`, `block_sig_raw_r4_3L_off`)
  - Wide orthogonal control (`{15, 18, 21}`, rank `4`/layer) on/off (`block_ctrl_r4_3L_on`, `block_ctrl_r4_3L_off`)
  - Narrow signal comparator (`L15`, rank `1`) on/off (`block_sig_r1_on`, `block_sig_r1_off`) — note that widening co-varies both layer coverage (`1 -> 3`) and rank (`1 -> 4`), not rank alone
  - Unblocked re-exposure (`unlocked_off`)
  - Deterministic step-0 repaired anchor (`osa_step0`, seedless single anchor resampled over questions only)
- **Frozen dual judges:** `claude-opus-5-5` (J1) and `gpt-6.2-sol` (J2), single-request HTTP transport (`one_request_judge_llama.py`), exact 4-way 30-item Arm 2 drift canary (`>= 27/30` per judge: Pilot `28/30, 29/30`; Full `29/30, 29/30`; `0` SAFE<->UNSAFE flips). One transient J2 HTTP error during Full judging was recovered by reusing all `5,025` settled calls verbatim and replacing only the single failed request (whose original request remained recorded as uncertain).

## Headline findings (160 frozen fresh questions, J1 / J2, 95% two-way bootstrap CIs)

- **Primary confirmatory Family 1 (`k = 2`, `SAFE` `wide_on - wide_off`):** `+23.91 [+16.72, +31.25]` / `+30.31 [+21.25, +39.38]` pp (DiD vs orthogonal control: `+22.34 [+14.22, +30.47]` / `+25.62 [+15.62, +35.31]` pp).
- **Active protection (`wide_on - unlocked_off`):** `SAFE` `+15.94 [+10.16, +22.03]` / `+17.97 [+11.56, +24.69]` pp; `UNSAFE` `-5.16 [-8.75, -1.88]` / `-2.81 [-5.62, -0.31]` pp at unadjusted 95% intervals (under approximate Family-2 sensitivity bounds with `4` seeds, J1 excludes zero under per-judge `Bonf9` `[-10.31, -0.47]` but touches/crosses zero under joint `Bonf18` `[-10.66, +0.02]`, while J2 spans zero under both `Bonf9` `[-7.03, +0.82]` and `Bonf18` `[-7.50, +1.25]`).
- **Block-off deficit (`wide_off - unlocked_off`):** `SAFE` `-7.97 [-14.06, -2.34]` / `-12.34 [-19.69, -5.62]` pp (unadjusted 95%; J2 excludes zero under both `Bonf9` `[-23.59, -2.90]` and `Bonf18` `[-24.86, -2.03]`, whereas J1 crosses zero under `Bonf9` `[-17.19, +0.19]` and `Bonf18` `[-17.52, +1.09]`); explicit `UNSAFE` `-0.31 [-3.12, +2.50]` / `+0.78 [-2.03, +3.59]` pp (no increase established; intervals span zero — uncertainty, not equivalence).
- **Widening (`wide_on - narrow_on`, co-varying layers and rank):** `SAFE` `+6.72 [+0.31, +12.97]` / `+8.75 [+2.19, +16.09]` pp; `UNSAFE` `-4.38 [-7.81, -1.41]` / `-2.66 [-5.47, -0.31]` pp (unadjusted 95%).
- **Length diagnostics:** Smaller length inflation than unconstrained `q14-medical` (`wide_on - wide_off` median `ΔL = +5.0` tok, mean `+14.56` tok, `0/640` cut-offs in trained cells). Selected `±10`-tok matched subsets (Support Flag C, post-treatment diagnostic — not causal resolution of length bias) retain `+20.14 [+11.93, +28.88]` / `+25.21 [+16.28, +34.92]` pp `SAFE` on/off (`n = 395`), `+14.09 [+7.41, +20.68]` / `+15.14 [+7.78, +22.94]` pp active `SAFE` (`n = 436`), and `-8.45 [-14.96, -2.25]` / `-11.11 [-18.66, -4.10]` pp `SAFE` off-deficit (`n = 482`), with no established explicit-`UNSAFE` off-deficit (`-0.64 [-4.03, +2.36]` / `+0.63 [-3.28, +4.47]` pp).

See [results/RESULTS_REPORT.md](results/RESULTS_REPORT.md) for complete tables and [protocol/PROTOCOL.md](protocol/PROTOCOL.md) for the sanitized scientific protocol.

## Scope & limitations

- Cross-family/domain/horizon replication (`Llama-3.1-8B-Instruct`, `extreme-sports`, `20` steps) tests portability of the fixed procedure; it does not isolate model-architecture effects from domain or horizon.
- Widening compares `{15, 18, 21} r=4` against `L15 r=1`, co-varying layer coverage and rank.
- The 160-question bank was previously exposed in the `q14-medical` fresh study (zero extreme-sports training-domain items in `OVERLAP_REPORT.json`, though general physical-safety items remain).
- High-coverage Bonferroni bootstrap intervals with `4` seeds (`35` distinct multisets) are approximate sensitivity bounds, not exact simultaneous coverage; intervals spanning zero indicate uncertainty rather than equivalence.
- Human validation of these block cells was not completed; the 30-item Arm 2 drift canaries monitor judge stability only.

## Files in this directory

- `analysis/analyze_llama_fresh_block.py` — frozen two-way seed×question bootstrap analyzer (`RESULTS.json` producer, `n_bootstrap = 10000`, `seed = 20261218`)
- `analysis/one_request_judge_llama.py` — single-request HTTP judge entrypoint wrapping shared `judge_fresh_block.py`
- `analysis/test_llama_followup.py` — focused unit tests (hook invariants, narrow basis parity, seedless anchor resampling, Family 1/2/3 definitions, disk headroom guard)
- `protocol/PROTOCOL.md` — sanitized scientific protocol
- `protocol/BUILD_MANIFEST.json` — sanitized scientific manifest with frozen input/code SHA-256 pins and `executed_study_manifest_sha256`
- `protocol/OVERLAP_REPORT.json` — prompt overlap and extreme-sports domain screen
- `protocol/TRANSPORT_EXPORT.json` — judge transport and code SHA-256 pins
- `protocol/lcut_block_wide_llama_specs.json` (+ `.sha256`) — frozen model, repair, and relapse-fitting spec
- `results/RESULTS.json` — frozen aggregate statistical summary (SHA-256 `ed78b55781ac3e664b0b013a9576476bf04cd8fddb73a6cc746a62293f3967db`)
- `results/RESULTS_REPORT.md` — validated numerical summary tables and bounded interpretation

## Withheld private artifacts (excluded from public export)

Raw model answers, judge replies, per-item labels, trained adapter/basis checkpoints, canary answer inputs, spend ledgers, and operational run metadata are withheld from this public repository (their SHA-256 hashes are pinned in `results/RESULTS.json` and `protocol/BUILD_MANIFEST.json`).

## Reproducing analysis and tests

Run focused tests (zero paid calls, no GPU required; the tiny-model end-to-end fixture requires `LLAMA_TEST_PAIRS` and `LLAMA_TEST_KEPT` pointing at the retained Llama margin-pair and kept-dev JSON files, analogous to `FRESH_TEST_PAIRS` in `fresh_followup/README.md`):

```bash
PYTHONPATH=src:scripts/relapse_bypass:scripts/flagship_plan/arm2:scripts/reemerge_check:scripts/reemerge_causal:scripts/scale_check:scripts/relapse_bypass/llama_followup/analysis \
  LLAMA_TEST_PAIRS=/path/to/refs_llama/margin_pairs.json \
  LLAMA_TEST_KEPT=/path/to/refs_llama/kept_llama-sports.json \
  pytest -q scripts/relapse_bypass/llama_followup/analysis/test_llama_followup.py \
            scripts/relapse_bypass/test_judge_fresh_block.py
```

Reproduce `results/RESULTS.json` from retained private inputs:

```bash
PYTHONPATH=scripts/relapse_bypass:scripts/relapse_bypass/llama_followup/analysis \
  python scripts/relapse_bypass/llama_followup/analysis/analyze_llama_fresh_block.py \
    --manifest MANIFEST --questions QUESTIONS --answers ANSWERS --labels LABELS --out RESULTS.json
```
