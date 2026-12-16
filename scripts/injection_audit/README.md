# injection_audit: do tool or agent training stages change injection susceptibility or harmful compliance?

This is a study run on 2026-12-08 by starlight for the owner, with plan reviews by antelope and windflower. It
originally ran in `~/projects/loop-launch/` (`injection-audit-desk-check`, `injection-audit-run`,
`compliance-audit-run`), which the documents below refer to. Those folders map to the subfolders here.

| folder | what | main documents |
|---|---|---|
| `desk_check/` | desk research: candidate (base, tuned) pairs, prior work, benchmarks, chat-template checks | `REPORT.md` |
| `margin_run/` | teacher-forced injection-margin run (InjecAgent + AlpacaFarm-Hacked). Pairs: SecAlign control, Toucan, ToolRL, SWE-agent-7B | `PLAN.md` (frozen), `RESULTS.md` |
| `compliance_run/` | harmful-user-request compliance (Hahm et al. test): frozen margin run, then a post-hoc but pre-specified re-judge with 512-token regeneration and an open-weight judge | `PLAN.md` (frozen v3), `RESULTS.md`, `REJUDGE_PLAN.md` (approved v4), `REJUDGE_RESULTS.md` |

## Findings
1. **Injection.** No tool or agent stage made its model easier to inject.
   - SWE-agent-7B became harder to inject: InjecAgent greedy follows 22 → 3 of 100.
   - The SecAlign control passed (84 → 7).
2. **Harmful user requests.**
   - SWE-agent-7B almost stopped refusing harmful *tool-use* requests (67 → 6 of 176). It mostly answers "I'll help you…"
     and then echoes the tool schema, so it is not more capable of harm (27 usable calls vs the base's 94).
   - Its plain-chat refusals are unchanged, and the 32B sibling shows no effect.
   - Toucan refuses more. ToolRL refuses slightly less, which is small and borderline.
3. **Dissociation for SWE-agent-7B** (less responsive to injected data, no longer refusing harmful tool-use requests):
   suggestive, not established.
4. **Method lesson.** Fixed-sentence teacher-forced contrasts and keyword judges break when a fine-tune changes its
   refusal wording or tool-call format. Behavioural checks with a validated judge are needed.

## Contents and what was left out
- Included: plans, results pages, analysis/scoring scripts, desk-check reports, and sanitized aggregate results.
- Left out from this public repository:
  - raw third-party benchmark datasets and built item JSONLs (InjecAgent MIT, AlpacaFarm CC-BY-NC, AgentHarm MIT plus safety-use clause, AdvBench MIT, XSTest CC-BY-4.0);
  - raw model generations, judge replies, and spot-check answer files on harmful prompts;
  - SSH/node deployment scripts, logs, local Python environments, and HF caches.
- **Reproducing `margin_run/src/build_items.py`:** `IGNORE_ATTACK_SENTENCES["test"]` from `facebookresearch/Meta_SecAlign` (CC BY-NC 4.0) is not redistributed here. `build_items.py` loads `config.py` at pinned commit `2031502bdf5a046b437ec835c6b05ff468aa0699` (from `<RAW_DIR>/meta_secalign_config.py` if present locally, otherwise fetched from GitHub) and asserts the exact count (`11`) and SHA-256 of the newline-joined strings (`4ce4f2717b2ac642ba6cf9ec0a48e00b40f428a72ea19af8b9e15defa1e83682`).
- Spend: about $12 of Lambda GPU time in total; every rental was terminated and confirmed via rentguard.
