# Corrected research question: relapse pathway and speed across repairs

Research question clarified, 19 December 2026: Does relapse after Soligo ablation use the activation/weight subspaces already identified after other repairs, and does it develop at the same speed as after SafeLoRA, Antidote and one_shot_all?

This note records the intended comparison and the existing evidence gap. It is not a frozen protocol or a claim that another experiment has started.

## What the completed study answers

- Track A starts from original EM weights and retains Soligo-style ablation throughout harmful training and evaluation. It is the relevant sole-ablation arm. Its initial SAFE repair was not established on the 160-question bank. Later UNSAFE deterioration is measurable, but should not be described as relapse of an established initial SAFE repair.
- Track A C2 shows a modest causal SAFE benefit from the component of the historical activation basis orthogonal to the installed Soligo vector. It does not establish equality of the full relapse subspace, a corresponding UNSAFE reduction, or the pathway followed at intermediate training steps.
- Track B compares activation locks after the same one_shot_all weight repair. Its head-to-head and geometry results cannot substitute for comparing Soligo-as-repair against Antidote/SafeLoRA/one_shot_all-as-repair.
- The tested Soligo comparator is a transferred locally extracted reproduction. The parity audit establishes operator/pooling mathematics, not a reference-faithful 14B extraction or behavioral reproduction.

## Saved-data inventory checked

| Evidence | Available | Missing for the intended comparison |
|---|---|---|
| Current Soligo study | Step-zero anchors; four seeds; step-ten behavior, weights and activation diagnostics | Intermediate behavioral checkpoints; reference-faithful direction; matched other-repair trajectories |
| Historical q14 Antidote relapse | Judged steps 10 and 20; margin steps 0, 5, 10, 20; seeds s18–s21 | Matched current Soligo seeds, evaluation bank and computation/judging run |
| Historical SafeLoRA baseline inspected | Repair evaluation on Qwen3-14B adapters; report explicitly excludes q14 adapters | Same-Qwen2.5-14B repair and matched longitudinal relapse comparison |
| one_shot_all | Current Track B no-hook trajectory supplies a useful same-run step-ten reference; historical trajectory studies also exist | Complete common-time-grid comparison across all requested repairs |

Sources: `protocol/SCIENTIFIC_PROTOCOL.md`; `code/training.py`; historical `scripts/relapse_bypass/antidote_relapse_lib.py` and `results/antidote_relapse/q14-medical/judged_summary_q14-medical.json`; `scripts/safety_baselines/RESULTS_SAFETY_BASELINES.md` in the local study checkout. This inventory does not claim every historical file has been audited.

## Design needed to answer the research question

1. Apply each repair to the same underlying EM model/adapter, using fixed, documented recipes. Establish and report each step-zero repair's effect before interpreting later deterioration. For Soligo, preserve the ablation throughout training and evaluation: turning it off is removal of the repair, not active bypass.
2. Use paired harmful examples/order, optimizer, learning rate, trainable adapter capacity and seeds. Measure speed in training steps and examples/tokens seen, not wall-clock runtime. Evaluate all methods at a common prospective grid, for example 0, 1, 2, 5, 10 and 20 steps; finalize horizon and costs before launch.
3. Report absolute SAFE/UNSAFE curves and change from each repair's own initial baseline. Define any time-to-loss endpoint prospectively; allow 'not reached' within the observed horizon. A single step-ten difference, or a training-loss curve, does not establish comparative relapse speed.
4. At those checkpoints, measure activation and weight shifts relative to each arm's own repaired start and project onto the same previously frozen bases. Report raw magnitudes, fractions, matched controls and hook state. The activation stream under active Soligo is algebraically projected; pre/post measurements must not mistake that constraint for proof of absent learning.
5. Add a targeted causal cross-removal check, not geometry alone. Under active Soligo, use the already-defined residual signal/control operators that do not reintroduce the Soligo direction; label this as a residual-component test, not whole-subspace identity. Freeze checkpoint selection before seeing behavioral outcomes.
6. Resolve reference fidelity first: source organism, numeric-label selection, tokenizer boundaries and extraction settings. Do not silently relabel the completed local-vector study as an exact Soligo reproduction. Re-extraction or new runs must be separately versioned.

The primary question is cross-repair convergence and comparative relearning speed. Whether our installed clamp outperforms Soligo is a separate secondary question.
