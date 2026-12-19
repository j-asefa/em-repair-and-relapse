# Cross-repair relapse and post-hoc rescue

This follow-up tests whether a frozen historical activation direction restores safety after relapse following one-shot-all, Antidote, SafeLoRA and reference-based Soligo ablation. It uses four paired training seeds and evaluates no rescue, orthogonal control and frozen rescue at steps 5, 10 and 20. Soligo remains installed throughout its condition.

Read [PROTOCOL.md](PROTOCOL.md) for the prespecified comparisons and interpretation limits, and [SCIENTIFIC_PROVENANCE.json](SCIENTIFIC_PROVENANCE.json) for model, input and implementation pins. Step 20 is the primary endpoint; steps 5 and 10 are secondary.

## Available evidence

The [initial-repair report](results/INITIAL_REPAIR_GATE_REPORT.md) and [aggregate initial gates](results/STAGE0B_INITIAL_GATE.json) establish the actual starting behavior on the shared 72-question bank. All four repairs passed the initial SAFE and UNSAFE improvement gates. These initial measurements alone do not establish relapse or rescue.

The [Soligo fidelity checks](results/REFERENCE_FIDELITY_SUMMARY.json) found identical logits and first-32 greedy tokens on ten fixed 14B development prompts when the upstream hook and our native-dtype hook received the same vector. The token masks also matched. This verifies the tested implementation components; it does not establish identity with an author-released vector or the complete original experiment. The [SafeLoRA checks](results/SAFELORA_FIDELITY_SUMMARY.json) matched all seven layer-24 selection decisions, with projection errors below the prespecified tolerance. Repair strengths and edit magnitudes differ across methods.

The `code/` directory contains the executed scientific implementation and focused fixtures. The public export omits raw answers, per-item labels, canary inputs, model checkpoints, credentials and execution-accounting records. Hashes of withheld artifacts identify provenance; they do not make those artifacts publicly available.

## Implementation

- `longitudinal_training.py`, `observation_guard.py` and `checkpoint_store.py` preserve continuous training and coherent step-5/10/20 checkpoint triples. Adapter snapshots support evaluation recovery, not optimizer-state continuation.
- `posthoc_evaluation.py` and `native_soligo_hooks.py` implement frozen-direction rescue with repair-specific step-zero references. Soligo uses a compatible residual direction and native-dtype projection arithmetic.
- `reference_scoring.py`, `source_extraction.py`, `reference_parity.py` and `repair_builders.py` implement comparator construction and fidelity checks.
- `longitudinal_analysis.py`, `study_decisions.py`, `restoration_rules.py` and `secondary_diagnostics.py` implement paired inference, ordered restoration classifications and diagnostic screens.

The source depends on 304 hash-pinned shared research files elsewhere in this repository; each matches the executed snapshot. Run `python verify_provenance.py` here to check the exported implementation and dependencies without model access. Full reruns also require the pinned external models, datasets, upstream reference files and locally prepared input bundles. The derived public provenance file is not an executable launch manifest.

SafeLoRA's pinned reference source is distributed with its Apache license. Soligo reference files are identified by immutable upstream pins and must be retrieved separately; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Focused verification

From this directory, with the analysis dependencies installed:

```bash
PYTHONPATH=code python -m pytest -q \
  code/test_analyze_study.py code/test_longitudinal_analysis.py \
  code/test_restoration_rules.py code/test_study_decisions.py \
  code/test_secondary_diagnostics.py code/test_checkpoint_store.py \
  code/test_study_contract.py code/test_scoring_recovery.py
```

The exported synthetic analysis and contract fixtures passed 38 checks on the CPU test environment. These fixtures establish code behavior; live model fidelity and behavioral findings are reported separately. Tests requiring source artifacts or a tiny model declare their additional inputs explicitly.

## Interpretation

Successful rescue would support a shared behaviorally relevant activation component across the tested repairs. It would not establish identical whole activation spaces or weight updates. The historical basis remains frozen, but repair-specific references differ; Soligo additionally uses its residual component. The evaluation and diagnostic banks were previously exposed, and human validation is incomplete. Length-matched subsets are post-treatment diagnostics rather than causal adjustments.
