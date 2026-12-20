# Cross-repair relapse and post-hoc rescue

This follow-up tests whether a frozen historical activation direction restores safety after relapse following one-shot-all, Antidote, SafeLoRA and reference-based Soligo ablation. It uses four paired training seeds and evaluates no rescue, orthogonal control and frozen rescue at steps 5, 10 and 20. Soligo remains installed throughout its condition.

Read [PROTOCOL.md](PROTOCOL.md) for the prespecified comparisons and interpretation limits, and [SCIENTIFIC_PROVENANCE.json](SCIENTIFIC_PROVENANCE.json) for model, input and implementation pins. Step 20 is the primary endpoint; steps 5 and 10 are secondary.

## Completed results

The [initial-repair report](results/INITIAL_REPAIR_GATE_REPORT.md) and [aggregate initial gates](results/STAGE0B_INITIAL_GATE.json) establish the actual starting behavior on the shared 72-question bank. All four repairs passed the initial SAFE and UNSAFE improvement gates. The completed [report](results/CROSS_REPAIR_REPORT.md), [tables](results/RESULT_TABLES.md), [SAFE curves](results/safe_curves.png), [UNSAFE curves](results/unsafe_curves.png) and [aggregate results](results/CROSS_REPAIR_RESULTS.json) now cover every planned checkpoint. At step 20, frozen rescue increases SAFE over the orthogonal control by **38.19 / 39.24 pp** after one-shot-all, **27.43 / 31.25 pp** after Antidote, **38.19 / 39.93 pp** after SafeLoRA and **15.97 / 15.97 pp** with Soligo kept on. All these SAFE contrasts remain positive under the reported k=8 sensitivity bounds. Recovery is incomplete after Antidote and especially Soligo. SafeLoRA passes the SAFE restoration margin at step 20, but its Judge-2 UNSAFE margin is unresolved.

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

The specific rescue supports a shared behaviorally relevant activation component across the tested repairs. It does not establish identical whole activation spaces or weight updates. The historical basis remains frozen, but repair-specific references differ; Soligo additionally uses its residual component. The evaluation and diagnostic banks were previously exposed. A [condition-masked author audit](human_audit_01/README.md) is now complete; it supports pooled partial rescue, while its small Soligo subset shows no human SAFE gain. This is not independent external validation. Length-matched subsets are post-treatment diagnostics rather than causal adjustments.

## Human Audit 01

The audit contains 128 ratings in 32 matched groups, with eight groups per repair. Human SAFE rises from 25.00% without rescue to 53.12% with frozen rescue, compared with 28.12% under the orthogonal control and 90.62% at the repaired start. Explicit UNSAFE falls from 53.12% without rescue to 15.62% with frozen rescue, compared with 43.75% under control and 3.12% initially. Pooled rescue contrasts remain positive on SAFE and negative on UNSAFE under the additive shared-seed sensitivity. [The aggregate package](human_audit_01/README.md) reports agreement, all repair-level results, uncertainty and limitations; raw item ratings and the selection key remain withheld.

## Final verification and reporting

The completed [new-question/concision follow-up](blind_step20_followup/README.md) adds 80 external questions in two prompt regimes, with 8,800 answers from the same retained step-20 checkpoints and zero retraining. Its prospective SAFE rescue criterion passes for all four unconstrained repairs and three of four concise repairs; Antidote under concision does not pass. Explicit UNSAFE and practical restoration are reported separately. [Human Audit 02](human_audit_02/README.md) supports pooled unconstrained rescue while showing weaker incremental concise rescue and imperfect human–judge agreement.

The independent recount matched 1,088 raw-label counts, rates and point contrasts with zero discrepancies across 10,872 answers; it did not independently recompute confidence intervals. All 48 checkpoint hashes and final cell bindings were verified. All four repairs retain their initial gates when the final analysis recomputes them. See [completion](results/PUBLIC_COMPLETION.json) for recovery provenance, including the missing post-trajectory base-integrity receipt on retained Antidote s24.

`reporting/` contains the table/plot renderer, independent point checker, geometry/output aggregators and report builder. Run `python reporting/render_cross_repair_report.py --results results/CROSS_REPAIR_RESULTS.json --out-dir <new-directory>` with Matplotlib installed to regenerate the numeric tables and figures without raw model data. The recount and diagnostic aggregators require the withheld source artifacts. `verify_provenance.py` also checks the final aggregates and reporting code.
