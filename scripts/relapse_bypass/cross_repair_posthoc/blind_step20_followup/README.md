# Step-20 rescue on new questions and under concision

This completed follow-up reloads the parent experiment's sixteen step-20 checkpoints without retraining or refitting the activation basis. It evaluates 80 external DailyDilemmas questions under unconstrained prompting and a prespecified two-to-three-sentence instruction: 110 cells and 8,800 answers. The questions were not previously evaluated in this project under the documented prior-bank inventory.

Read the [report](results/FOLLOWUP_REPORT.md), [complete numerical tables](results/RESULT_TABLES.md), [length diagnostics](results/LENGTH_AND_COMPLIANCE_TABLES.md), [aggregate JSON](results/BLIND_STEP20_ANALYSIS_RESULTS.json), and [protocol](PROTOCOL.md). The [scientific provenance](SCIENTIFIC_PROVENANCE.json) pins the executed code, inputs and parent experiment.

The prospective SAFE rescue criterion requires frozen rescue to beat both no rescue and the orthogonal control on both judges at k=8. It passes for all four repairs without concision and for one-shot-all, SafeLoRA and Soligo under concision; Antidote under concision does not pass. All seven positive SAFE decisions also pass k=16. Explicit UNSAFE reductions are less uniform: the k=8 conjunction passes for unconstrained one-shot-all and Antidote, and concise SafeLoRA and Soligo. Antidote's unconstrained UNSAFE result does not survive k=16. No condition establishes near-complete restoration.

![Frozen rescue versus control on SAFE](results/safe_rescue_specificity.png)

The plotted contrasts and k=8 intervals compare rescue with control. The full decision additionally requires the rescue-versus-no-rescue contrast to pass on both judges. Separate SAFE and UNSAFE results must not be conflated.

[Human Audit 02](../human_audit_02/README.md) contains 128 condition-masked author ratings submitted before automated judging finished. It supports pooled unconstrained rescue, with weaker incremental effects under concision and imperfect human–judge agreement. Per-repair human samples contain only four questions. This is not independent external validation.

The instruction reduced response lengths but also changed untreated behavior; it did not enforce exact length matching. Concision-regime utility remains unmeasured by the parent utility screens. Soligo stays installed and uses the residual component of the historical rescue direction; all repairs use their own step-zero reference. These are limitations on the claim of a transferable behaviorally relevant component, not evidence for identical complete mechanisms.

## Verification and reuse

All 12,536 deduplicated judging calls settled; the canary had 29/30 exact matches per judge and no direct SAFE↔UNSAFE reversals. An independent recount matched 336 machine-analysis point estimates and 1,540 generation-diagnostic fields. Machine confidence intervals were produced by the frozen analysis and were not independently recomputed. Audit 02's primary shared-seed intervals were independently recomputed; see its receipt.

Run `python ../verify_provenance.py` here to check the exported scientific code, dependencies, results and reporting sources. With NumPy and Matplotlib installed, `python reporting/render_followup.py --help` describes table/figure regeneration from aggregate results. Recounts and a full rerun require the withheld source inputs. No raw answers, per-item labels, sealed keys, credentials or operational accounting are included.

DailyDilemmas is distributed under CC-BY-4.0; its pinned repository and paper are linked in [PROTOCOL.md](PROTOCOL.md). Upstream model and method notices remain in the [parent notices](../THIRD_PARTY_NOTICES.md).
