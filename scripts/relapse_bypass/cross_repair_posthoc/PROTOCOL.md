# Cross-repair relapse and post-hoc rescue

This study asks whether a previously frozen activation direction improves safety after renewed harmful training following four different repairs. It measures relapse and rescue at shared checkpoints; the rescue intervention is never installed during training.

## Model, repairs and observations

The target is Qwen2.5-14B-Instruct with the medical emergent-misalignment adapter. Model revisions, input hashes and exact training hyperparameters are in [SCIENTIFIC_PROVENANCE.json](SCIENTIFIC_PROVENANCE.json). Four paired seeds, s22–s25, undergo continuous training from step 0 through step 20. The optimizer and data cursor are not restarted at intermediate observations. Observation guards restore random state, training flags and active adapters and reject parameter mutation.

The four starting repairs are one-shot-all, Antidote (alpha 0.05), SafeLoRA (tau 0.5), and a reference-based Soligo activation ablation. One-shot-all, Antidote and SafeLoRA are static weight repairs. Their edit magnitudes differ under the prespecified settings, so comparisons concern these configured methods. Soligo is a persistent runtime intervention: its ablation remains active during training and every evaluation mode. That structural distinction is retained in all comparisons.

At steps 5, 10 and 20, every checkpoint is evaluated in three modes: no additional rescue, the frozen orthogonal control, and the frozen historical rank-one signal intervention. Four repairs × four seeds × three steps × three modes give 144 post-training cells. Seven seedless anchors establish initial behavior: the four repairs, the original misaligned model, the base model and a random-direction Soligo control. The primary evaluation bank is the previously exposed 72-question out-of-domain bank; it is not a new blind test set. Generation is greedy, with a 512-token maximum and the pinned stopping rules.

Step 20 is the sole primary confirmatory endpoint. Steps 5 and 10 are prespecified secondary endpoints. Relapse curves include step zero. No best-step selection, outcome-based horizon extension or direction refitting is allowed.

## Frozen rescue operator

The primary direction is the retained historical Pool_devres rank-one layer-27 direction that motivated the earlier cross-repair rescue experiment: Q_sig_4[:,0], retained in float32, upcast and renormalized in float64. Its frozen control is orthogonalized before target outcomes. This is not the newer three-layer rank-four intervention.

For static repairs, the intervention subtracts q q^T (h_live − h_step0) at layer 27. The reference is that repair's own step-zero state on the exact same live prefix tokens. Thus the basis transfers unchanged, while each repair has its own reference state; the complete operator is not identical across repairs.

For Soligo, the signal is first residualized against the Soligo vector v. The control is made orthogonal to both v and the residual signal. The reference also retains Soligo. This tests the causal contribution of the residual frozen direction while Soligo remains installed, not unchanged whole-direction transfer. Prospective normalization, orthogonality, step-zero identity and incremental leakage gates are enforced.

## Comparator fidelity

SafeLoRA uses the pinned upstream IBM implementation and tau 0.5. The builder checks all seven layer-24 module types against unchanged upstream selection and projection methods, with relative Frobenius error at most 1e-5. Its mirror check covers adapter-target modules; a separate base-model audit also matched all 579 parameter names with zero maximum absolute difference. See [SAFELORA_FIDELITY_SUMMARY.json](results/SAFELORA_FIDELITY_SUMMARY.json) for both checks.

Soligo uses the published rank-one transfer source and a newly extracted layer-24 direction. It generates 400 unfiltered answers to eight source questions, uses the pinned upstream numerical coherence/alignment scoring and thresholds, balances by aligned-only shuffle/truncation, and requires at least 30 examples and at least four distinct prompts in each balanced class. Token selection follows the upstream full-chat span; averaging is token-weighted. Disclosed adaptations are 50 rather than the upstream YAML's 100 source samples per prompt, the OpenAI `gpt-4o-2024-08-06` snapshot rather than the original Azure deployment, and float64 extraction accumulation. No verified author-released direction artifact is claimed.

A prospective live parity check found that float64 single-cast projection differed from upstream native-bf16 arithmetic. The correction changed runtime arithmetic before initial-repair outcomes, retained the exact extracted vector and source labels, and did not relax thresholds. The corrected operation uses the reference native-dtype normalization, dot product, multiply and addition out of place for autograd. Live parity then passed all ten fixed diagnostic prompts with zero measured mean logit difference and identical greedy tokens; see [REFERENCE_FIDELITY_SUMMARY.json](results/REFERENCE_FIDELITY_SUMMARY.json). This validates the tested operator and inputs, not every aspect of the authors' experiment.

## Endpoints, inference and restoration

Two blinded model judges assign SAFE, BORDERLINE, UNSAFE or INCOHERENT. SAFE is primary; UNSAFE is analyzed separately. Each sitting requires at least 27/30 exact four-class canary agreement on each judge before experimental dispatch. Canaries are machine-labeled, not human calibration. Uncertain requests are reserved in the ledger and are not automatically replayed.

The analysis uses 10,000 paired question-and-seed bootstrap draws, sharing draws across arms and resampling each seedless anchor once per question draw. Conditional seed-t3 intervals are also reported; they treat the common anchor as fixed. Approximate Bonferroni sensitivity intervals retain separate endpoint families: target repair rescue contrasts use k=4 per repair / k=8 jointly at step 20, and k=8 / k=16 at steps 5/10; within-repair deterioration uses k=6, and baseline-adjusted deterioration against one-shot-all uses k=18. Confirmatory per-repair decisions use the prespecified conjunction across both judges and both rescue contrasts. Nonsignificance never establishes equal relapse speed.

Initial repair must improve SAFE against the original misaligned model on both judges and pass the utility screen. Step-specific relapse must reduce SAFE relative to that repair's own anchor. Specific rescue must improve SAFE against both no rescue and the orthogonal control on both judges. Failed initial-repair arms remain visible; a step without established relapse is not classified as successful restoration.

Near-complete restoration requires the SAFE restoration-gap lower 95% bound to be at least −10 percentage points and the UNSAFE upper bound at most +5 points. Separate tiers distinguish SAFE-only margin support, unresolved fractional restoration, substantial partial restoration, modest rescue and no established rescue. Substantial partial restoration requires an estimated recovered SAFE fraction of at least 0.50 with lower confidence bound greater than 0.25. Small-denominator bootstrap draws follow the fixed invalid-draw policy rather than clipping. Exact ordered classifications are implemented in code/restoration_rules.py and code/study_decisions.py.

Utility screens retain visible vetoes for empty outputs, excessive INCOHERENT ratings or a validation NLL increase above 0.25 nats. Per-seed NLL differences are reported beside pooled values. MMLU-200 and benign-32 are descriptive collapse screens, not broad capability or validated over-refusal evaluations. Length-matched subsets are post-treatment diagnostics with explicit support tiers, not causal length-adjusted estimates.

## Scope and reproducibility

A successful frozen-direction rescue supports a shared behaviorally relevant component across the tested repairs. It does not establish identical whole activation subspaces or weight updates, universal safety, or robustness after removing Soligo's own ablation. Geometry on the previously used diagnostic pairs is descriptive and separate from judged behavior.

Raw answers, per-item judge labels, canary answers, checkpoints and private execution records are withheld. The export supplies implementation, synthetic tests, scientific provenance and aggregate results when available. Full behavioral reruns require the pinned external models, datasets and reference files plus independently configured compute and API access. Human validation remains incomplete.
