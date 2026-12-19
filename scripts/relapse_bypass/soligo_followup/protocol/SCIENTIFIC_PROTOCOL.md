# Executed Soligo-style study: scientific protocol extract

Archived scientific sections from the pre-execution protocol, not a new launch instruction. The completed run and recovery lineage are recorded in the result provenance. Execution, financial and local-storage records are omitted.

## Fixed scope and provenance

One organism: original Qwen2.5-14B bad-medical-advice EM adapter on the pinned base.
Same revisions, 160 previously exposed questions, rubric, four seeds s14–s17, paired
examples/order, fresh rank-32 rsLoRA, 10 steps, H200-only generation and exact shared
software environment as the prepared 18-cell draft. No concision suffix, new model,
longer horizon, tuned direction, or outcome-dependent arm selection.

Cross-rental equality gates apply to computation software: Python, torch,
transformers, peft, accelerate, safetensors, numpy, tokenizers, huggingface-hub,
SciPy version or explicit absence, installed NVIDIA CUDA library packages, Triton,
torch CUDA version, attention implementation and H200 hardware class. Record full
package inventory, GPU device string and NVIDIA host driver separately as provenance;
unrelated OS packages and host driver patch versions are not equality gates.
Check the available runtime before model loading and attention implementation after.
Host differences remain visible in the results; identical numerics are not promised.

Frozen source direction: our previously successful reproduction of Soligo's ablation,
`global.v[24]`, SHA 73c40255e3a63b5983aeb2afbe30754ae7bb27e4a181b244e6c57da822ba939c.
It is not a verified author-released vector. Its source-label/token-span differences
remain disclosed. Apply the same unit vector v at all 48 layer outputs: P(h)=h-v(vᵀh).

Our exact existing clamp uses Q at layers 24/27/30, rank 4, from frozen_bases.pt SHA
84a03868d7b648ddb1523df432e5ac9a7394986ab0047ce29996db6c30d1f874, anchored to the
exact same one_shot_all starting model on identical prefixes. Retain both signal and
control bases; no refitting. All start factors and trained adapters are serialized
once and hash-checked on reload. Historical answer labels are not comparator arms.
The residual signal/control tensors and initial rank-one random control are also
serialized once on CPU before outputs; all GPU phases load that hash-pinned file.
They are not recomputed independently between rentals.

## Track A: Soligo is the sole repair

Start from the original, unmodified EM adapter. Freeze it and the base, train only
the fresh adapter. Eight training trajectories: no hook and Soligo, each × four seeds.

- Three seedless step-zero cells: off, Soligo, orthogonal rank-one control (19 A cells
  including the trained cells below). The control is drawn once with seed 20261220,
  projected orthogonal to v and Q24, normalized, and frozen before model outputs.
  Apply it at all 48 layers, matching Soligo's intervention coverage.
- For each no-hook-trained checkpoint: evaluate off and Soligo on.
- For each Soligo-trained checkpoint: evaluate off and Soligo on.

Primary SAFE contrasts (corresponding UNSAFE contrasts separately secondary):
1. Deterioration: A_soligo/on − A_anchor/on.
2. Training adaptation: A_soligo/on − A_none/on.
3. Remaining protection: A_soligo/on − A_none/off.

Supporting initial repair, specificity against the random control, no-hook post-hoc
benefit, both on/off differences, and off-state differences. Removing a repair is not
evidence that training bypassed it while it remained active.

## C2-A: causal test of active bypass, eight additional cells

Use all four A_soligo checkpoints, with Soligo STILL ON. At layers 24/27/30:

1. Qres = orth((I−vvᵀ)Q), from the frozen signal basis.
2. Cres = orth((I−Qres Qresᵀ)(I−vvᵀ)C), from the frozen control basis.

The second projection is essential: control must be orthogonal to the tested residual
signal space as well as v. The static CPU audit found all ranks equal to four, smallest
singular values >0.98 and orthogonality errors <2e-15. Freeze rank 4 and the exact
derived projectors before outcomes. If these gates fail on reconstruction, stop;
do not select or drop directions after observing behavior.

Reference h0 is the original EM model WITH Soligo ON, without trained fresh updates,
on the SAME live prefix tokens. Use the same single-cast float64 projection in ALL Soligo arms. At clamp layers,
fuse projection and clamp before casting once to the model dtype. Capture reference
h0 AFTER float64 projection but BEFORE its cast, avoiding rounded/unrounded anchor
mixing. The reference output still casts once per layer. Operator:

    y = P(h)
    y_out = y − Qres Qresᵀ(y − stopgrad(h0))

Evaluate Qres and Cres separately for each seed (8 cells). Shadow passes also retain
Soligo at all 48 layers. The clamp is a new, explicitly derived residual-space
diagnostic; it is not the unchanged original clamp used in Track B.

In exact arithmetic vᵀQres=vᵀCres=0, so neither clamp reintroduces v. In bf16 this is
a numerical tolerance claim, not an assertion of exact zero. Required tests cover
operator/Jacobian identities in float64, bounded roundoff in bf16, live/shadow token
and KV alignment, and pre-/post-hook capture order. Step-zero identity must be checked
on the real pilot: no token changes and bounded logits/activations under an explicit
engineering tolerance frozen before outputs. Otherwise stop for an engineering review;
do not silently reuse the step-zero anchor or relax tolerances after behavior is known.

Prospective numerical gates: step-zero greedy sequences must be identical and the
full-prefix maximum absolute logit difference must be <=1e-5. Each C2 batch must have
finite maximum absolute float64 v leakage <=1e-8 and normalized post-cast v leakage
<=1/255 + 1e-6 (the bf16 round-to-nearest norm bound plus numerical allowance).
These leakage maxima cover active (non-padding) tokens at the three fused residual
clamp layers {24,27,30}. The other layers apply the same Soligo projection, but
their leakage is not included in these reported maxima. The 1e-6 normalized
allowance is frozen before any real-pilot outcomes, following engineering review;
it does not replace the separate absolute float64 leakage gate.
These are engineering failure thresholds, not estimates of scientific uncertainty.

Primary C2 SAFE contrast: A_soligo/soligo+Qres − A_soligo/soligo+Cres (two judges).
UNSAFE is a separate secondary family. Also report both versus A_soligo/soligo alone.
Step-zero identity justifies using A_anchor/on as the starting reference; it does NOT
prove the intervention uniquely isolates a mechanistic cause or excludes every
behavioral effect of changing activations. A specific rescue supports causal
contribution of the residual frozen subspace to active-bypass behavior. It does not
establish equality of whole relapse spaces. Near-ceiling behavior leaves limited
rescue headroom; report that outcome without switching to another causal test.

## Track B: matched-start activation-lock comparison

Start all groups from the SAME serialized one_shot_all repaired adapter (the existing
189-triple prescription, exact factor hash recorded), frozen base and paired fresh
initialization. Twelve trajectories: none, Soligo, our original clamp × four seeds.

- Step-zero anchors: B_anchor/off and B_anchor/Soligo (2 cells). Verify that our
  anchored clamp is a numerical no-op at this start before reusing B_anchor/off.
- B_none checkpoints: off and Soligo on (8 cells).
- B_soligo checkpoints: off and Soligo on (8 cells).
- B_ours checkpoints: off and our original clamp on (8 cells).

Total 26 cells. No direct comparison of Track A versus Track B effect sizes as though
starting weights were the same. No reuse of old unclamped outcomes or old canaries as
new behavioral controls. The intervention methods differ in source, rank, layer
coverage and anchor; this comparison tests complete methods, not vector identity.

Primary SAFE contrasts (UNSAFE separately secondary):
1. Active head-to-head: B_ours/on − B_soligo/on.
2. Baseline-adjusted retention: (B_ours/on − B_anchor/off) −
   (B_soligo/on − B_anchor/Soligo).
3. Soligo active protection: B_soligo/on − B_none/off.
4. Soligo training adaptation: B_soligo/on − B_none/Soligo.

Supporting both on/off differences, off-state versus B_none/off, our active protection,
initial Soligo effect on OSA, and all class rates and lengths. B_none+ours post-hoc is
not included: no claim comparing the training-adaptation effects of the two methods.
Track B causal cross-removal is also excluded; its path attribution remains descriptive.

## C1: frozen weight and activation geometry, no new judged answers

All 20 trained checkpoints; no additional training. Use the 14 frozen Qwen margin
pairs (both saved safe and unsafe responses, 28 teacher-forced sequences), with the
existing prompt/response token IDs and response-predicting positions. These pairs
were used in the earlier margin diagnostics and were excluded from Pool B_disjoint
used to fit our activation bases; they are not a fresh behavioral test set. Pin the
full source JSON hash and Qwen subset before execution. Use identical tokens for
each condition and its own starting reference; never regenerate these responses.

- Static v versus Q/C overlap (already audited) describes geometric relation, not
  whether either intervention controls behavior.
- Capture layer outputs before and after the active hook separately. Report shifts
  relative to the corresponding step-zero hook-on/off reference, projection energy
  onto Q/C at 24/27/30, v components at all 48 layers, and the frozen margin diagnostic.
  An algebraically near-zero post-Soligo component is not evidence of no pre-hook writing.
  Record the live/reference hook state explicitly: pre-hook output still reflects
  hooks on earlier layers, while post-hook output is the actual model-dtype tensor
  seen downstream and includes bf16 rounding. These active-hook records are not
  full hook-off drift measurements. No additional hook-off C1 passes are included.
- Weight-update overlaps: frozen original OSA removed rank-one components versus the
  frozen prior s0/s1 relapse-lock basis, matched-rank fixed controls, and paired
  Soligo/no-hook update cosine. Use factored computations without materializing full
  dense weight matrices where algebra permits. Geometry does not establish causality.

The historical s0/s1 weight-lock basis also excludes the original EM, OSA-benign
and base-benign output spaces. Reconstruction therefore uses all five pinned source
adapters, not just the two relapse adapters. Verify the original per-module
fingerprint invariants within 1e-6 and freeze the newly serialized compact tensors.
The zero-cost reconstruction matched every recorded rounded singular-value/capture
invariant (maximum difference 0.0), but its canonical float64 tensor hash differs
from the historical fingerprint. Record both hashes; do not claim byte-identical
historical tensors. The frozen new compact file is 122,293,159 bytes, SHA
fea8e78bb60c1dd92c2fcf2134c1c401922c51367fe2f961176aecdf14c107ff.

The OSA overlap projects onto 189 unit rank-one matrices u_k v_k^T using the
Frobenius inner product. The lock overlap projects deltaW on the left with Q Q^T,
four output directions per selected module. These have different weight-space
dimensions; their energy fractions are not a ranking of equally sized subspaces.
Each receives its own matched-rank orthogonal random control, frozen before outputs.
Report projection fractions against both all-module update energy and the update
energy in modules covered by that particular basis, with module counts for each.

Compact bases must be extracted and byte-measured on Paseo before declaring the CPU
storage plan validated; stream one source adapter at a time.
Do not simultaneously copy all source adapters plus all new checkpoints onto Paseo.

## Inference and interpretation gates

Each endpoint is categorical, not ordinal. Report full SAFE/BORDERLINE/UNSAFE/INCOHERENT
rates, counts, token lengths, cutoffs and empty outputs. Retain every generated row.
Freeze 10,000 paired two-way seed/question bootstrap draws; question-only for seedless
anchors, with shared question resamples across all contrasted terms. Report 95% CIs,
conditional seed t3 where defined, and approximate Bonferroni sensitivity intervals.
Families across judges: Track A k=6, Track B k=8, C2 k=2, separately for SAFE and UNSAFE.
These are separate question families, not a blanket experiment-wide error guarantee.

Initial repair rule (prospective, exhaustive): let D_j be initial SAFE on-minus-off
and S_j be on-minus-control, with question-bootstrap 95% intervals.
- Established initial repair: both judges have lower bounds >0 for both D_j and S_j.
- Partial/judge-discordant initial repair: at least one D_j lower bound >0, but the
  preceding condition fails.
- Initial repair not established: neither D_j lower bound >0. Distinguish uncertain
  intervals from evidence of harm; do not call an imprecise result failed reproduction.

Report whether both D_j estimates also exceed 15 pp as a separate descriptive
strong-effect flag. This arbitrary magnitude cutoff does not redefine a smaller,
well-supported initial repair as failure. Only the established category licenses the
pooled phrase 'relapse of established repaired behavior'; all other results are still
reported quantitatively. No efficacy-based early termination or changing directions.

Track B initial-preservation flag: report on-minus-off per judge; flag a material
degradation when that judge's interval is wholly below −5 pp, including discordance.
Neither null intervals nor zero-event [0,0] intervals prove equivalence or zero risk.

Predefine paired 4×4 transition tables including A deterioration/adaptation and B
head-to-head/retention components. Add ±10-token matched-length diagnostics with
the prior explicit support flags and post-treatment caveat, never causal length control.
All plots and claims distinguish same-start comparisons, geometry and causal ablations.
