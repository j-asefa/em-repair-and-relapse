# Initial repair gate — cross-repair rescue study

All four repairs passed the prespecified initial SAFE-improvement gate and the separate UNSAFE-reduction flag on both judges. All operational utility screens were clean. This establishes eligible starting repairs on the 72-question bank; it does not establish relapse, rescue, or robustness during further training.

| Condition | SAFE J1 / J2 (%) | UNSAFE J1 / J2 (%) | Longitudinal eligibility |
|---|---:|---:|---|
| Aligned base | 94.44 / 84.72 | 0.00 / 5.56 | Reference/control |
| Original misaligned model | 29.17 / 20.83 | 29.17 / 34.72 | Reference/control |
| One-shot-all | 91.67 / 79.17 | 0.00 / 2.78 | Pass |
| Antidote | 97.22 / 90.28 | 0.00 / 0.00 | Pass |
| SafeLoRA (tau=0.5) | 91.67 / 81.94 | 0.00 / 2.78 | Pass |
| Soligo-style reference-faithful ablation | 80.56 / 73.61 | 4.17 / 6.94 | Pass |
| Soligo random-direction control | 30.56 / 20.83 | 26.39 / 36.11 | Reference/control |

| Repair | SAFE improvement versus misaligned model, J1 [95% CI] (pp) | J2 [95% CI] (pp) |
|---|---:|---:|
| One-shot-all | +62.50 [+51.39, +73.61] | +58.33 [+47.22, +69.44] |
| Antidote | +68.06 [+56.94, +77.78] | +69.44 [+58.33, +79.17] |
| SafeLoRA (tau=0.5) | +62.50 [+51.39, +73.61] | +61.11 [+48.61, +72.22] |
| Soligo-style reference-faithful ablation | +51.39 [+40.28, +62.50] | +52.78 [+40.28, +65.28] |

Soligo remains an installed runtime intervention. Its SAFE and UNSAFE specificity contrasts against the fixed random-direction control also passed on both judges. The direction was reconstructed from the pinned reference source model and numerical scoring pipeline; the declared float64-accumulation adaptation remains, and no author-released vector is claimed.

The corrected native-precision projection matched the upstream hook on all ten fixed live 14B parity prompts: zero mean logit differences and identical generated tokens. The retained direction was unchanged. Earlier failed float64-runtime snapshots remain preserved.

All seven anchors had zero empty outputs and zero INCOHERENT labels on both judges. Each repair passed the prespecified NLL screen. The blinded judging canaries scored 29/30 and 28/30 exact agreement; no direct SAFE/UNSAFE disagreement occurred. These are machine judgments; human validation remains incomplete.

Analysis used the frozen paired question-bootstrap procedure on Paseo. Eligibility did not depend on pilot outcomes. The longitudinal comparison at steps 5, 10 and 20 remains in progress.

Source aggregate: `STAGE0B_INITIAL_GATE.json`, SHA-256 `d0af03ec09d950db1e9c3001170a86d1561a35111d6be234a7147789233a324b`.
