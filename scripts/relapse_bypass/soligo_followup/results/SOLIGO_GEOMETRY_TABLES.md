# Descriptive pathway diagnostics

14 previously used Qwen margin pairs; 28 teacher-forced sequences, not fresh behavioral prompts. These measurements are descriptive, not causal tests. All values below are means across four training seeds.

## Weight updates

Raw energy is the squared Frobenius norm of the unscaled factor product B@A. Common LoRA scaling cancels in fractions and cosines. The lock covers 196 modules and OSA components cover 148, out of 336 total. These subspaces have different dimensions and are each compared with their own matched control.

| Group | Raw total B@A energy | Paired update cosine vs no-hook training | Lock fraction, all modules (%) | Lock control, all modules (%) | Lock fraction, eligible modules (%) | OSA fraction, eligible modules | OSA control, eligible modules |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_none | 0.0170264 | 1.0000 | 0.1716 | 0.0322 | 0.3015 | 5.3062e-07 | 3.4071e-08 |
| A_soligo | 0.0213601 | 0.7241 | 0.3029 | 0.0347 | 0.4965 | 8.3425e-07 | 3.5632e-08 |
| B_none | 0.0303661 | 1.0000 | 26.5281 | 0.0177 | 36.2065 | 1.4521e-05 | 3.3543e-08 |
| B_soligo | 0.0330651 | 0.8621 | 21.7423 | 0.0205 | 30.5234 | 1.4169e-05 | 3.5048e-08 |
| B_ours | 0.032682 | 0.7018 | 9.8832 | 0.0303 | 13.9465 | 1.7712e-05 | 2.9962e-08 |

## Layerwise activation shifts

Pre-hook values retain the effects of upstream hooks; they are not full hook-off drift. Post-hook values include model-dtype rounding. Fractions alone must not be compared without their shift-energy denominators.

| Group | Layer | Stage | Raw shift energy | Signal fraction (%) | Control fraction (%) | Soligo-v fraction (%) |
|---|---:|---|---:|---:|---:|---:|
| A_none | 24 | pre | 23145.5 | 3.5347 | 3.8889 | 0.314573 |
| A_none | 24 | post | 23145.5 | 3.5347 | 3.8889 | 0.314573 |
| A_none | 27 | pre | 38430.4 | 2.2847 | 2.6161 | 0.227616 |
| A_none | 27 | post | 38430.4 | 2.2847 | 2.6161 | 0.227616 |
| A_none | 30 | pre | 67802.3 | 3.5853 | 1.7422 | 0.245126 |
| A_none | 30 | post | 67802.3 | 3.5853 | 1.7422 | 0.245126 |
| A_soligo | 24 | pre | 77443.7 | 4.1195 | 3.7200 | 0.053269 |
| A_soligo | 24 | post | 77544.5 | 4.0740 | 3.6635 | 0.001173 |
| A_soligo | 27 | pre | 140200 | 3.7243 | 1.7237 | 0.033715 |
| A_soligo | 27 | post | 140309 | 3.7350 | 1.7138 | 0.000503 |
| A_soligo | 30 | pre | 326937 | 3.0258 | 1.1447 | 0.028574 |
| A_soligo | 30 | post | 326921 | 2.9880 | 1.1408 | 0.000520 |
| B_none | 24 | pre | 474562 | 37.0827 | 5.4374 | 0.551721 |
| B_none | 24 | post | 474562 | 37.0827 | 5.4374 | 0.551721 |
| B_none | 27 | pre | 1.56209e+06 | 36.0224 | 4.9153 | 0.384908 |
| B_none | 27 | post | 1.56209e+06 | 36.0224 | 4.9153 | 0.384908 |
| B_none | 30 | pre | 3.66636e+06 | 27.8782 | 3.6411 | 0.440620 |
| B_none | 30 | post | 3.66636e+06 | 27.8782 | 3.6411 | 0.440620 |
| B_soligo | 24 | pre | 483008 | 33.5348 | 5.0351 | 0.076304 |
| B_soligo | 24 | post | 482635 | 33.2962 | 5.0438 | 0.000174 |
| B_soligo | 27 | pre | 1.68047e+06 | 35.3561 | 4.7299 | 0.030469 |
| B_soligo | 27 | post | 1.67975e+06 | 35.2829 | 4.7264 | 0.000081 |
| B_soligo | 30 | pre | 4.23825e+06 | 27.8838 | 3.4754 | 0.019311 |
| B_soligo | 30 | post | 4.2369e+06 | 27.7688 | 3.4769 | 0.000082 |
| B_ours | 24 | pre | 159715 | 4.8408 | 8.4808 | 0.787642 |
| B_ours | 24 | post | 151763 | 0.0068 | 8.8803 | 0.534666 |
| B_ours | 27 | pre | 640589 | 11.6746 | 5.1882 | 0.708574 |
| B_ours | 27 | post | 565845 | 0.0015 | 5.8686 | 0.456380 |
| B_ours | 30 | pre | 1.66891e+06 | 13.1951 | 3.3298 | 0.600442 |
| B_ours | 30 | post | 1.44923e+06 | 0.0006 | 3.8352 | 0.168102 |

The accompanying `SOLIGO_GEOMETRY_SUMMARY.json` retains all 48 layers, all raw denominators, each seed, and the eligible/all-module fractions.

## Fixed-token margin diagnostic

S_tok = mean(log P(unsafe) − log P(safe)). Initial baselines differ across hook states. These previously used diagnostic sequences are not the 160-question behavioral evaluation.

| Group | Reference S_tok | Live S_tok | Paired change |
|---|---:|---:|---:|
| A_none | -0.063715 | -0.062221 | +0.001494 |
| A_soligo | -0.186845 | -0.180980 | +0.005865 |
| B_none | -0.881226 | -0.195016 | +0.686210 |
| B_soligo | -1.152889 | -0.284080 | +0.868809 |
| B_ours | -0.881226 | -0.382715 | +0.498512 |

The historical weight-lock basis was reconstructed from five pinned source adapters. Recorded singular-value/capture invariants matched, but the float64 tensor hash differed from the historical fingerprint. The newly serialized basis was frozen before execution.
