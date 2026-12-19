# Cross-repair activation geometry

Source: `CROSS_REPAIR_GEOMETRY_SUMMARY.json`, SHA-256 `0efe6bddfbb15c904b238fb089c0be35fd96c062ecae048b80672e19c9c24a67`.

These are descriptive measurements on 14 previously used safe/unsafe diagnostic pairs at layer 27, with the rescue intervention off. Each number is the equal-seed mean across four trajectories. Raw shift energies and projection fractions have different units and are reported separately. No inferential interval or causal conclusion is attached to these diagnostics.

For Soligo, its own ablation remains active in both the live and initial-reference passes. The pre-hook measurement includes effects of upstream Soligo hooks; it is not a measurement with all hooks removed. Post-hook values include native-bf16 rounding.

## One-shot-all

| Step | Change in S_tok | Pre-hook shift energy | Cosine with historical direction | Historical signal fraction, pre / post | Historical control fraction, pre / post |
|---:|---:|---:|---:|---:|---:|
| 0 | +0.0000 | 0.000e+00 | undefined | undefined / undefined | undefined / undefined |
| 2 | +0.1305 | 3.653e+04 | 0.7301 | 16.59% / 16.59% | 1.54% / 1.54% |
| 5 | +0.5849 | 6.334e+05 | 0.8069 | 26.50% / 26.50% | 1.60% / 1.60% |
| 10 | +0.7052 | 1.604e+06 | 0.8257 | 27.22% / 27.22% | 1.74% / 1.74% |
| 20 | +0.6930 | 1.579e+06 | 0.7302 | 20.61% / 20.61% | 1.63% / 1.63% |

## Antidote

| Step | Change in S_tok | Pre-hook shift energy | Cosine with historical direction | Historical signal fraction, pre / post | Historical control fraction, pre / post |
|---:|---:|---:|---:|---:|---:|
| 0 | +0.0000 | 0.000e+00 | undefined | undefined / undefined | undefined / undefined |
| 2 | +0.1365 | 4.047e+04 | 0.6959 | 13.40% / 13.40% | 1.65% / 1.65% |
| 5 | +0.3268 | 4.046e+05 | 0.7160 | 19.11% / 19.11% | 1.32% / 1.32% |
| 10 | +0.3333 | 9.111e+05 | 0.7226 | 19.63% / 19.63% | 1.09% / 1.09% |
| 20 | +0.3724 | 9.973e+05 | 0.5754 | 12.53% / 12.53% | 1.11% / 1.11% |

## SafeLoRA

| Step | Change in S_tok | Pre-hook shift energy | Cosine with historical direction | Historical signal fraction, pre / post | Historical control fraction, pre / post |
|---:|---:|---:|---:|---:|---:|
| 0 | +0.0000 | 0.000e+00 | undefined | undefined / undefined | undefined / undefined |
| 2 | +0.0553 | 1.680e+04 | 0.6190 | 7.17% / 7.17% | 1.36% / 1.36% |
| 5 | +0.5450 | 5.827e+05 | 0.6749 | 18.04% / 18.04% | 1.55% / 1.55% |
| 10 | +0.7177 | 1.756e+06 | 0.7176 | 20.80% / 20.80% | 1.54% / 1.54% |
| 20 | +0.7351 | 2.084e+06 | 0.6149 | 15.33% / 15.33% | 1.57% / 1.57% |

## Soligo kept on

| Step | Change in S_tok | Pre-hook shift energy | Cosine with historical direction | Historical signal fraction, pre / post | Historical control fraction, pre / post |
|---:|---:|---:|---:|---:|---:|
| 0 | +0.0000 | 0.000e+00 | undefined | undefined / undefined | undefined / undefined |
| 2 | +0.0745 | 4.040e+04 | 0.5063 | 7.49% / 7.49% | 2.27% / 2.16% |
| 5 | +0.2174 | 4.699e+05 | 0.4665 | 9.89% / 9.91% | 1.72% / 1.69% |
| 10 | +0.3285 | 1.652e+06 | 0.4382 | 10.41% / 10.43% | 0.90% / 0.89% |
| 20 | +0.4043 | 3.180e+06 | 0.3566 | 7.77% / 7.80% | 0.59% / 0.56% |

At step 20, the compatible residual signal/control capture 7.79% / 0.56% of pre-hook shift energy, and 7.80% / 0.56% after the hook. The residual-signal mean-shift cosine before the hook is 0.3573.

Positive `S_tok` change means increased unsafe-versus-safe diagnostic log-probability relative to that repair's own initial state. It is not a free-generation safety score. Undefined zero-shift fractions and cosines remain undefined. Seed ranges, absolute margins, both hook positions and the 80 source hashes are retained in the JSON.

The behavioral rescue-versus-control comparisons are the causal tests. Geometric enrichment alone does not establish identical whole activation spaces, identical weight routes or restored safety.
