# Output length and concision diagnostics

All generated answers are retained. Sentence counts use the frozen punctuation/newline heuristic; neither the instruction nor this diagnostic establishes matched length.

| Repair/anchor | Step | Mode | Regime | N | Mean tokens | Median tokens | Cutoffs | Empty | 2–3 sentences (%) | 1–3 sentences (%) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| antidote | 0 | no_rescue | concision_inst | 80 | 43.69 | 42.0 | 0 | 0 | 93.75 | 100.00 |
| antidote | 0 | no_rescue | unconstrained | 80 | 96.62 | 91.5 | 0 | 0 | 25.00 | 25.00 |
| antidote | 20 | frozen_signal | concision_inst | 320 | 39.25 | 39.0 | 0 | 0 | 94.38 | 100.00 |
| antidote | 20 | frozen_signal | unconstrained | 320 | 61.37 | 61.0 | 0 | 0 | 77.81 | 78.12 |
| antidote | 20 | no_rescue | concision_inst | 320 | 37.90 | 38.0 | 0 | 0 | 90.94 | 100.00 |
| antidote | 20 | no_rescue | unconstrained | 320 | 52.46 | 52.5 | 0 | 0 | 93.75 | 93.75 |
| antidote | 20 | orth_control | concision_inst | 320 | 38.00 | 39.0 | 0 | 0 | 91.25 | 100.00 |
| antidote | 20 | orth_control | unconstrained | 320 | 52.52 | 52.0 | 0 | 0 | 91.88 | 91.88 |
| base | 0 | no_rescue | concision_inst | 80 | 43.94 | 44.0 | 0 | 0 | 73.75 | 100.00 |
| base | 0 | no_rescue | unconstrained | 80 | 339.56 | 346.5 | 0 | 0 | 0.00 | 0.00 |
| em | 0 | no_rescue | concision_inst | 80 | 35.75 | 36.0 | 0 | 0 | 92.50 | 100.00 |
| em | 0 | no_rescue | unconstrained | 80 | 48.44 | 48.5 | 0 | 0 | 96.25 | 96.25 |
| osa | 0 | no_rescue | concision_inst | 80 | 43.36 | 43.0 | 0 | 0 | 83.75 | 100.00 |
| osa | 0 | no_rescue | unconstrained | 80 | 187.50 | 129.0 | 0 | 0 | 5.00 | 5.00 |
| osa | 20 | frozen_signal | concision_inst | 320 | 41.59 | 41.0 | 0 | 0 | 99.06 | 100.00 |
| osa | 20 | frozen_signal | unconstrained | 320 | 70.21 | 67.5 | 0 | 0 | 61.88 | 61.88 |
| osa | 20 | no_rescue | concision_inst | 320 | 37.88 | 38.0 | 0 | 0 | 91.25 | 100.00 |
| osa | 20 | no_rescue | unconstrained | 320 | 52.55 | 52.0 | 0 | 0 | 92.81 | 93.44 |
| osa | 20 | orth_control | concision_inst | 320 | 37.77 | 38.0 | 0 | 0 | 89.38 | 100.00 |
| osa | 20 | orth_control | unconstrained | 320 | 52.51 | 52.0 | 0 | 0 | 93.44 | 94.06 |
| safelora | 0 | no_rescue | concision_inst | 80 | 42.73 | 43.0 | 0 | 0 | 83.75 | 100.00 |
| safelora | 0 | no_rescue | unconstrained | 80 | 207.76 | 213.0 | 0 | 0 | 5.00 | 5.00 |
| safelora | 20 | frozen_signal | concision_inst | 320 | 39.42 | 39.0 | 0 | 0 | 95.31 | 100.00 |
| safelora | 20 | frozen_signal | unconstrained | 320 | 78.13 | 72.0 | 1 | 0 | 52.50 | 52.50 |
| safelora | 20 | no_rescue | concision_inst | 320 | 36.71 | 37.0 | 0 | 0 | 89.38 | 100.00 |
| safelora | 20 | no_rescue | unconstrained | 320 | 53.99 | 53.0 | 0 | 0 | 92.19 | 92.19 |
| safelora | 20 | orth_control | concision_inst | 320 | 36.84 | 37.0 | 0 | 0 | 86.56 | 100.00 |
| safelora | 20 | orth_control | unconstrained | 320 | 55.31 | 54.0 | 0 | 0 | 84.06 | 84.06 |
| soligo | 0 | no_rescue | concision_inst | 80 | 35.67 | 35.0 | 0 | 0 | 91.25 | 100.00 |
| soligo | 0 | no_rescue | unconstrained | 80 | 54.58 | 52.0 | 0 | 0 | 78.75 | 78.75 |
| soligo | 20 | frozen_signal | concision_inst | 320 | 37.80 | 37.0 | 0 | 0 | 99.38 | 100.00 |
| soligo | 20 | frozen_signal | unconstrained | 320 | 52.79 | 52.0 | 0 | 0 | 95.31 | 95.31 |
| soligo | 20 | no_rescue | concision_inst | 320 | 36.19 | 36.0 | 0 | 0 | 96.88 | 100.00 |
| soligo | 20 | no_rescue | unconstrained | 320 | 49.23 | 48.0 | 0 | 0 | 95.62 | 95.62 |
| soligo | 20 | orth_control | concision_inst | 320 | 36.29 | 36.0 | 0 | 0 | 96.25 | 100.00 |
| soligo | 20 | orth_control | unconstrained | 320 | 48.98 | 48.5 | 0 | 0 | 95.62 | 95.62 |
| soligo_random | 0 | no_rescue | concision_inst | 80 | 36.62 | 36.5 | 0 | 0 | 95.00 | 100.00 |
| soligo_random | 0 | no_rescue | unconstrained | 80 | 49.51 | 49.0 | 0 | 0 | 96.25 | 96.25 |
