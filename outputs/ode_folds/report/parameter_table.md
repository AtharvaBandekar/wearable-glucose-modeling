| Parameter | Units | Meaning | Status | Bounds | Mean ± SD over 5 folds | Range |
|---|---|---|---|---|---|---|
| `k1` | 1/min | gut transfer, compartment 1 to 2 | fitted (shared) | 0.002 – 0.5 | 0.04775 ± 0.00062 | 0.04723 – 0.04875 |
| `k2` | 1/min | absorption from compartment 2 | fitted (shared) | 0.002 – 0.3 | 0.04771 ± 0.0006 | 0.04722 – 0.04869 |
| `k_g` | 1/min | return of glucose toward baseline | fitted (shared) | 0.0002 – 0.1 | 0.006586 ± 0.00048 | 0.005901 – 0.007056 |
| `rho` | mg/dL per g | glucose rise per gram of absorbed carbohydrate | fitted (shared) | 0.01 – 10 | 0.7668 ± 0.057 | 0.711 – 0.8376 |
| `eta` | 1/min per unit activity | extra glucose clearance per unit fractional HR rise | fitted (shared) | 1e-06 – 0.5 | 0.002155 ± 0.0003 | 0.001712 – 0.002523 |
| `tau_hr` | min | heart-rate smoothing time constant (fixed) | fixed | — | 8 ± 0 | 8 – 8 |
| `tau_activity` | min | delayed activity-effect time constant (fixed) | fixed | — | 45 ± 0 | 45 – 45 |
