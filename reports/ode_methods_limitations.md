# ODE track: methods, results and limitations (draft text for the report)

*Atharva's part of the BIOINF 520 report. Numbers come from two places:*
- *ODE: `outputs/ode_folds/`, written by `scripts/run_ode_folds.py` and `scripts/make_ode_report_outputs.py`;*
- *transformer and hybrid: `transformer/outputs/comparison.csv` and `transformer/outputs/postmeal_eval/summary.txt`.*

## Methods

### Model
We used a reduced physiological model of post-meal glucose with five states. It is adapted from three lines of work:
- the glucose-effectiveness term of the Bergman minimal model [1];
- a two-compartment gut absorption model [2, 3];
- heart-rate-driven activity states with exercise-dependent glucose uptake [4, 5, 6].

Continuous insulin was not measured in CGMacros. The model therefore has no insulin compartment and does not claim to represent insulin signaling.

```text
dQ1/dt = u(t) - k1·Q1                    carbohydrate in gut compartment 1 (g)
dQ2/dt = k1·Q1 - k2·Q2                   carbohydrate in gut compartment 2 (g)
Ra(t)  = rho·k2·Q2                       glucose appearance from the meal (mg/dL/min)
dY/dt  = (a(t) - Y) / tau_hr             smoothed activity signal
dA/dt  = (Y - A) / tau_A                 delayed activity effect
dG/dt  = -k_g·(G - Gb) + Ra(t) - eta·A·G modeled glucose (mg/dL)
```

**Inputs**
- **Meals:** `u(t)` is the logged carbohydrate (g), spread evenly over the 5-minute step in which the meal was logged.
- **Activity:** `a(t)` is the fractional rise of heart rate above the participant's resting level, `max(0, (HR − HR_rest) / HR_rest)`.
  - `HR_rest` is the participant's 10th-percentile heart rate.
  - Missing heart rate is treated as no activity.

**Parameters**
- **Fitted:** five parameters (`k1, k2, k_g, rho, eta`), shared by all participants, with positive bounds.
- **Fixed:** `tau_hr = 8 min` and `tau_A = 45 min`.
- **Participant-specific:** only the glucose baseline `Gb`.

### Data and evaluation protocol
The ODE was evaluated on exactly the same data, folds, forecast windows and scoring code as the transformer (Manogna's pipeline in `transformer/`). Concretely:
- **Data:** CGMacros v1.0.0 [7, 8, 9], 45 participants.
- **Glucose:** Dexcom G6 on a 5-minute grid.
- **Meals:** macronutrients used as recorded, with carbohydrate capped at 200 g.
- **Folds:** 5 folds split by participant and stratified by health group (`splits.json`). Each participant is tested exactly once.
- **Windows:** 6 hours of history and a 60-minute forecast.

For every forecast window, the ODE is set up as follows:
1. The meal and activity states are simulated from zero over the 6-hour history.
2. Glucose starts at the recorded value at the forecast time.
3. `Gb` is the median glucose of the preceding 6 hours, so no future glucose is used.
4. The model then runs 12 five-minute steps forward. It is driven by the meals and heart rate recorded during that hour.

This matches the transformer's "future activity" mode (T3f/T4f). It is a scenario forecast, not a live forecast.

**Metrics:** Manogna's `per_participant` (MAE/RMSE at 30 and 60 min) and `meal_response` (peak, iAUC and time-to-peak error over the 60 minutes after each meal). Errors are computed per participant, then averaged across participants.

**Checking the pipeline:** before fitting, we rebuilt the "last value carried forward" (persistence) baseline on our windows. All five published persistence numbers were reproduced exactly (13.02, 19.19, 19.21, 26.72 and 42.01 mg/dL).

### Parameter fitting
In each fold, the five shared parameters were fitted only on the training participants' post-meal windows, meaning forecasts made 0–3 hours after a logged meal. Details:
- every third window was used, about 11,400–11,800 windows per fold;
- `scipy.optimize.least_squares` with bounds;
- residuals only at recorded (not gap-filled) glucose values.

Validation participants were scored but not used for tuning, and test participants were never used in fitting. All five fits converged (18–23 function evaluations).

To make fitting tractable, forecasts were integrated with a vectorized fixed-step Runge–Kutta (RK4, 1-minute step) solver. On a test meal-and-activity scenario it matches `scipy.integrate.solve_ivp` to within 0.5 mg/dL.

### Sensitivity analysis
We simulated the fitted model (mean of the five fold estimates) with `solve_ivp`:
- a 60 g carbohydrate meal at t = 0;
- glucose baseline 100 mg/dL and resting heart rate 70 bpm;
- the same 30-minute activity bout (heart rate 105 bpm, a 50% rise), starting 30 minutes before the meal or 0, 30, 60, 90 or 120 minutes after it.

We report peak glucose and the 3-hour incremental AUC, each relative to no activity. **This is a model-based sensitivity analysis, not an observed effect.**

## Results

### Forecast error on held-out participants
Mean across participants, mg/dL:

| Model | All windows, 30 min | All windows, 60 min | Post-meal, 30 min | Post-meal, 60 min | Meal peak error (60 min) |
|---|---|---|---|---|---|
| Last value carried forward | 13.02 | 19.19 | 19.21 | 26.72 | 42.01 |
| **ODE (this work)** | **12.41** | **17.23** | **17.61** | **23.03** | **29.89** |
| Hybrid (ODE + T4f activity multiplier) | 11.95 | 16.70 | 16.83 | 22.15 | 29.12 |
| Transformer T3f (meals) | 10.74 | 15.55 | 15.15 | 21.03 | 25.35 |
| Transformer T4f (meals + wearables) | 10.67 | 15.52 | 14.94 | 20.75 | 25.81 |

All rows use the scenario mode, so the models receive the meals and activity recorded during the forecast hour.
- **ODE vs persistence and transformers:** the ODE was more accurate than persistence on every metric but less accurate than both transformers.
- **The hybrid:** it keeps these ODE parameters fixed and adds a per-step multiplier on the activity term, learned from the frozen T4f transformer. Its method and the paired tests are in Manogna's section.
- **Hybrid vs ODE:** the hybrid lowered the ODE's post-meal MAE by 0.78 mg/dL at 30 min and 0.88 mg/dL at 60 min.

- **Post-meal MAE (ODE):** 17.61 ± 5.30 at 30 min and 23.03 ± 9.03 at 60 min (mean ± SD across participants). RMSE was 23.71 and 30.62 mg/dL.
- **Meal response** (1,610 meals):
  - peak error 29.89 ± 13.62 mg/dL;
  - mean peak bias −16.44 mg/dL, so the ODE tends to under-predict post-meal peaks;
  - iAUC error 831 ± 374 mg/dL·min;
  - time-to-peak error 15.0 ± 7.0 min.
- **By fold:** post-meal MAE ranged from 16.22 to 20.67 mg/dL at 30 min and from 20.85 to 27.96 mg/dL at 60 min. Fold 4 was the hardest.

### By health group
Post-meal MAE, mg/dL (`report/errors_by_group.csv`):

| Horizon | Model | Healthy | Prediabetes | T2D |
|---|---|---|---|---|
| 30 min | ODE | 14.76 | 16.47 | 21.97 |
| 30 min | Last value carried forward | 16.22 | 18.44 | 23.28 |
| 60 min | ODE | 17.45 | 20.90 | 31.46 |
| 60 min | Last value carried forward | 19.64 | 25.29 | 35.95 |

The ODE had lower error than persistence in every group. Error grew with dysglycemia, the same pattern seen for the transformer.

### Parameter estimates
Mean ± SD over the 5 folds; full table with bounds in `report/parameter_table.md`.

| Parameter | Estimate |
|---|---|
| `k1` | 0.0478 ± 0.0006 /min |
| `k2` | 0.0477 ± 0.0006 /min |
| `k_g` | 0.0066 ± 0.0005 /min |
| `rho` | 0.77 ± 0.06 mg/dL per g |
| `eta` | 0.0022 ± 0.0003 /min per unit fractional HR rise |

The estimates were very stable across folds.

### Figures
- **`fig_ode_observed_vs_predicted.png`:** recorded glucose and the ODE's 60-minute forecast from each logged meal for three held-out participants. Each is the participant with the median post-meal 60-minute MAE in their group: 031 healthy, 026 prediabetes, 005 T2D.
  - The model follows several logged-meal rises closely.
  - It misses large rises that have no logged meal nearby, or that are larger than the logged carbohydrate implies.
- **`fig_activity_timing.png`:** the sensitivity analysis.
  - In the model, a bout from 30 minutes before to 30 minutes after the meal lowered the 3-hour iAUC by 255–308 mg/dL·min, about 6–8% of 4,065 mg/dL·min with no activity.
  - It lowered peak glucose by only 1.5–2.2 mg/dL.
  - Later bouts mainly lowered glucose after the peak (iAUC −45 to −186 mg/dL·min for bouts at 60–120 minutes).
  - The effect is small because the fitted activity coefficient `eta` is small.
  - The hybrid's learned multipliers averaged 1.15–1.71 per fold (Manogna's section). This could mean the fitted `eta` understates activity's effect. The multiplier could also be correcting other ODE errors, because it is learned from everything the transformer sees, not only activity. These timing results describe the fitted ODE, not the true size of the effect.

## Limitations
- **No insulin.** Without insulin measurements, insulin-dependent disposal is absorbed into the shared clearance term `k_g`. Differences in insulin sensitivity between people are not modeled.
- **Identifiability.** The two absorption rates converged to nearly the same value (`k1 ≈ k2`). The data constrain overall absorption timing but cannot separate the two gut compartments.
- **Shared parameters.** Apart from the glucose baseline, all participants share one parameter set. This likely contributes to the higher error in the T2D group.
- **Activity proxy.** Heart rate above a resting percentile is an indirect measure of muscular glucose uptake. Heart rate also rises for reasons other than exercise, and the fitted activity effect was small. Heart rate is measured against each person's 10th percentile, so the activity input is rarely exactly zero. The activity term therefore also acts as a general glucose-lowering term, and the same applies to the hybrid's multiplier. 11 participants had no MET data, so MET was not used as a model input.
- **Meal logging.** Some large glucose rises had no logged meal, and logged carbohydrate estimates are approximate. Implausible entries were capped at 200 g. Only carbohydrate drives the model; protein, fat and fiber are ignored.
- **Horizon and history.** Forecasts cover 60 minutes, shorter than a full 2–3 hour meal response. Meals more than 6 hours before the forecast time are ignored.
- **Scenario mode.** The ODE receives the meals and heart rate recorded during the forecast hour. Its errors are therefore comparable to the transformer's T3f/T4f, not to past-only forecasts.
- **Sensor data.** Glucose comes from a release already interpolated to 1 minute. Short gaps (≤15 minutes) were filled, but filled values were never scored.
- **Observational data.** The sensitivity analysis shows the behavior of the fitted model, not a measured or causal effect of exercise timing. Nothing here is a clinical recommendation.

## References
Seven of the nine were confirmed by search. Two still need checking: reference 6 (volume, pages, DOI) and reference 8 (author list).

1. Bergman RN, Ider YZ, Bowden CR, Cobelli C. Quantitative estimation of insulin sensitivity. *Am J Physiol.* 1979;236(6):E667–E677. doi:10.1152/ajpendo.1979.236.6.E667
2. Hovorka R, Canonico V, Chassin LJ, et al. Nonlinear model predictive control of glucose concentration in subjects with type 1 diabetes. *Physiol Meas.* 2004;25(4):905–920. doi:10.1088/0967-3334/25/4/010
3. Dalla Man C, Rizza RA, Cobelli C. Meal simulation model of the glucose-insulin system. *IEEE Trans Biomed Eng.* 2007;54(10):1740–1749. doi:10.1109/TBME.2007.893506
4. Breton MD. Physical activity—the major unaccounted impediment to closed loop control. *J Diabetes Sci Technol.* 2008;2(1):169–174. doi:10.1177/193229680800200127
5. Dalla Man C, Breton MD, Cobelli C. Physical activity into the meal glucose-insulin model of type 1 diabetes: in silico studies. *J Diabetes Sci Technol.* 2009;3(1):56–67. doi:10.1177/193229680900300107
6. Roy A, Parker RS. Dynamic modeling of exercise effects on plasma glucose and insulin levels. *J Diabetes Sci Technol.* 2007;1(3):338–347. **[Check volume, pages and DOI: the search found the paper (PMC2769581) but did not confirm these details.]**
7. Gutierrez-Osuna R, Kerr D, Mortazavi B, Das A. CGMacros: a scientific dataset for personalized nutrition and diet monitoring (version 1.0.0). PhysioNet. 2025. doi:10.13026/3z8q-x658
8. CGMacros: a pilot scientific dataset for personalized nutrition and diet monitoring. *Sci Data.* 2025;12(1):1557. doi:10.1038/s41597-025-05851-7 **[Add the author list: not confirmed by the search.]**
9. Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. *Circulation.* 2000;101(23):e215–e220.
