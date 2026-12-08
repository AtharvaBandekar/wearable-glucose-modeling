# Wearable-informed post-meal glucose forecasting: transformer component

*Draft for the BIOINF 520 report. Items marked **[TODO]** need the ODE / hybrid results (Atharva).*

## Research question
Do wearable signals (heart rate, activity) improve the prediction of post-meal glucose beyond glucose history and meal information? We answer this with a pretrained transformer forecaster, compared against simple baselines here and against a physiological ODE model and an ODE–transformer hybrid (Atharva's part).

## Data
- **CGMacros** (PhysioNet v1.0.0): 45 adults (15 healthy, 16 prediabetes, 14 type 2 diabetes), followed for a median of 10.6 days.
  - Continuous glucose (Dexcom G6, native 5-min sampling).
  - Wrist-worn heart rate, activity calories and METs.
  - 1,699 logged meals with macronutrients.
- **GlucoFM-Bench**: 10 other CGM studies (484 people, 2.7 M readings), used only for glucose-only pretraining. CGMacros is part of GlucoFM-Bench and was removed from the pretraining data so that no test participant was seen during pretraining.

Data facts are in `outputs/data_report.md` and `figures/data_*.png`. Coverage: 90% of steps have a glucose value in the released data; heart rate is recorded 87% of the time, activity calories 92%, METs 71% (11 participants have none). Glucose is in 70–180 mg/dL 96% of the time for the healthy group and 68% for the T2D group.

## Preprocessing
1. Everything is put on a 5-min grid: heart rate and METs are averaged, activity calories summed.
2. Glucose gaps of 15 min or less are linearly filled. Longer gaps split the series. Filled values are never used as targets.
3. Each wearable signal carries a "recorded / missing" indicator instead of being filled with zeros.
4. Meals are events at their start time (log-scaled macros, used as recorded). The data dictionary defines the macros as the amount in the consumed meal. The "Amount Consumed" column was not used, because its coding is inconsistent across participants (0–100 %, 1–9, or up to 900). A few implausible entries were capped (e.g. carbs at 200 g; 9 meals).
5. Input windows are 6 h of history; the target is the next 60 min (12 steps).
6. **Leakage control:**
   - 5-fold cross-validation split by participant and stratified by health group, with 6 validation participants per fold for early stopping.
   - Feature scaling is fitted on training participants only.
   - Glucose uses a fixed scale (140 ± 50 mg/dL), identical in pretraining and fine-tuning.

## Model and training
- **Architecture:** a patch transformer: 30-min patches, 3 encoder layers, d = 96, about 350 k parameters.
  - Glucose and covariates have separate patch embeddings. The covariate embedding starts at zero, so a glucose-only pretrained model can take meals and wearables without changing its initial behaviour.
  - Two learned "future" tokens predict the glucose change from the last reading at each 5-min step.
  - A second head outputs a non-negative activity effect a(t) for the hybrid.
- **Loss:** L1 on the predicted change, over recorded (not gap-filled) values only.
- **Optimisation:** AdamW (lr 3e-4, weight decay 1e-4), one-cycle learning-rate schedule, gradient clipping at 1, early stopping on validation participants (patience 8; 4 in pretraining), keeping the best checkpoint.
- **Ablation:**
  - T1: glucose only, trained from scratch
  - T2: glucose only, pretrained
  - T3: T2 + meals
  - T4: T3 + wearables
  - T3f / T4f: same as T3 / T4, but the model also receives the meals and activity recorded during the forecast hour. This "scenario" mode matches how the ODE is driven by observed activity, and is reported separately from true forecasts.
- **Baselines:** last value carried forward, linear extrapolation, and ridge regression on glucose lags (+ meals, + wearables).
- **Metrics:**
  - MAE / RMSE at 30 and 60 min, computed per participant and then averaged.
  - Post-meal subset: forecasts made 0–3 h after a meal.
  - Meal response: peak, iAUC and time-to-peak error over 60 min, for the forecast made at each meal.
  - Paired Wilcoxon tests across participants.

## Results

**Training** (`figures/fig5_training_curves.png`):
- Pretraining reduced validation MAE from 12.8 to 11.5 mg/dL in 11 epochs.
- In fine-tuning the best epoch came early (epochs 2–15) and validation error then rose: overfitting on only 30 training participants per fold.

**Post-meal accuracy** (`figures/fig2_model_comparison.png`). Post-meal MAE in mg/dL; meal peak error over 60 min after each of 1,610 meals:

| Model | 30 min | 60 min | Meal peak error |
|---|---|---|---|
| Last value | 19.2 | 26.7 | 42.0 |
| Ridge + meals + wearables | 16.0 | 22.9 | 27.9 |
| T1 glucose, no pretraining | 16.3 | 22.5 | 39.1 |
| T2 glucose, pretrained | 16.1 | 22.3 | 38.8 |
| T3 + meals | 15.2 | 21.1 | 25.3 |
| T4 + meals + wearables | 15.2 | 21.1 | 26.5 |
| T3f + meals (scenario) | 15.2 | 21.0 | 25.4 |
| T4f + meals + wearables (scenario) | 14.9 | 20.8 | 25.8 |

**Main findings**
1. **The pretrained transformer beats every baseline.**
   - Meal information gives the largest gain: peak error falls by 13.5 mg/dL from T2 to T3, and the underestimate of the peak shrinks from −38 to −12 mg/dL.
   - Pretraining gives a small gain (T2 vs T1: −0.2 mg/dL).
2. **Wearables add nothing when only past data is used.** T4 vs T3: no significant difference on any metric.
3. **When activity after the meal is known, wearables reduce post-meal error, most clearly when activity is high** (`figures/fig1_wearable_gain.png`). T4f vs T3f:
   - High-activity windows: −0.48 mg/dL at 30 min (p = 0.07) and −0.54 mg/dL at 60 min (p = 0.017); 61–70% of participants improve.
   - All post-meal windows: −0.22 / −0.28 mg/dL (p = 0.08 / 0.13).
   - Knowing future *meals* alone does not help (T3f vs T3: n.s.). The gain comes from the activity signal: T4f beats T4 at every post-meal comparison, p = 0.002–0.046.
   - The effect is small (about 2–3%) and the p-values are not corrected for multiple comparisons.
4. Wearables did not improve the predicted meal peak or iAUC (T4f peak error 25.8 vs 25.4 for T3f).
5. **Errors grow with dysglycaemia** (`figures/fig4_by_group.png`). T4f post-meal MAE at 30 min is 13.0 (healthy), 14.1 (prediabetes) and 17.9 mg/dL (T2D).

**Fine-tuning variants.** To address the early overfitting we tried two more settings for T3f and T4f:
- *Regularised:* lr 1e-4, dropout 0.2, glucose embedding and first encoder layer frozen.
- *Regularised + post-meal loss weight 3.*

Both moved the best epoch later (8–36 instead of 2–15), so overfitting was slower. But neither lowered validation error (mean over folds):

| Setting | T3f | T4f |
|---|---|---|
| Original | 10.26 | 10.19 |
| Regularised | 10.38 | 10.20 |
| + post-meal weight 3 | 10.46 | 10.32 |

We therefore kept the original settings, chosen on validation participants only. On the test participants:
- Post-meal weighting did not improve peak or iAUC error.
- **The direction of the wearable effect held in every setting.** T4f beat T3f in high-activity windows at 30 min by −0.48 / −0.50 / −0.51 mg/dL (p = 0.07 / 0.04 / 0.01). In both variant settings the gain was also significant across all post-meal windows at both horizons (p = 0.01–0.04).
- Overall: a consistent but small benefit, statistically borderline in any single setting.

**[TODO]** ODE and hybrid results on the same folds and meals, scored with the same code.

## Limitations
- 45 participants and about 10 days each: small differences cannot be resolved, and the transformer overfits during fine-tuning.
- Scenario-mode results use activity that a real-time forecaster would not have yet.
- Some glucose rises have no logged meal (see `figures/data_example_day.png`), which limits every model.
- The 60-min meal-response window is shorter than the 2–3 h of a full post-meal response.
- Multiple comparisons are uncorrected.
- The released CGMacros glucose was already interpolated onto a 1-min grid by the dataset authors. About 1.75% of values lie on straight lines across sensor gaps of 20–56 min, and we counted them as observed. This affects all models equally but slightly flatters absolute errors.

## Reproducibility
Every step is a script in `scripts/` (run order in `README.md`). GPU jobs are in `slurm/`. Random seeds are fixed (520).
