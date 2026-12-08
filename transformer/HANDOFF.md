# Hand-off: transformer side → ODE / hybrid side

From Manogna to Atharva. This covers what is ready, how to score the ODE so the three models are directly comparable, and three decisions we need to make together.

## 1. Files to use

| File | What it is |
|---|---|
| `data/processed/cgmacros_5min.parquet` | All 45 participants on a 5-min grid. Glucose is Dexcom G6 (`glucose`; Libre is in `glucose_alt`). Also `hr`, `act_kcal` (kcal per 5 min), `mets`, meal macros at the meal-start step, `*_obs` columns saying whether each value was really recorded, and `segment` (-1 = unusable; a new segment starts after any gap longer than 15 min). |
| `data/processed/participants.csv` | One row per participant, including `group` (healthy / prediabetes / t2d) and A1c. |
| `data/processed/splits.json` | 5 folds. Each participant is in exactly one test fold. Use the same folds for the ODE. |
| `src/glucoformer/metrics.py` | The scoring code. Use it for the ODE and the hybrid so every model is scored identically. |
| `outputs/finetune/T4f_gmw_pre_future/fold*/best.pt` | Trained transformer checkpoints, one per fold (meals + wearables, future-activity mode). |
| `outputs/postmeal_eval/summary.txt` | Current transformer and baseline results. |

The raw and processed data are not in git (licence: CC BY-NC-SA 4.0). Rebuild them with `bash scripts/00_download_data.sh`, then scripts `01` and `02`.

## 2. How to score the ODE

For each test participant in each fold:

1. For every logged meal, start the ODE at the meal time from the real glucose reading at that moment.
2. Drive it with the meal macros and the **activity actually recorded** over the next 60 min.
3. Put its predicted glucose for the 12 following 5-min steps into an array `pred` of shape (n_windows, 12). Use the same windows as the transformer: build them with `WindowSet` from `src/glucoformer/windows.py`, which also gives `y`, `y_obs`, `last` and `meta`.
4. Score with `metrics.meal_response(pred, y, y_obs, last, meta, 60)` (peak, iAUC and time-to-peak error per meal) and with `metrics.per_participant(...)` (MAE/RMSE at 30 and 60 min).
5. Save the predictions as `outputs/finetune/ODE/fold{k}/test_predictions.npz` (keys `pred`, `y`, `y_obs`, `last`) plus `test_meta.parquet`. `scripts/07_postmeal_eval.py` then puts the ODE in the same tables and paired tests automatically.

**Compare the ODE with T3f / T4f**, which also see the activity recorded after the meal, not with T3 / T4, which see only the past.

## 3. Results so far (transformer side, after the meal fix)

Post-meal MAE in mg/dL, mean over 45 participants:

| Model | 30 min | 60 min | Peak error, 60 min after meal |
|---|---|---|---|
| Last value carried forward | 19.2 | 26.7 | 42.0 |
| Ridge + meals + wearables | 16.0 | 22.9 | 27.9 |
| T3f transformer + meals | 15.2 | 21.0 | 25.4 |
| T4f transformer + meals + wearables | 14.9 | 20.8 | 25.8 |

- Wearables lower post-meal error only when the model sees activity after the meal. In high-activity windows: −0.48 mg/dL at 30 min (p = 0.07) and −0.54 at 60 min (p = 0.017). The direction is the same in all three training settings.
- They don't improve peak or iAUC error.
- Errors are largest for the T2D group (17.9 vs 13.0 mg/dL for healthy participants at 30 min).

## 4. Decisions for us to make together

1. **Hybrid design.** The transformer already outputs `activity_effect`, a(t) ≥ 0 per 5-min step over the next hour (`GlucoFormer(...)["activity_effect"]`). The proposal is that a(t) enters your ODE as an extra glucose-uptake term, for example `dG/dt = ... − a(t)·G`. Options:
   - **Two-stage:** freeze the transformer, then fit the ODE parameters and a scale on a(t). Simplest.
   - **End-to-end:** backpropagate through the ODE with `torchdiffeq`, so a(t) is trained by the ODE's glucose error. Stronger. I can write the PyTorch side once your equations are fixed.
2. **Meal-response window.** The transformer forecasts 60 min. If the ODE simulates the full 3 h after a meal, we either report both models at 60 min, or I retrain the transformer with a 3-h horizon (`windows.horizon_steps: 36`).
3. **Unlogged meals.** Some large glucose rises have no logged meal (for example participant 042, about 15:00 on their third day). Neither model can explain these. We should either say so as a limitation, or exclude windows with an unexplained rise.
