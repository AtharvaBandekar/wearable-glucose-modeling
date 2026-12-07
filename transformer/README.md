# Wearable-informed glucose modeling — transformer side

BIOINF 520 (Atharva Bandekar & Manogna Seetharam). This repo covers Person 1's work: the data, the splits, the baselines and the transformer. The ODE / hybrid side plugs into the shared files listed below.

## Environment
The project venv lives at `.venv/` (about 6 GB, with PyTorch 2.4 built for CUDA 12.4). The Slurm jobs activate it automatically.
```bash
source .venv/bin/activate                      # use it in an interactive shell
# to rebuild from scratch:
python3 -m venv .venv && .venv/bin/pip install --no-cache-dir -r requirements.txt
```

## Run order

| Step | Command | Where |
|---|---|---|
| 0 Download | `bash slurm/submit_data_pipeline.sh <acct>` (download → preprocess chained) or `bash scripts/00_download_data.sh` | standard partition |
| 1 Standardize CGMacros → 5-min | `python3 scripts/01_preprocess_cgmacros.py` | login OK (~20 s) |
| 2 Participant splits | `python3 scripts/02_make_splits.py` | login OK |
| 3 Baselines | `python3 scripts/03_run_baselines.py` | login OK (~2 min) |
| 4 Pretraining table | `python3 scripts/04_prepare_pretrain.py` | login OK |
| 5 Pretrain + ablation grid | `bash slurm/submit_ablation.sh <acct>` | GPU partition |
| 5b Future-activity runs (T3f, T4f) | `bash slurm/submit_future.sh <acct>` (needs `outputs/pretrain/best.pt`) | GPU partition |
| 6 Comparison table | `python3 scripts/06_summarize.py` | login OK |
| 7 Post-meal evaluation | `python3 scripts/07_postmeal_eval.py`: peak / iAUC / time-to-peak error per meal, error by activity level and health group, paired tests | login OK (~1 min) |
| 5c Fine-tuning improvements (T3f/T4f `_reg`, `_pmw`) | `bash slurm/submit_tuning.sh <acct>`; pick the setting by validation error (`run.json` → `best_val_mae`) | GPU partition |
| 8 Result figures | `python3 scripts/08_figures.py` → `outputs/figures/fig1..5` | login OK |
| 9 Data report | `python3 scripts/09_data_report.py` → `outputs/data_report.md`, `outputs/figures/data_*` | login OK |

**Two forecasting modes.** By default the model sees only the past (a real forecast). With `--future-covariates` (`FUTURE=1` in `slurm/finetune.sbatch`) it also gets the meals and activity actually recorded during the next hour. This is a "what happens if they're active after the meal" scenario, which matches how the ODE uses observed activity. Report the two modes separately: the scenario mode uses information that a live forecast wouldn't have.

**Meal response metrics** (`metrics.meal_response`): the forecast made at each meal is compared with the recorded glucose over the next `windows.meal_response_min` minutes (peak, iAUC above the meal-time reading, time to peak). The ODE side should score its simulations with the same function.

Smoke test of any training run (CPU, about 1 min): `python3 scripts/05_train.py --stage finetune --fold 0 --variant gmw --smoke`

## Files shared with the ODE side
See [HANDOFF.md](HANDOFF.md) for how to score the ODE and hybrid. The draft write-up is [docs/report_draft.md](docs/report_draft.md).

- `data/processed/cgmacros_5min.parquet`: one row per participant per 5 min
- `data/processed/splits.json`: 5 participant-disjoint folds (train / val / test), stratified by A1c group
- `src/glucoformer/metrics.py`: participant-level MAE/RMSE at 30 and 60 min. **Use the same code for the ODE and hybrid models.**
- `GlucoFormer(...)["activity_effect"]`: a(t) ≥ 0 per 5-min step over the horizon, the hook for the hybrid model

## Data decisions (and why)
- **Target CGM is Dexcom G6.** Its native sampling is 5 min. Libre Pro is natively 15 min and was interpolated to 1 min in the release, which makes its errors look artificially low. Switch with `data.target_sensor`.
- **Glucose gaps.** Gaps of 15 min or less are linearly filled. Longer gaps split the series into segments, and windows never cross a segment. Filled targets are excluded from metrics (`y_obs`).
- **Wearables.** HR is averaged over each 5-min bin, activity calories are summed, and METs are averaged (stored ×10 in the raw data). 11 participants have no `METs` column, so every wearable channel gets an `*_obs` mask instead of zero-imputation alone.
- **Meals.** Meals are event features (log1p macros at the meal-start step), used **as recorded**. The data dictionary defines the macros as the amount in the consumed meal. "Amount Consumed" is not used, because its coding differs between files (0–100 %, 1–9, or up to 900). A few implausible entries (e.g. 761 g carbs) are capped (`data.meal_caps`).
- **Leakage controls:**
  - Splits are by participant.
  - Covariate scaling is fit on training participants only.
  - Glucose uses fixed scaling (140 ± 50 mg/dL), identical in pretraining and fine-tuning.
  - Model and alpha selection use the validation participants only.
- **GlucoFM-Bench contains CGMacros.** CGMacros is excluded from pretraining (`pretrain.exclude_datasets`). Otherwise the test participants would be seen during pretraining.
- **Post-meal subset.** These are windows whose forecast origin falls 0–3 h after a logged meal.

## Ablation grid
| Tag | Pretrained | Inputs |
|---|---|---|
| T1_g_scratch | no | glucose |
| T2_g_pre | yes | glucose |
| T3_gm_pre | yes | + meals |
| T4_gmw_pre | yes | + meals + wearables |

T4 vs T3 shows whether wearables help. T2 vs T1 shows whether pretraining helps.
