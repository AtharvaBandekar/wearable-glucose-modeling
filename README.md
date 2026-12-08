# Wearable-informed glucose modeling

BIOINF 520 course project (Atharva Bandekar and Manogna Seetharam). Do wearable signals (heart rate, activity) improve post-meal glucose forecasts in CGMacros? We answer this with three models, all scored on the same data, folds, windows and metrics:

| Model | Owner | Where |
|---|---|---|
| Reduced physiological ODE (meal absorption + heart-rate activity term) | Atharva | repository root: `src/glucose_model/`, `scripts/` |
| Pretrained patch transformer, baselines, data pipeline and folds | Manogna | `transformer/` (see [its README](transformer/README.md)) |
| Hybrid: the fitted ODE plus an activity multiplier learned by the transformer | Manogna, built on the ODE | `transformer/scripts/10_hybrid.py` |

How the two halves connect is described in [transformer/HANDOFF.md](transformer/HANDOFF.md). This is a course project, not a clinical tool.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"            # the ODE side
python -m pip install -r transformer/requirements.txt   # only for the transformer and hybrid (PyTorch, GPU)
```

## Run order

1. **Download CGMacros v1.0.0** (about 627 MB, CC BY-NC-SA 4.0; not in git).
   - For the ODE: `python scripts/download_cgmacros.py`, which saves to `data/raw/cgmacros/`.
   - For the transformer: `bash transformer/scripts/00_download_data.sh`, which saves to `transformer/data/raw/`.
2. **Fit and score the ODE on the shared folds:** `python scripts/run_ode_folds.py`, which writes to `outputs/ode_folds/`.
   - It uses the transformer side's preprocessing, `splits.json`, windows and metrics from `transformer/`, so both models see identical data.
3. **Make the ODE report outputs:** `python scripts/make_ode_report_outputs.py`, which writes to `outputs/ode_folds/report/`. This builds:
   - the parameter table;
   - errors by health group;
   - the observed-vs-predicted figure;
   - the activity-timing sensitivity analysis.
4. **Train the transformer:** follow the run order in [transformer/README.md](transformer/README.md). The training runs are Slurm jobs on Great Lakes.
5. **Hybrid:** `bash transformer/slurm/submit_hybrid.sh <account>`. It refits the ODE with step 2's script, then trains the hybrid. It expects a clone of this repository at `~/wearable-glucose-modeling`.
6. **Comparison tables and figures:** `python3 scripts/06_summarize.py && python3 scripts/07_postmeal_eval.py && python3 scripts/08_figures.py`, run from inside `transformer/`. These put the ODE, the hybrid and every transformer in the same tables.

Tests: `python -m pytest -q`.

## Where results and write-up live

| What | Where |
|---|---|
| ODE metrics, fitted parameters, per-fold predictions | `outputs/ode_folds/` |
| ODE figures and tables for the report | `outputs/ode_folds/report/` |
| ODE methods, results and limitations text | [reports/ode_methods_limitations.md](reports/ode_methods_limitations.md) |
| All-model comparison and paired tests | `transformer/outputs/comparison.csv`, `transformer/outputs/postmeal_eval/summary.txt` |
| Transformer and three-model write-up | [transformer/docs/report_draft.md](transformer/docs/report_draft.md) |

## Data decisions
- **Glucose:** Dexcom G6, set by `data.target_sensor` in `transformer/configs/default.yaml`. Dexcom reads every 5 minutes natively; Libre reads every 15 minutes and was interpolated in the release.
- **Participants and folds:** all 45 participants, in 5 participant-disjoint folds from `transformer/data/processed/splits.json`.
- **Meals:** macronutrients are used as recorded. Carbohydrate is capped at 200 g. "Amount Consumed" is not used, because its coding differs between files.

## Folder layout

```text
src/glucose_model/   ODE, RK4 window simulator, fitting, sensitivity analysis, shared-data loader
scripts/             download, ODE fold evaluation, ODE report outputs
tests/               ODE behavior checks
reports/             ODE report text
data/raw/            downloaded CGMacros, ignored by git
outputs/ode_folds/   ODE results (only report/ is tracked by git)
transformer/         data pipeline, splits, baselines, transformer, hybrid
```
