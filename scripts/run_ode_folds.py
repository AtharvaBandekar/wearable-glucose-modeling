"""Fit and score the ODE on Manogna's folds, windows and metrics (see transformer/HANDOFF.md).

For each fold: fit the shared ODE parameters on the training participants' post-meal windows,
predict every test window (meals and activity recorded during the hour are given, like her
T3f/T4f "future" mode), score with her metrics, and save predictions in her format.

Before fitting, her persistence baseline is rebuilt on our windows and must reproduce her
published numbers, which shows the data, windows and metrics match hers.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from glucose_model.fit import fit_windows
from glucose_model.ode import simulate_windows
from glucose_model.shared import load_shared_data, window_inputs  # also puts transformer/src on the path
from glucoformer.metrics import meal_response, meal_response_per_participant, per_participant
from glucoformer.windows import Scaler, WindowSet

# Her persistence results: transformer/outputs/comparison.csv and postmeal_eval/summary.txt.
PERSISTENCE_REFERENCE = {
    ("all", 30): 13.02, ("all", 60): 19.19,
    ("postmeal", 30): 19.21, ("postmeal", 60): 26.72,
    ("peak", 60): 42.01,
}


def make_windows(df: pd.DataFrame, fold: dict, pids: list[str], stride: int, windows_cfg: dict) -> WindowSet:
    """Her WindowSet, built exactly as in her baselines script (scaler fit on training participants)."""
    scaler = Scaler.fit(df[df.pid.isin(fold["train"])])
    return WindowSet(df, pids, scaler, windows_cfg["context_steps"], windows_cfg["horizon_steps"],
                     stride, windows_cfg["postmeal_hours"])


def forecaster(ws: WindowSet, df: pd.DataFrame, pids: list[str], idx: np.ndarray):
    """Return (simulate(params) -> (n, horizon) forecasts, her batch dict) for windows `idx`."""
    batch = ws.batch(idx)
    inputs = window_inputs(ws, df, pids, idx)
    glucose_baseline = np.median(inputs["g_past"], axis=1)  # past 6 h only

    def simulate(params):
        return simulate_windows(params, inputs["carbs"], inputs["hr"], inputs["hr_base"],
                                batch["last"], glucose_baseline, ws.context)

    return simulate, batch


def score(model: str, fold: int, pred: np.ndarray, batch: dict, meta: pd.DataFrame,
          windows_cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Her per-participant window errors (all / post-meal) and meal-response errors."""
    rows = []
    for subset, mask in [("all", None), ("postmeal", meta["postmeal"].to_numpy())]:
        pp = per_participant(pred, batch["y"], batch["y_obs"], meta, windows_cfg["eval_horizons_min"], mask)
        pp["subset"], pp["model"], pp["fold"] = subset, model, fold
        rows.append(pp)
    meals = meal_response(pred, batch["y"], batch["y_obs"], batch["last"], meta, windows_cfg["meal_response_min"])
    meals_pp = meal_response_per_participant(meals)
    meals_pp["model"], meals_pp["fold"] = model, fold
    return pd.concat(rows, ignore_index=True), meals_pp


def check_persistence(df: pd.DataFrame, folds: list[dict], windows_cfg: dict) -> None:
    """Stop unless persistence on our windows reproduces her published numbers."""
    windows_pp, meals_pp = [], []
    for fold in folds:
        ws = make_windows(df, fold, fold["test"], 1, windows_cfg)
        batch = ws.batch(np.arange(len(ws)))
        pred = np.repeat(batch["last"][:, None], ws.horizon, axis=1)
        w, m = score("persistence", fold["fold"], pred, batch, ws.meta, windows_cfg)
        windows_pp.append(w)
        meals_pp.append(m)
    windows_pp, meals_pp = pd.concat(windows_pp), pd.concat(meals_pp)
    ours = windows_pp.groupby(["subset", "horizon_min"])["mae"].mean().to_dict()
    ours[("peak", 60)] = meals_pp["peak_mae"].mean()
    for key, expected in PERSISTENCE_REFERENCE.items():
        print(f"persistence check {key}: ours {ours[key]:.2f}, hers {expected:.2f}")
        if abs(round(ours[key], 2) - expected) > 0.011:
            raise SystemExit("Persistence does not match her published numbers; stopping before fitting.")
    print("persistence check passed\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-stride", type=int, default=3, help="Use every n-th training window when fitting.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ode_folds"))
    args = parser.parse_args()

    df, folds, cfg = load_shared_data()
    windows_cfg = cfg["windows"]
    check_persistence(df, folds, windows_cfg)

    windows_pp, meals_pp, params_rows = [], [], []
    for fold in folds:
        k = fold["fold"]
        assert not set(fold["test"]) & (set(fold["train"]) | set(fold["val"])), "test participant in training"

        # Fit on the training participants' post-meal windows only.
        train = make_windows(df, fold, fold["train"], args.fit_stride, windows_cfg)
        simulate, batch = forecaster(train, df, fold["train"], np.flatnonzero(train.postmeal))
        params, status = fit_windows(simulate, batch["y"], batch["y_obs"])

        # Validation participants: reported only, never used for tuning.
        val = make_windows(df, fold, fold["val"], 1, windows_cfg)
        simulate, batch_val = forecaster(val, df, fold["val"], np.flatnonzero(val.postmeal))
        val_error = (simulate(params) - batch_val["y"])[batch_val["y_obs"]]
        params_rows.append({"fold": k, **asdict(params), **status, "n_fit_windows": len(batch["y"]),
                            "val_postmeal_mae_pooled": float(np.abs(val_error).mean())})

        # Predict every test window and save in her format (pred, y, y_obs, last + meta).
        test = make_windows(df, fold, fold["test"], 1, windows_cfg)
        simulate, batch_test = forecaster(test, df, fold["test"], np.arange(len(test)))
        pred = simulate(params)
        fold_dir = args.output_dir / "predictions" / f"fold{k}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(fold_dir / "test_predictions.npz", pred=pred, y=batch_test["y"],
                            y_obs=batch_test["y_obs"], last=batch_test["last"])
        test.meta.to_parquet(fold_dir / "test_meta.parquet", index=False)

        w, m = score("ODE", k, pred, batch_test, test.meta, windows_cfg)
        windows_pp.append(w)
        meals_pp.append(m)
        print(f"fold {k}: fit on {len(batch['y']):,} windows ({status['message']}); "
              f"test post-meal MAE 30/60 min = "
              f"{w[(w.subset == 'postmeal')].groupby('horizon_min')['mae'].mean().round(2).tolist()}")

    windows_pp, meals_pp = pd.concat(windows_pp), pd.concat(meals_pp)
    pd.DataFrame(params_rows).to_csv(args.output_dir / "params_by_fold.csv", index=False)
    windows_pp.to_csv(args.output_dir / "window_errors_per_participant.csv", index=False)
    meals_pp.to_csv(args.output_dir / "meal_response_per_participant.csv", index=False)

    summary = [
        "ODE on Manogna's folds, windows and metrics. Mean +- SD across participants (mg/dL).",
        "",
        windows_pp.groupby(["subset", "horizon_min"])[["mae", "rmse"]].agg(["mean", "std"]).round(2).to_string(),
        "",
        meals_pp[["peak_mae", "peak_bias", "iauc_mae", "t_peak_mae"]].agg(["mean", "std"]).round(2).to_string(),
        f"meals scored: {int(meals_pp['n_meals'].sum())}",
    ]
    (args.output_dir / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n" + "\n".join(summary))


if __name__ == "__main__":
    main()
