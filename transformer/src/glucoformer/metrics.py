"""Participant-level forecast metrics.

Errors are computed per participant first, then averaged, so that participants with
more data do not dominate. Gap-filled target values (y_obs == False) are excluded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STEP_MIN = 5


def per_participant(pred: np.ndarray, y: np.ndarray, y_obs: np.ndarray, meta: pd.DataFrame,
                    horizons_min=(30, 60), subset: np.ndarray | None = None) -> pd.DataFrame:
    rows = []
    sel = np.ones(len(meta), bool) if subset is None else subset
    for h in horizons_min:
        k = h // STEP_MIN - 1
        err = pred[:, k] - y[:, k]
        ok = y_obs[:, k] & sel & np.isfinite(err)
        df = pd.DataFrame({"pid": meta["pid"].to_numpy()[ok], "e": err[ok]})
        g = df.groupby("pid")["e"]
        r = pd.DataFrame({"mae": g.apply(lambda e: np.abs(e).mean()),
                          "rmse": g.apply(lambda e: np.sqrt((e ** 2).mean())),
                          "n": g.size()})
        r["horizon_min"] = h
        rows.append(r.reset_index())
    return pd.concat(rows, ignore_index=True)


def meal_response(pred: np.ndarray, y: np.ndarray, y_obs: np.ndarray, last: np.ndarray,
                  meta: pd.DataFrame, horizon_min: int = 60) -> pd.DataFrame:
    """Post-meal response errors, one row per meal (the shared outcome with the ODE side).

    Uses the forecast whose origin is the meal's own 5-min step (the meal is the last thing
    in the input history) and compares predicted vs. real glucose over the next `horizon_min`:
      * peak       max glucose in (0, horizon]                       mg/dL
      * iAUC       area above the meal-time baseline, trapezoid rule  mg/dL*min
      * t_peak     minutes from the meal to the peak
    The baseline is the reading at meal time. Meals whose horizon contains any gap-filled
    reading are skipped, so every compared value is a real sensor reading.
    """
    H = horizon_min // STEP_MIN
    sel = (meta["min_since_meal"].to_numpy() == 0) & y_obs[:, :H].all(1) & np.isfinite(pred[:, :H]).all(1)
    base = last[sel].astype(float)[:, None]
    out = pd.DataFrame({"pid": meta["pid"].to_numpy()[sel],
                        "origin": meta["origin"].to_numpy()[sel],
                        "horizon_act_kcal": meta["horizon_act_kcal"].to_numpy()[sel]})
    for name, g in (("true", y[sel, :H]), ("pred", pred[sel, :H])):
        traj = np.concatenate([base, g.astype(float)], axis=1)
        inc = np.clip(traj - base, 0, None)
        out[f"peak_{name}"] = g.max(1)
        out[f"t_peak_{name}"] = (g.argmax(1) + 1) * STEP_MIN
        out[f"iauc_{name}"] = STEP_MIN * (inc[:, :-1] + inc[:, 1:]).sum(1) / 2
    out["peak_err"] = out["peak_pred"] - out["peak_true"]
    out["iauc_err"] = out["iauc_pred"] - out["iauc_true"]
    out["t_peak_err"] = out["t_peak_pred"] - out["t_peak_true"]
    return out


def meal_response_per_participant(meals: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute peak / iAUC / time-to-peak error per participant."""
    g = meals.groupby("pid")
    return pd.DataFrame({"peak_mae": g["peak_err"].apply(lambda e: e.abs().mean()),
                         "peak_bias": g["peak_err"].mean(),
                         "iauc_mae": g["iauc_err"].apply(lambda e: e.abs().mean()),
                         "t_peak_mae": g["t_peak_err"].apply(lambda e: e.abs().mean()),
                         "n_meals": g.size()}).reset_index()


def activity_level(horizon_act_kcal: np.ndarray, threshold: float) -> np.ndarray:
    """'high' / 'low' activity in the forecast horizon; '' where activity was not recorded."""
    a = np.asarray(horizon_act_kcal, float)
    return np.where(np.isnan(a), "", np.where(a >= threshold, "high", "low"))


def summarize(pp: pd.DataFrame) -> pd.DataFrame:
    return (pp.groupby("horizon_min")[["mae", "rmse"]]
              .agg(["mean", "std"]).round(2))
