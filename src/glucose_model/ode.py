"""Reduced meal-plus-wearable ODE model for glucose dynamics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class ODEParameters:
    """Positive model parameters. Rates are per minute and time constants are minutes."""

    k1: float = 0.06
    k2: float = 0.025
    k_g: float = 0.010
    rho: float = 1.5
    eta: float = 0.025
    tau_hr: float = 8.0
    tau_activity: float = 45.0

    def validate(self) -> None:
        if any(value <= 0 for value in self.__dict__.values()):
            raise ValueError("All ODE parameters must be positive.")


def activity_from_heart_rate(hr_bpm: np.ndarray, baseline_hr: float) -> np.ndarray:
    """Return a nonnegative, dimensionless fractional HR elevation."""
    safe_baseline = max(float(baseline_hr), 1.0)
    return np.maximum(0.0, (np.asarray(hr_bpm, dtype=float) - safe_baseline) / safe_baseline)


def simulate_glucose(
    frame: pd.DataFrame,
    parameters: ODEParameters,
    glucose_baseline: float | None = None,
    initial_glucose: float | None = None,
    activity_multiplier: np.ndarray | None = None,
    hr_baseline: float | None = None,
) -> pd.DataFrame:
    """Simulate the ODE on an ordered, regularly sampled canonical participant frame.

    Defaults use only data available at the start of the window: the glucose baseline
    and initial glucose are the first observed CGM value. The HR baseline defaults to
    the 10th percentile of the window's HR. Without any HR, activity input is zero.
    """
    parameters.validate()
    required = {"timestamp", "meal_input_g_min", "hr_bpm", "cgm_mgdl"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    work = frame.copy().sort_values("timestamp").reset_index(drop=True)
    if len(work) < 2:
        raise ValueError("At least two rows are required for simulation.")
    timestamps = pd.to_datetime(work["timestamp"])
    elapsed_minutes = (timestamps - timestamps.iloc[0]).dt.total_seconds().to_numpy() / 60.0
    if np.any(np.diff(elapsed_minutes) <= 0):
        raise ValueError("Timestamps must be strictly increasing.")

    observed = pd.to_numeric(work["cgm_mgdl"], errors="coerce").to_numpy(dtype=float)
    valid_glucose = observed[np.isfinite(observed)]
    if len(valid_glucose) == 0:
        raise ValueError("No observed CGM values are available.")
    g_baseline = float(valid_glucose[0] if glucose_baseline is None else glucose_baseline)
    g_initial = float(valid_glucose[0] if initial_glucose is None else initial_glucose)
    hr = pd.to_numeric(work["hr_bpm"], errors="coerce").ffill().bfill().to_numpy(dtype=float)
    if np.isfinite(hr).any():
        baseline = np.nanpercentile(hr, 10) if hr_baseline is None else hr_baseline
        activity = activity_from_heart_rate(hr, baseline)
    else:
        activity = np.zeros(len(work), dtype=float)
    meal_input = pd.to_numeric(work["meal_input_g_min"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    multiplier = np.ones(len(work), dtype=float) if activity_multiplier is None else np.asarray(activity_multiplier, dtype=float)
    if multiplier.shape != activity.shape:
        raise ValueError("activity_multiplier must have one value per input row.")
    multiplier = np.clip(np.nan_to_num(multiplier, nan=1.0), 0.0, 5.0)

    def signal_at(values: np.ndarray, time: float) -> float:
        index = min(np.searchsorted(elapsed_minutes, time, side="right") - 1, len(values) - 1)
        return float(values[max(index, 0)])

    def rhs(time: float, state: np.ndarray) -> np.ndarray:
        q1, q2, y, a, glucose = state
        meal = signal_at(meal_input, time)
        activity_input = signal_at(activity, time)
        ml_gain = signal_at(multiplier, time)
        rate_appearance = parameters.rho * parameters.k2 * max(q2, 0.0)
        clearance = parameters.eta * ml_gain * max(a, 0.0) * max(glucose, 20.0)
        return np.array(
            [
                meal - parameters.k1 * q1,
                parameters.k1 * q1 - parameters.k2 * q2,
                (activity_input - y) / parameters.tau_hr,
                (y - a) / parameters.tau_activity,
                -parameters.k_g * (glucose - g_baseline) + rate_appearance - clearance,
            ]
        )

    solution = solve_ivp(
        rhs,
        t_span=(float(elapsed_minutes[0]), float(elapsed_minutes[-1])),
        y0=np.array([0.0, 0.0, 0.0, 0.0, g_initial]),
        t_eval=elapsed_minutes,
        max_step=float(np.median(np.diff(elapsed_minutes))),
        rtol=1e-5,
        atol=1e-7,
    )
    if not solution.success:
        raise RuntimeError(f"ODE solver failed: {solution.message}")
    output = work.copy()
    output["predicted_cgm_mgdl"] = solution.y[4]
    output["meal_state_1"] = solution.y[0]
    output["meal_state_2"] = solution.y[1]
    output["activity_fast"] = solution.y[2]
    output["activity_effect"] = solution.y[3]
    output["activity_input"] = activity
    return output



def simulate_windows(
    parameters: ODEParameters,
    carbs: np.ndarray,
    hr: np.ndarray,
    hr_baseline: np.ndarray,
    last: np.ndarray,
    glucose_baseline: np.ndarray,
    context: int,
    bin_minutes: float = 5.0,
    substeps: int = 5,
) -> np.ndarray:
    """Forecast glucose for many windows at once with a fixed-step RK4 (vectorized NumPy).

    `carbs` (g per bin) and `hr` (bpm) have shape (n, context + horizon); bin i covers
    [t_i, t_i + bin_minutes). The meal and activity states start at zero and run over the
    first context - 1 bins, which ends at the forecast origin t_{context-1}. Glucose starts
    there at `last` and is integrated over the next `horizon` bins (meals and activity as
    recorded). Returns glucose at the end of each of those bins, shape (n, horizon).
    Missing HR counts as no activity. Same equations as `simulate_glucose`.
    """
    parameters.validate()
    p = parameters
    horizon = carbs.shape[1] - context
    meal = np.nan_to_num(carbs, nan=0.0) / bin_minutes
    base = np.maximum(np.asarray(hr_baseline, dtype=float), 1.0)[:, None]
    activity = np.nan_to_num(np.maximum(0.0, (hr - base) / base), nan=0.0)
    g_base = np.asarray(glucose_baseline, dtype=float)

    def rhs(state: np.ndarray, meal_in: np.ndarray, activity_in: np.ndarray) -> np.ndarray:
        q1, q2, y, a, glucose = state
        appearance = p.rho * p.k2 * np.maximum(q2, 0.0)
        clearance = p.eta * np.maximum(a, 0.0) * np.maximum(glucose, 20.0)
        return np.stack([
            meal_in - p.k1 * q1,
            p.k1 * q1 - p.k2 * q2,
            (activity_in - y) / p.tau_hr,
            (y - a) / p.tau_activity,
            -p.k_g * (glucose - g_base) + appearance - clearance,
        ])

    dt = bin_minutes / substeps
    state = np.zeros((5, len(last)))
    state[4] = last
    predictions = np.empty((len(last), horizon))
    for i in range(context - 1 + horizon):
        if i == context - 1:
            state[4] = last  # forecast origin: start glucose from the recorded value
        for _ in range(substeps):
            d1 = rhs(state, meal[:, i], activity[:, i])
            d2 = rhs(state + dt / 2 * d1, meal[:, i], activity[:, i])
            d3 = rhs(state + dt / 2 * d2, meal[:, i], activity[:, i])
            d4 = rhs(state + dt * d3, meal[:, i], activity[:, i])
            state = state + dt / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
        if i >= context - 1:
            predictions[:, i - (context - 1)] = state[4]
    return predictions
