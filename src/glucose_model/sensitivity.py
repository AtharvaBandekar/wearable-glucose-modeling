"""Model-based sensitivity analysis: the same activity bout at different times around a meal.

These are simulations of the fitted ODE, not observations or recommendations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .ode import ODEParameters, simulate_glucose


def activity_timing(
    params: ODEParameters,
    offsets_min: tuple[int, ...] = (-30, 0, 30, 60, 90, 120),
    carbs_g: float = 60.0,
    glucose_baseline: float = 100.0,
    resting_hr: float = 70.0,
    bout_hr: float = 105.0,
    bout_min: int = 30,
    duration_min: int = 240,
    step_min: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate one meal at t = 0 with an identical activity bout starting at each offset.

    Returns (curves, summary). `curves` has one row per scenario and time point; `summary`
    gives peak, time to peak and 3-h iAUC above baseline, plus each one's change versus the
    no-activity reference. Time is in minutes relative to the meal.
    """
    start = min(0, *offsets_min)
    minutes = np.arange(start, duration_min + step_min, step_min)
    curves = []
    for offset in [None, *offsets_min]:
        hr = np.full(len(minutes), resting_hr)
        if offset is not None:
            hr[(minutes >= offset) & (minutes < offset + bout_min)] = bout_hr
        carbs = np.where(minutes == 0, carbs_g, 0.0)
        frame = pd.DataFrame({
            "timestamp": pd.Timestamp("2026-01-01") + pd.to_timedelta(minutes, unit="min"),
            "cgm_mgdl": glucose_baseline,
            "hr_bpm": hr,
            "meal_input_g_min": carbs / step_min,
        })
        simulated = simulate_glucose(frame, params, glucose_baseline=glucose_baseline,
                                     initial_glucose=glucose_baseline, hr_baseline=resting_hr)
        curves.append(pd.DataFrame({
            "scenario": "no activity" if offset is None else f"bout at {offset:+d} min",
            "bout_start_min": np.nan if offset is None else offset,
            "minute": minutes,
            "glucose_mgdl": simulated["predicted_cgm_mgdl"].to_numpy(),
        }))
    curves = pd.concat(curves, ignore_index=True)

    rows = []
    for (scenario, bout_start), c in curves.groupby(["scenario", "bout_start_min"], dropna=False, sort=False):
        after = c[(c["minute"] >= 0) & (c["minute"] <= 180)]
        excess = np.clip(after["glucose_mgdl"].to_numpy() - glucose_baseline, 0, None)
        rows.append({
            "scenario": scenario,
            "bout_start_min": bout_start,
            "peak_mgdl": after["glucose_mgdl"].max(),
            "time_to_peak_min": int(after.loc[after["glucose_mgdl"].idxmax(), "minute"]),
            "iauc_0_180_mgdl_min": float(np.trapezoid(excess, after["minute"].to_numpy())),
        })
    summary = pd.DataFrame(rows)
    reference = summary.iloc[0]
    for column in ["peak_mgdl", "iauc_0_180_mgdl_min"]:
        summary[f"{column}_vs_no_activity"] = summary[column] - reference[column]
    return curves, summary
