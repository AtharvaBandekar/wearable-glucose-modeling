"""Bounded parameter fitting for the reduced glucose ODE."""

from __future__ import annotations

from dataclasses import asdict
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .ode import ODEParameters, simulate_glucose


FIT_NAMES = ("k1", "k2", "k_g", "rho", "eta")
LOWER_BOUNDS = np.array([0.002, 0.002, 0.0002, 0.01, 1e-6])
UPPER_BOUNDS = np.array([0.50, 0.30, 0.10, 10.0, 0.50])


def _parameters_from_vector(vector: np.ndarray, fixed: ODEParameters) -> ODEParameters:
    values = asdict(fixed)
    values.update(dict(zip(FIT_NAMES, vector, strict=True)))
    return ODEParameters(**values)


def split_participants(
    participants: dict[str, pd.DataFrame],
    test_ids: set[str],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Split participant frames into disjoint (train, test) dictionaries by ID."""
    train = {pid: frame for pid, frame in participants.items() if pid not in test_ids}
    test = {pid: frame for pid, frame in participants.items() if pid in test_ids}
    return train, test


def fit_shared_parameters(
    participant_frames: Iterable[pd.DataFrame],
    initial: ODEParameters = ODEParameters(),
) -> tuple[ODEParameters, dict[str, object]]:
    """Fit one bounded parameter vector across training participants only.

    Returns the parameters and the optimizer status, so a fit that stops at its
    evaluation limit is recorded instead of raising.
    """
    frames = [frame.copy() for frame in participant_frames]
    if not frames:
        raise ValueError("At least one training participant frame is required.")

    initial_vector = np.array([getattr(initial, name) for name in FIT_NAMES])

    def residuals(vector: np.ndarray) -> np.ndarray:
        params = _parameters_from_vector(vector, initial)
        all_residuals: list[np.ndarray] = []
        for frame in frames:
            simulated = simulate_glucose(frame, params)
            observed = pd.to_numeric(simulated["cgm_mgdl"], errors="coerce").to_numpy(dtype=float)
            predicted = simulated["predicted_cgm_mgdl"].to_numpy(dtype=float)
            mask = np.isfinite(observed)
            if mask.any():
                all_residuals.append(predicted[mask] - observed[mask])
        if not all_residuals:
            raise ValueError("Training frames contain no observed CGM values.")
        return np.concatenate(all_residuals)

    fitted = least_squares(
        residuals,
        x0=initial_vector,
        bounds=(LOWER_BOUNDS, UPPER_BOUNDS),
        max_nfev=100,
        verbose=0,
    )
    return _parameters_from_vector(fitted.x, initial), _fit_status(fitted)


def fit_windows(
    simulate: Callable[[ODEParameters], np.ndarray],
    y: np.ndarray,
    y_obs: np.ndarray,
    initial: ODEParameters = ODEParameters(),
    max_nfev: int = 200,
) -> tuple[ODEParameters, dict[str, object]]:
    """Fit k1, k2, k_g, rho, eta so that `simulate(params)` matches `y` where `y_obs` is True.

    `simulate` maps parameters to forecasts shaped like `y` (training windows only).
    Returns the parameters and the optimizer status; a non-converged fit is not an error.
    """
    def residuals(vector: np.ndarray) -> np.ndarray:
        return (simulate(_parameters_from_vector(vector, initial)) - y)[y_obs]

    fitted = least_squares(
        residuals,
        x0=np.array([getattr(initial, name) for name in FIT_NAMES]),
        bounds=(LOWER_BOUNDS, UPPER_BOUNDS),
        x_scale="jac",
        max_nfev=max_nfev,
    )
    return _parameters_from_vector(fitted.x, initial), _fit_status(fitted)


def _fit_status(fitted) -> dict[str, object]:
    return {
        "success": bool(fitted.success),
        "status": int(fitted.status),
        "message": str(fitted.message),
        "cost": float(fitted.cost),
        "n_evaluations": int(fitted.nfev),
    }

