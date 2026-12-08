"""Bounded parameter fitting for the reduced glucose ODE."""

from __future__ import annotations

from dataclasses import asdict
from typing import Callable

import numpy as np
from scipy.optimize import least_squares

from .ode import ODEParameters


FIT_NAMES = ("k1", "k2", "k_g", "rho", "eta")
LOWER_BOUNDS = np.array([0.002, 0.002, 0.0002, 0.01, 1e-6])
UPPER_BOUNDS = np.array([0.50, 0.30, 0.10, 10.0, 0.50])


def _parameters_from_vector(vector: np.ndarray, fixed: ODEParameters) -> ODEParameters:
    values = asdict(fixed)
    values.update(dict(zip(FIT_NAMES, vector, strict=True)))
    return ODEParameters(**values)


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

