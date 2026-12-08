"""PyTorch port of Atharva's reduced meal + activity ODE (glucose_model.ode.simulate_windows).

Same equations, same fixed-step RK4 (5 substeps per 5-min bin), same inputs, so that gradients
can flow from the glucose forecast into a per-step activity multiplier m(t) produced by the
transformer (the hybrid). With m == 1 it reproduces simulate_windows (checked in
scripts/10_hybrid.py --check-port).

    q1' = meal - k1 q1                    q2' = k1 q1 - k2 q2
    y'  = (activity - y) / tau_hr         a'  = (y - a) / tau_activity
    G'  = -k_g (G - G_base) + rho k2 q2 - eta * m(t) * a * G

activity = max(0, (HR - HR_base) / HR_base); meal = carbs per bin / 5 (g/min).
"""
from __future__ import annotations

import numpy as np
import torch

BIN_MIN = 5.0
SUBSTEPS = 5


def _rhs(state, meal_in, act_in, m, p, g_base):
    q1, q2, y, a, g = state
    appearance = p["rho"] * p["k2"] * q2.clamp(min=0.0)
    clearance = p["eta"] * m * a.clamp(min=0.0) * g.clamp(min=20.0)
    return (meal_in - p["k1"] * q1,
            p["k1"] * q1 - p["k2"] * q2,
            (act_in - y) / p["tau_hr"],
            (y - a) / p["tau_activity"],
            -p["k_g"] * (g - g_base) + appearance - clearance)


def _rk4_bin(state, meal_in, act_in, m, p, g_base, dt):
    for _ in range(SUBSTEPS):
        d1 = _rhs(state, meal_in, act_in, m, p, g_base)
        s2 = tuple(s + dt / 2 * d for s, d in zip(state, d1))
        d2 = _rhs(s2, meal_in, act_in, m, p, g_base)
        s3 = tuple(s + dt / 2 * d for s, d in zip(state, d2))
        d3 = _rhs(s3, meal_in, act_in, m, p, g_base)
        s4 = tuple(s + dt * d for s, d in zip(state, d3))
        d4 = _rhs(s4, meal_in, act_in, m, p, g_base)
        state = tuple(s + dt / 6 * (a + 2 * b + 2 * c + e) for s, a, b, c, e in zip(state, d1, d2, d3, d4))
    return state


def ode_inputs(carbs: np.ndarray, hr: np.ndarray, hr_base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Meal input (g/min) and dimensionless activity, exactly as simulate_windows builds them."""
    meal = np.nan_to_num(carbs, nan=0.0) / BIN_MIN
    base = np.maximum(np.asarray(hr_base, float), 1.0)[:, None]
    act = np.nan_to_num(np.maximum(0.0, (hr - base) / base), nan=0.0)
    return meal, act


@torch.no_grad()
def origin_state(meal: torch.Tensor, act: torch.Tensor, last: torch.Tensor, g_base: torch.Tensor,
                 p: dict, context: int) -> tuple:
    """Integrate the context bins (no multiplier, no gradient); glucose is reset to `last` at the origin."""
    n = last.shape[0]
    z = torch.zeros(n, dtype=last.dtype, device=last.device)
    state = (z, z.clone(), z.clone(), z.clone(), last.clone())
    one = torch.ones_like(last)
    for i in range(context - 1):
        state = _rk4_bin(state, meal[:, i], act[:, i], one, p, g_base, BIN_MIN / SUBSTEPS)
    return state[:4] + (last.clone(),)


def forecast(state0: tuple, meal: torch.Tensor, act: torch.Tensor, mult: torch.Tensor,
             p: dict, g_base: torch.Tensor, context: int) -> torch.Tensor:
    """Integrate the horizon from the origin state with multiplier `mult` (n, horizon). Differentiable."""
    horizon = mult.shape[1]
    state, out = state0, []
    for h in range(horizon):
        i = context - 1 + h
        state = _rk4_bin(state, meal[:, i], act[:, i], mult[:, h], p, g_base, BIN_MIN / SUBSTEPS)
        out.append(state[4])
    return torch.stack(out, dim=1)
