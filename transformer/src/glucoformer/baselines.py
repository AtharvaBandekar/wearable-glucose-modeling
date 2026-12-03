"""Simple forecast baselines. Every learned model must beat these to be worth reporting."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from .windows import FEATURES, WindowSet


def persistence(b: dict) -> np.ndarray:
    H = b["y"].shape[1]
    return np.repeat(b["last"][:, None], H, axis=1)


def linear_extrapolation(b: dict, fit_steps: int = 6) -> np.ndarray:
    """Least-squares slope over the last `fit_steps` (30 min), extended over the horizon."""
    g = b["g_past"][:, -fit_steps:]
    t = np.arange(fit_steps) - (fit_steps - 1)
    slope = ((g - g.mean(1, keepdims=True)) * (t - t.mean())).sum(1) / ((t - t.mean()) ** 2).sum()
    H = b["y"].shape[1]
    return b["last"][:, None] + slope[:, None] * np.arange(1, H + 1)[None]


def _features(b: dict, use_meal: bool, use_wear: bool, n_lags: int = 12) -> np.ndarray:
    gp = b["g_past"]
    lags = gp[:, -n_lags:] - b["last"][:, None]           # shape-only, relative to last value
    feats = [lags, b["last"][:, None]]
    xp = b["x_past"]
    ix = {c: i for i, c in enumerate(FEATURES)}
    if use_meal:
        for c in ["carbs", "protein", "fat", "fiber"]:
            for w in (6, 12, 24, 36):                     # macros in last 30 / 60 / 120 / 180 min
                feats.append(xp[:, -w:, ix[c]].sum(1, keepdims=True))
    if use_wear:
        for c in ["hr", "act_kcal", "mets"]:
            for w in (3, 6, 12):                          # 15 / 30 / 60 min means
                feats.append(xp[:, -w:, ix[c]].mean(1, keepdims=True))
        for c in ["hr_obs", "act_kcal_obs", "mets_obs"]:
            feats.append(xp[:, -6:, ix[c]].mean(1, keepdims=True))
    return np.concatenate(feats, axis=1)


class RidgeForecaster:
    """Multi-output ridge predicting glucose change at every horizon step."""

    def __init__(self, use_meal=False, use_wear=False, alpha=1.0):
        self.use_meal, self.use_wear, self.alpha = use_meal, use_wear, alpha

    def fit(self, ws: WindowSet, max_n: int = 200_000, seed: int = 0):
        rng = np.random.default_rng(seed)
        idx = np.arange(len(ws)) if len(ws) <= max_n else rng.choice(len(ws), max_n, replace=False)
        b = ws.batch(idx)
        X = _features(b, self.use_meal, self.use_wear)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.m = Ridge(alpha=self.alpha).fit((X - self.mu) / self.sd, b["y"] - b["last"][:, None])
        return self

    def predict(self, b: dict) -> np.ndarray:
        X = _features(b, self.use_meal, self.use_wear)
        return b["last"][:, None] + self.m.predict((X - self.mu) / self.sd)
