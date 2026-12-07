"""Leakage-safe sliding windows over the 5-min CGMacros table.

* Windows never cross a segment (gap) boundary, so never cross participants either.
* Scaling statistics are fit on TRAIN participants only (`Scaler.fit`).
* Windows are built per split AFTER splitting -> no window is shared between splits.
* Windows are stored as start indices into one concatenated array (memory-light);
  `WindowSet.batch(idx)` materializes slices.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CONT = ["glucose", "hr", "act_kcal", "mets"]            # z-scored
MACRO = ["carbs", "protein", "fat", "fiber"]             # log1p, scaled, zero stays zero
MASKS = ["meal_flag", "hr_obs", "act_kcal_obs", "mets_obs"]
FEATURES = CONT + MACRO + MASKS                          # model input channel order
COVARIATES = FEATURES[1:]                                # everything except glucose (allowed in horizon)


@dataclass
class Scaler:
    mean: dict
    std: dict

    @classmethod
    def fit(cls, df: pd.DataFrame, glucose_scale: tuple[float, float] | None = (140.0, 50.0)) -> "Scaler":
        """Fit on TRAIN participants only. Glucose uses fixed constants by default so that a
        model pretrained on GlucoFM-Bench and fine-tuned on CGMacros sees identical scaling."""
        mean, std = {}, {}
        for c in CONT:
            mean[c] = float(df[c].mean()) if df[c].notna().any() else 0.0
            std[c] = float(df[c].std()) if df[c].notna().sum() > 1 else 1.0
        if glucose_scale is not None:
            mean["glucose"], std["glucose"] = map(float, glucose_scale)
        for c in MACRO:
            v = np.log1p(df.loc[df[c] > 0, c])
            mean[c] = 0.0
            std[c] = float(v.std()) if len(v) > 1 else 1.0
        return cls(mean, std)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in CONT:
            cols.append(((df[c] - self.mean[c]) / self.std[c]).fillna(0.0).to_numpy())
        for c in MACRO:
            cols.append((np.log1p(df[c].clip(lower=0)) / self.std[c]).fillna(0.0).to_numpy())
        for c in MASKS:
            cols.append(df[c].astype(float).fillna(0.0).to_numpy())
        return np.stack(cols, axis=1).astype(np.float32)

    def to_dict(self):
        return {"mean": self.mean, "std": self.std}


def add_meal_context(df: pd.DataFrame) -> pd.DataFrame:
    """Minutes since the last logged meal (per participant, across gaps)."""
    df = df.sort_values(["pid", "timestamp"]).copy()
    meal_t = df["timestamp"].where(df["meal_flag"] > 0)
    last = meal_t.groupby(df["pid"]).ffill()
    df["min_since_meal"] = (df["timestamp"] - last).dt.total_seconds() / 60.0
    return df


class WindowSet:
    def __init__(self, df: pd.DataFrame, pids: list[str], scaler: Scaler, context: int, horizon: int,
                 stride: int = 1, postmeal_hours: float = 3.0):
        d = df[df["pid"].isin(pids) & (df["segment"] >= 0)].sort_values(["pid", "timestamp"])
        self.context, self.horizon = context, horizon
        L, H = context, horizon

        x_parts, g_parts, o_parts, starts, meta = [], [], [], [], []
        offset = 0
        for (pid, seg), s in d.groupby(["pid", "segment"], sort=True):
            n = len(s)
            x_parts.append(scaler.transform(s))
            g_parts.append(s["glucose"].to_numpy(np.float32))
            o_parts.append(s["glucose_obs"].to_numpy(np.int8))
            if n >= L + H:
                st = np.arange(0, n - L - H + 1, stride)
                starts.append(st + offset)
                org = st + L - 1
                # mean activity calories over (origin, origin+H] -- used to stratify errors by activity
                fut_mean = s["act_kcal"].reset_index(drop=True).rolling(H, min_periods=1).mean().shift(-H)
                horizon_act = fut_mean.to_numpy()[org]
                meta.append(pd.DataFrame({
                    "pid": pid,
                    "origin": s["timestamp"].to_numpy()[org],
                    "min_since_meal": s["min_since_meal"].to_numpy()[org],
                    "horizon_act_kcal": horizon_act,
                }))
            offset += n

        self.x = np.concatenate(x_parts)
        self.g = np.concatenate(g_parts)
        self.gobs = np.concatenate(o_parts)
        self.starts = np.concatenate(starts) if starts else np.zeros(0, dtype=int)
        self.meta = pd.concat(meta, ignore_index=True) if meta else pd.DataFrame()
        if len(self.meta):
            self.meta["postmeal"] = self.meta["min_since_meal"].between(0, postmeal_hours * 60)
        self.postmeal = self.meta["postmeal"].to_numpy(bool) if len(self.meta) else np.zeros(0, bool)
        self.g_mean, self.g_std = scaler.mean["glucose"], scaler.std["glucose"]

    def __len__(self):
        return len(self.starts)

    def batch(self, idx) -> dict:
        idx = np.asarray(idx)
        L, H = self.context, self.horizon
        s = self.starts[idx]
        past = s[:, None] + np.arange(L)[None]
        fut = s[:, None] + L + np.arange(H)[None]
        return {
            "x_past": self.x[past],                       # (B, L, F) scaled
            "x_future": self.x[fut][:, :, 1:],            # (B, H, F-1) covariates only, NO glucose
            "g_past": self.g[past],                       # (B, L) mg/dL
            "y": self.g[fut],                             # (B, H) mg/dL
            "y_obs": self.gobs[fut].astype(bool),         # (B, H) True = real (not gap-filled) reading
            "last": self.g[s + L - 1],                    # (B,) mg/dL
            "postmeal": self.postmeal[idx],               # (B,) origin within postmeal_hours of a meal
        }
