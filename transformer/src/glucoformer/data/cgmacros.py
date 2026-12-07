"""Load raw CGMacros participant CSVs and standardize them to a 5-minute grid.

Raw facts (checked against the PhysioNet v1.0.0 release):
  * Rows are on a 1-minute grid; both CGMs are linearly interpolated onto it.
    Dexcom G6 is natively 5-min, Libre Pro natively 15-min.
  * Column sets differ between participants: ~11 have `Intensity` instead of `METs`,
    one has `Steps`, header whitespace varies ("Amount Consumed ").
  * METs are stored x10.
  * Meals are single rows at meal start with macro estimates.

Output schema (one row per participant per 5-min step):
  pid, timestamp, segment,
  glucose (target CGM, mg/dL), glucose_obs (1 = real value, 0 = gap/filled),
  glucose_alt (other CGM, for sensitivity analysis),
  hr, act_kcal, mets  (+ *_obs masks),
  meal_flag, carbs, protein, fat, fiber, meal_kcal
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

GRID = "5min"
STEP_MIN = 5

SENSOR_COLS = {"dexcom": "Dexcom GL", "libre": "Libre GL"}
MACROS = ["carbs", "protein", "fat", "fiber", "meal_kcal"]
WEARABLES = ["hr", "act_kcal", "mets"]


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df.columns = [c.strip() for c in df.columns]
    return df


def load_raw(path: Path) -> pd.DataFrame:
    df = _clean_columns(pd.read_csv(path))
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.drop_duplicates("Timestamp").sort_values("Timestamp").set_index("Timestamp")
    # Re-index to a complete 1-min grid so true gaps become NaN rather than missing rows.
    full = pd.date_range(df.index.min().floor("min"), df.index.max().ceil("min"), freq="1min")
    return df.reindex(full)


def to_grid(raw: pd.DataFrame, pid: str, target_sensor: str = "dexcom",
            max_fill_steps: int = 3, min_segment_steps: int = 36) -> pd.DataFrame:
    """Aggregate 1-min raw data to the 5-min grid and mark gaps / segments."""
    tgt = SENSOR_COLS[target_sensor]
    alt = SENSOR_COLS["libre" if target_sensor == "dexcom" else "dexcom"]
    r = raw.resample(GRID, label="left", closed="left")

    out = pd.DataFrame(index=r.first().index)
    # CGM: value at the grid point (closest to native Dexcom sample), not a bin mean.
    out["glucose"] = r[tgt].first() if tgt in raw else np.nan
    out["glucose_alt"] = r[alt].first() if alt in raw else np.nan

    # Wearables: HR / METs averaged, activity calories summed over the bin.
    out["hr"] = r["HR"].mean() if "HR" in raw else np.nan
    out["act_kcal"] = r["Calories (Activity)"].sum(min_count=1) if "Calories (Activity)" in raw else np.nan
    out["mets"] = (r["METs"].mean() / 10.0) if "METs" in raw else np.nan

    # Meals: events, macros used AS RECORDED. The data dictionary defines Carbs etc. as the estimate
    # "in the consumed meal", so they already reflect what was eaten. "Amount Consumed" is NOT used:
    # its coding differs between files (0-100 %, 1-9, or up to 900), and scaling by it shrank meals
    # ~100x for participants 016-023 and 030 and multiplied others up to 9x.
    meal_rows = raw[raw["Meal Type"].notna()].copy() if "Meal Type" in raw else raw.iloc[:0].copy()
    frac = 1.0
    meals = pd.DataFrame(index=meal_rows.index)
    for src, dst in [("Carbs", "carbs"), ("Protein", "protein"), ("Fat", "fat"),
                     ("Fiber", "fiber"), ("Calories", "meal_kcal")]:
        meals[dst] = meal_rows.get(src, pd.Series(np.nan, index=meal_rows.index)).fillna(0.0) * frac
    meals["meal_flag"] = 1.0
    meals = meals.resample(GRID, label="left", closed="left").sum().reindex(out.index, fill_value=0.0)
    out[["meal_flag"] + MACROS] = meals[["meal_flag"] + MACROS]
    out["meal_flag"] = out["meal_flag"].clip(upper=1.0)

    # Observation masks before any filling.
    out["glucose_obs"] = out["glucose"].notna().astype(np.int8)
    for c in WEARABLES:
        out[f"{c}_obs"] = out[c].notna().astype(np.int8)

    # Fill short glucose gaps only (<= max_fill_steps * 5 min); long gaps stay NaN.
    out["glucose"] = out["glucose"].interpolate(limit=max_fill_steps, limit_area="inside")

    # Segments = maximal runs of non-NaN glucose. Drop very short ones.
    valid = out["glucose"].notna()
    seg = (valid != valid.shift()).cumsum()
    out["segment"] = np.where(valid, seg, -1)
    sizes = out.loc[valid].groupby("segment").size()
    keep = sizes[sizes >= min_segment_steps].index
    out.loc[~out["segment"].isin(keep), "segment"] = -1
    # Renumber 0..k-1
    mapping = {s: i for i, s in enumerate(sorted(keep))}
    out["segment"] = out["segment"].map(lambda s: mapping.get(s, -1)).astype(int)

    out.insert(0, "pid", pid)
    out.index.name = "timestamp"
    return out.reset_index()


def load_bio(path: Path) -> pd.DataFrame:
    """Participant metadata plus ADA A1c-based health group (same rule as the CGMacros paper)."""
    b = _clean_columns(pd.read_csv(path))
    b["pid"] = b["subject"].astype(int).map(lambda s: f"{s:03d}")
    a1c = b["A1c PDL (Lab)"]
    b["group"] = np.select([a1c < 5.7, a1c < 6.5], ["healthy", "prediabetes"], default="t2d")
    return b


def process_all(raw_dir: Path, target_sensor: str = "dexcom", **kw) -> pd.DataFrame:
    frames = []
    for f in sorted(raw_dir.glob("CGMacros-*/CGMacros-*.csv")):
        pid = f.stem.split("-")[1]
        frames.append(to_grid(load_raw(f), pid, target_sensor=target_sensor, **kw))
    return pd.concat(frames, ignore_index=True)
