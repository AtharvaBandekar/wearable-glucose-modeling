"""Use Manogna's shared CGMacros table, folds and windows (transformer/) for the ODE.

Her table is built in memory with her own preprocessing code and config, so both models
see identical data without writing anything into transformer/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
RAW_CGMACROS = PROJECT / "data" / "raw" / "cgmacros" / "CGMacros"
sys.path.insert(0, str(PROJECT / "transformer" / "src"))

from glucoformer.config import load_config  # noqa: E402
from glucoformer.data.cgmacros import process_all  # noqa: E402
from glucoformer.windows import WindowSet, add_meal_context  # noqa: E402


def load_shared_data(raw_dir: Path = RAW_CGMACROS) -> tuple[pd.DataFrame, list[dict], dict]:
    """Return her 5-min table, her folds (splits.json) and her config.

    Mirrors transformer/scripts/01_preprocess_cgmacros.py: her `process_all` plus her meal caps.
    """
    cfg = load_config()
    d = cfg["data"]
    df = process_all(raw_dir, target_sensor=d["target_sensor"],
                     max_fill_steps=d["max_fill_steps"], min_segment_steps=d["min_segment_steps"])
    for column, cap in d.get("meal_caps", {}).items():
        df[column] = df[column].clip(upper=cap)
    folds = json.loads(cfg["paths"]["splits"].read_text())["folds"]
    return add_meal_context(df), folds, cfg


def window_inputs(ws: WindowSet, df: pd.DataFrame, pids: list[str], idx: np.ndarray) -> dict[str, np.ndarray]:
    """Unscaled ODE inputs for windows `idx` of `ws`, aligned row-for-row with her WindowSet.

    Returns carbs and HR over the whole window (context + horizon, per 5-min bin), the past
    glucose, and each window's participant HR baseline (10th percentile of their HR).
    """
    d = df[df["pid"].isin(pids) & (df["segment"] >= 0)].sort_values(["pid", "timestamp"])
    if not np.allclose(d["glucose"].to_numpy(np.float32), ws.g, equal_nan=True):
        raise ValueError("Row order differs from her WindowSet; windows would be misaligned.")
    rows = ws.starts[idx][:, None] + np.arange(ws.context + ws.horizon)[None]
    hr_base = d.groupby("pid")["hr"].transform(lambda hr: hr.quantile(0.10)).to_numpy(float)
    return {
        "carbs": d["carbs"].to_numpy(float)[rows],
        "hr": d["hr"].to_numpy(float)[rows],
        "g_past": d["glucose"].to_numpy(float)[rows[:, : ws.context]],
        "hr_base": hr_base[rows[:, 0]],
    }
