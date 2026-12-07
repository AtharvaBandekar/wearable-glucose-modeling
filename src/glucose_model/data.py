"""CGMacros ingestion and canonical five-minute preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd


CANONICAL_COLUMNS = [
    "participant_id",
    "timestamp",
    "cgm_mgdl",
    "hr_bpm",
    "activity_calories",
    "met",
    "carbs_g",
    "protein_g",
    "fat_g",
    "fiber_g",
    "meal_type",
    "meal_input_g_min",
]

# Participants left out of every experiment, with the reason written to the manifest.
EXCLUDED_PARTICIPANTS = {
    "007": "irregular file (Steps column, 390 gaps >5 min, 7 days); Libre mean 54 vs Dexcom 113 mg/dL",
}


@dataclass(frozen=True)
class PreprocessSummary:
    participant_id: str
    input_rows: int
    output_rows: int
    cgm_observations: int
    meal_events: int
    max_meal_carbs_g: float


def find_participant_files(raw_root: Path) -> list[Path]:
    """Find CGMacros participant CSV files without relying on ZIP layout."""
    candidates = [
        path
        for path in raw_root.rglob("*.csv")
        if "datadictionary" not in path.name.lower()
        and "bio" not in path.name.lower()
        and "microbe" not in path.name.lower()
        and "gut_health" not in path.name.lower()
        and "cgmacro" in path.name.lower()
    ]
    return sorted(candidates)


def participant_id_from_path(path: Path) -> str:
    """Infer an ID from the CGMacros filename or parent directory."""
    match = re.search(r"(\d{1,3})", path.stem)
    if not match:
        match = re.search(r"(\d{1,3})", path.parent.name)
    if not match:
        raise ValueError(f"Could not infer participant ID from {path}")
    return match.group(1).zfill(3)


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def canonicalize_participant(
    input_path: Path,
    cgm_source: str = "dexcom",
    frequency: str = "5min",
) -> tuple[pd.DataFrame, PreprocessSummary]:
    """Create one canonical, resampled participant frame from a source CSV."""
    raw = pd.read_csv(input_path)
    raw.columns = raw.columns.str.strip()
    if "Timestamp" not in raw.columns:
        raise ValueError(f"{input_path} has no Timestamp column; found {list(raw.columns)}")

    source_column = {"libre": "Libre GL", "dexcom": "Dexcom GL"}.get(cgm_source.lower())
    if source_column is None:
        raise ValueError("cgm_source must be 'libre' or 'dexcom'")
    if source_column not in raw.columns:
        raise ValueError(f"{input_path} has no {source_column} column; use one CGM source per experiment")

    participant_id = participant_id_from_path(input_path)
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw["Timestamp"], errors="coerce"),
            "cgm_mgdl": _numeric(raw, source_column),
            "hr_bpm": _numeric(raw, "HR"),
            "activity_calories": _numeric(raw, "Calories (Activity)"),
            "met": _numeric(raw, "METs") / 10.0,
            "carbs_g": _numeric(raw, "Carbs"),
            "protein_g": _numeric(raw, "Protein"),
            "fat_g": _numeric(raw, "Fat"),
            "fiber_g": _numeric(raw, "Fiber"),
            "meal_type": raw.get("Meal Type", pd.Series(index=raw.index, dtype="object")),
        }
    ).dropna(subset=["timestamp"])

    # Macros are used as recorded: "Amount Consumed" is encoded inconsistently across participants.
    numeric_meal_columns = ["carbs_g", "protein_g", "fat_g", "fiber_g"]
    frame[numeric_meal_columns] = frame[numeric_meal_columns].fillna(0.0)
    frame["meal_type"] = (
        frame["meal_type"].astype("string").str.strip().str.lower().replace({"snacks": "snack", "snack 1": "snack"})
    )
    frame = frame.sort_values("timestamp").set_index("timestamp")
    aggregated = frame.resample(frequency).agg(
        {
            "cgm_mgdl": "mean",
            "hr_bpm": "mean",
            "activity_calories": "mean",
            "met": "mean",
            "carbs_g": "sum",
            "protein_g": "sum",
            "fat_g": "sum",
            "fiber_g": "sum",
            "meal_type": "first",
        }
    )
    aggregated["participant_id"] = participant_id
    minutes_per_bin = pd.Timedelta(frequency).total_seconds() / 60.0
    aggregated["meal_input_g_min"] = aggregated["carbs_g"] / minutes_per_bin
    result = aggregated.reset_index()[CANONICAL_COLUMNS]
    summary = PreprocessSummary(
        participant_id=participant_id,
        input_rows=len(raw),
        output_rows=len(result),
        cgm_observations=int(result["cgm_mgdl"].notna().sum()),
        meal_events=int((result["carbs_g"] > 0).sum()),
        max_meal_carbs_g=float(frame["carbs_g"].max()),
    )
    return result, summary


def preprocess_cgmacros(
    raw_root: Path,
    output_root: Path,
    cgm_source: str = "dexcom",
    frequency: str = "5min",
) -> pd.DataFrame:
    """Preprocess all CGMacros participant files and write a manifest.

    Participants in EXCLUDED_PARTICIPANTS are not written but stay listed in the
    manifest with their reason.
    """
    files = find_participant_files(raw_root)
    if not files:
        raise FileNotFoundError(
            f"No CGMacros participant CSVs found below {raw_root}. "
            "Run scripts/download_cgmacros.py first."
        )
    output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for input_path in files:
        participant_id = participant_id_from_path(input_path)
        if participant_id in EXCLUDED_PARTICIPANTS:
            rows.append({"participant_id": participant_id, "excluded_reason": EXCLUDED_PARTICIPANTS[participant_id]})
            continue
        frame, summary = canonicalize_participant(input_path, cgm_source, frequency)
        frame.to_csv(output_root / f"participant_{summary.participant_id}_5min.csv", index=False)
        rows.append({**summary.__dict__, "excluded_reason": ""})
    manifest = pd.DataFrame(rows).sort_values("participant_id")
    manifest["cgm_source"] = cgm_source
    manifest["frequency"] = frequency
    manifest.to_csv(output_root / "manifest.csv", index=False)
    return manifest

