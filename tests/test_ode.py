from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from glucose_model.data import canonicalize_participant, preprocess_cgmacros
from glucose_model.fit import split_participants
from glucose_model.sensitivity import activity_timing
from glucose_model.ode import ODEParameters, simulate_glucose, simulate_windows


def synthetic_frame(carbs_g: float = 0.0, hr_bpm: float = 70.0) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01", periods=73, freq="5min")
    carbs = np.zeros(len(timestamps))
    carbs[6] = carbs_g
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "cgm_mgdl": np.full(len(timestamps), 100.0),
            "hr_bpm": np.full(len(timestamps), hr_bpm),
            "carbs_g": carbs,
            "meal_input_g_min": carbs / 5.0,
        }
    )


def test_no_meal_or_activity_returns_to_baseline() -> None:
    result = simulate_glucose(synthetic_frame(), ODEParameters(), glucose_baseline=100.0, initial_glucose=130.0)
    assert result["predicted_cgm_mgdl"].iloc[-1] < 105.0


def test_meal_creates_glucose_excursion() -> None:
    no_meal = simulate_glucose(synthetic_frame(), ODEParameters(), glucose_baseline=100.0)
    meal = simulate_glucose(synthetic_frame(carbs_g=60.0), ODEParameters(), glucose_baseline=100.0)
    assert meal["predicted_cgm_mgdl"].max() > no_meal["predicted_cgm_mgdl"].max()


def test_activity_increases_clearance() -> None:
    low_activity = synthetic_frame(carbs_g=60.0)
    high_activity = synthetic_frame(carbs_g=60.0)
    high_activity.loc[12:36, "hr_bpm"] = 120.0
    baseline = simulate_glucose(low_activity, ODEParameters(), glucose_baseline=100.0)
    active = simulate_glucose(high_activity, ODEParameters(), glucose_baseline=100.0)
    assert active["predicted_cgm_mgdl"].iloc[-1] < baseline["predicted_cgm_mgdl"].iloc[-1]


def test_simulation_has_no_nans_or_negative_states() -> None:
    frame = synthetic_frame(carbs_g=80.0)
    frame.loc[12:36, "hr_bpm"] = 150.0
    result = simulate_glucose(frame, ODEParameters(), glucose_baseline=100.0)
    states = result[["meal_state_1", "meal_state_2", "predicted_cgm_mgdl"]].to_numpy()
    assert np.isfinite(states).all()
    assert (result[["meal_state_1", "meal_state_2"]] >= -1e-9).all().all()
    assert (result["predicted_cgm_mgdl"] > 0).all()


def test_split_keeps_test_participants_out_of_training() -> None:
    participants = {pid: synthetic_frame() for pid in ["001", "002", "003", "004"]}
    train, test = split_participants(participants, {"002", "004"})
    assert set(test) == {"002", "004"}
    assert set(train).isdisjoint(test)


def test_glucose_baseline_defaults_to_first_reading() -> None:
    frame = synthetic_frame()
    frame["cgm_mgdl"] = np.linspace(120.0, 200.0, len(frame))
    result = simulate_glucose(frame, ODEParameters())
    assert result["predicted_cgm_mgdl"].iloc[-1] == pytest.approx(120.0, abs=0.5)


def test_missing_heart_rate_gives_finite_prediction() -> None:
    frame = synthetic_frame(carbs_g=60.0, hr_bpm=np.nan)
    result = simulate_glucose(frame, ODEParameters(), glucose_baseline=100.0)
    assert np.isfinite(result["predicted_cgm_mgdl"]).all()


def _write_raw_csv(tmp_path: Path, columns: dict, participant_id: str = "001") -> Path:
    path = tmp_path / f"CGMacros-{participant_id}.csv"
    pd.DataFrame(columns).to_csv(path, index=False)
    return path


RAW_ROWS = {
    "Timestamp": ["2026-01-01 08:00", "2026-01-01 08:01"],
    "Dexcom GL": [100.0, 101.0],
    "METs": [30.0, 30.0],
    "Carbs": [60.0, np.nan],
    "Amount Consumed ": [1.0, np.nan],
}


def test_missing_cgm_column_raises(tmp_path) -> None:
    path = _write_raw_csv(tmp_path, {"Timestamp": ["1/1/2026 08:00"], "Dexcom GL": [100.0]})
    with pytest.raises(ValueError):
        canonicalize_participant(path, cgm_source="libre")


def test_carbs_used_as_recorded_and_mets_rescaled(tmp_path) -> None:
    frame, _ = canonicalize_participant(_write_raw_csv(tmp_path, RAW_ROWS))
    assert frame["carbs_g"].sum() == pytest.approx(60.0)
    assert frame["met"].iloc[0] == pytest.approx(3.0)


def test_excluded_participant_listed_but_not_written(tmp_path) -> None:
    raw_root, output_root = tmp_path / "raw", tmp_path / "processed"
    raw_root.mkdir()
    for participant_id in ["001", "007"]:
        _write_raw_csv(raw_root, RAW_ROWS, participant_id)
    manifest = preprocess_cgmacros(raw_root, output_root)
    assert (output_root / "participant_001_5min.csv").exists()
    assert not (output_root / "participant_007_5min.csv").exists()
    reasons = manifest.set_index("participant_id")["excluded_reason"]
    assert reasons["001"] == "" and reasons["007"] != ""


def test_window_simulator_matches_solve_ivp() -> None:
    horizon = 24
    frame = synthetic_frame(carbs_g=60.0).iloc[: horizon + 1].copy()
    frame["carbs_g"] = 0.0
    frame.loc[0, "carbs_g"] = 60.0
    frame["meal_input_g_min"] = frame["carbs_g"] / 5.0
    frame.loc[2:8, "hr_bpm"] = 120.0
    reference = simulate_glucose(frame, ODEParameters(), glucose_baseline=100.0, initial_glucose=110.0,
                                 hr_baseline=70.0)["predicted_cgm_mgdl"].to_numpy()[1:]
    fast = simulate_windows(ODEParameters(), frame["carbs_g"].to_numpy()[None], frame["hr_bpm"].to_numpy()[None],
                            hr_baseline=np.array([70.0]), last=np.array([110.0]),
                            glucose_baseline=np.array([100.0]), context=1)[0]
    assert np.abs(fast - reference).max() < 0.5


def test_window_simulator_relaxes_to_baseline_without_inputs() -> None:
    n_bins = 72 + 12
    pred = simulate_windows(ODEParameters(), np.zeros((2, n_bins)), np.full((2, n_bins), 70.0),
                            hr_baseline=np.array([70.0, 70.0]), last=np.array([150.0, 60.0]),
                            glucose_baseline=np.array([100.0, 100.0]), context=72)
    assert np.isfinite(pred).all() and (pred > 0).all()
    assert (np.diff(pred[0]) < 0).all() and pred[0, -1] > 100.0
    assert (np.diff(pred[1]) > 0).all() and pred[1, -1] < 100.0


def test_activity_timing_bout_never_raises_glucose() -> None:
    curves, summary = activity_timing(ODEParameters(), offsets_min=(0, 60))
    assert list(summary["scenario"]) == ["no activity", "bout at +0 min", "bout at +60 min"]
    reference = curves[curves.scenario == "no activity"]["glucose_mgdl"].to_numpy()
    for scenario in ["bout at +0 min", "bout at +60 min"]:
        assert (curves[curves.scenario == scenario]["glucose_mgdl"].to_numpy() <= reference + 1e-6).all()
