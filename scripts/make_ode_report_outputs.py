"""ODE report figures and tables from outputs/ode_folds/ (written by run_ode_folds.py). No refitting.

  fig_ode_observed_vs_predicted.png   one held-out participant per health group (the one with the
                                      group's median post-meal 60-min ODE MAE): recorded glucose and
                                      the ODE's 60-min forecast from each meal, on their day with the
                                      most meals
  parameter_table.csv / .md           fitted parameters: units, bounds, mean +- SD and range over folds
  errors_by_group.csv                 post-meal MAE (mg/dL) by health group, ODE and persistence
  fig_activity_timing.png / activity_timing.csv   model-based sensitivity analysis
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from glucose_model.fit import FIT_NAMES, LOWER_BOUNDS, UPPER_BOUNDS  # noqa: E402
from glucose_model.ode import ODEParameters  # noqa: E402
from glucose_model.sensitivity import activity_timing  # noqa: E402
from glucose_model.shared import RAW_CGMACROS, load_shared_data  # noqa: E402  (adds transformer/src)
from glucoformer.data.cgmacros import load_bio  # noqa: E402
from glucoformer.metrics import per_participant  # noqa: E402

# Same palette and settings as Manogna's scripts/08_figures.py (dataviz reference palette, light mode).
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE = "#257de0"
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]  # ordinal blue, steps 250-700
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
})

PARAMETER_INFO = {  # name: (units, meaning)
    "k1": ("1/min", "gut transfer, compartment 1 to 2"),
    "k2": ("1/min", "absorption from compartment 2"),
    "k_g": ("1/min", "return of glucose toward baseline"),
    "rho": ("mg/dL per g", "glucose rise per gram of absorbed carbohydrate"),
    "eta": ("1/min per unit activity", "extra glucose clearance per unit fractional HR rise"),
    "tau_hr": ("min", "heart-rate smoothing time constant (fixed)"),
    "tau_activity": ("min", "delayed activity-effect time constant (fixed)"),
}
GROUP_NAMES = {"healthy": "Healthy", "prediabetes": "Prediabetes", "t2d": "Type 2 diabetes"}


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def parameter_table(params: pd.DataFrame) -> pd.DataFrame:
    """Units, bounds and mean +- SD / range across folds for every model parameter."""
    bounds = dict(zip(FIT_NAMES, zip(LOWER_BOUNDS, UPPER_BOUNDS)))
    rows = []
    for name, (units, meaning) in PARAMETER_INFO.items():
        values = params[name]
        fitted = name in bounds
        rows.append({
            "parameter": name, "units": units, "meaning": meaning,
            "status": "fitted (shared)" if fitted else "fixed",
            "lower_bound": bounds[name][0] if fitted else np.nan,
            "upper_bound": bounds[name][1] if fitted else np.nan,
            "mean": values.mean(), "sd": values.std(), "min": values.min(), "max": values.max(),
        })
    return pd.DataFrame(rows)


def markdown_table(table: pd.DataFrame) -> str:
    lines = ["| Parameter | Units | Meaning | Status | Bounds | Mean ± SD over 5 folds | Range |",
             "|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        bounds = "—" if r.status == "fixed" else f"{r.lower_bound:g} – {r.upper_bound:g}"
        lines.append(f"| `{r.parameter}` | {r.units} | {r.meaning} | {r.status} | {bounds} | "
                     f"{r.mean:.4g} ± {r.sd:.2g} | {r.min:.4g} – {r.max:.4g} |")
    return "\n".join(lines) + "\n"


def persistence_errors(pred_dir: Path) -> pd.DataFrame:
    """Post-meal per-participant errors of 'last value carried forward' on the same saved test windows."""
    rows = []
    for fold_dir in sorted(pred_dir.glob("fold*")):
        a = np.load(fold_dir / "test_predictions.npz")
        meta = pd.read_parquet(fold_dir / "test_meta.parquet").assign(pid=lambda m: m["pid"].astype(str))
        pred = np.repeat(a["last"][:, None], a["y"].shape[1], axis=1)
        pp = per_participant(pred, a["y"], a["y_obs"], meta, (30, 60), meta["postmeal"].to_numpy())
        rows.append(pp.assign(model="persistence", subset="postmeal", fold=int(fold_dir.name[4:])))
    return pd.concat(rows, ignore_index=True)


def representative_participants(windows: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Per health group, the participant whose ODE post-meal 60-min MAE is closest to the group median."""
    ode = windows[(windows.model == "ODE") & (windows.subset == "postmeal") & (windows.horizon_min == 60)]
    ode = ode.merge(groups, on="pid")
    picks = []
    for group, g in ode.groupby("group"):
        g = g.assign(distance=(g["mae"] - g["mae"].median()).abs()).sort_values(["distance", "pid"])
        picks.append(g.iloc[0])
    return pd.DataFrame(picks)[["group", "pid", "fold", "mae"]]


def plot_observed_vs_predicted(df: pd.DataFrame, picks: pd.DataFrame, pred_dir: Path, path: Path) -> None:
    fig, axes = plt.subplots(len(picks), 1, figsize=(10, 2.9 * len(picks)), sharey=True)
    for ax, pick in zip(np.atleast_1d(axes), picks.itertuples()):
        fold_dir = pred_dir / f"fold{int(pick.fold)}"
        arrays = np.load(fold_dir / "test_predictions.npz")
        meta = pd.read_parquet(fold_dir / "test_meta.parquet")
        meals = np.flatnonzero((meta["pid"].astype(str) == pick.pid) & (meta["min_since_meal"] == 0))
        origins = pd.to_datetime(meta["origin"].to_numpy()[meals])
        day = pd.Series(origins.normalize()).value_counts().sort_index().idxmax()
        start, end = day + pd.Timedelta(hours=6), day + pd.Timedelta(hours=22)

        recorded = df[(df.pid == pick.pid) & df.timestamp.between(start, end)]
        ax.plot(recorded["timestamp"], recorded["glucose"], color=INK2, linewidth=2, label="Recorded glucose (Dexcom)")
        horizon = arrays["pred"].shape[1]
        first = True
        for row, origin in zip(meals, origins):
            if not start <= origin <= end:
                continue
            times = origin + pd.to_timedelta(5 * np.arange(horizon + 1), unit="min")
            values = np.concatenate([[arrays["last"][row]], arrays["pred"][row]])
            ax.plot(times, values, color=BLUE, linewidth=2, label="ODE 60-min forecast from each meal" if first else None)
            ax.axvline(origin, color=INK2, linewidth=0.8, linestyle=":", label="Logged meal" if first else None)
            first = False
        ax.set_title(f"{GROUP_NAMES.get(pick.group, pick.group)}: participant {pick.pid} "
                     f"(held out in fold {int(pick.fold)}), {day:%b %d}", loc="left")
        ax.set_ylabel("Glucose (mg/dL)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, path)


def plot_activity_timing(curves: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.6, 1]})
    reference = curves[curves.scenario == "no activity"]
    left.plot(reference["minute"], reference["glucose_mgdl"], color=INK2, linewidth=2, linestyle="--", label="No activity")
    bouts = summary.dropna(subset=["bout_start_min"])
    for color, row in zip(RAMP, bouts.itertuples()):
        c = curves[curves.scenario == row.scenario]
        left.plot(c["minute"], c["glucose_mgdl"], color=color, linewidth=2, label=f"Bout starts {row.bout_start_min:+.0f} min")
    left.axvline(0, color=INK2, linewidth=0.8, linestyle=":")
    left.set_xlabel("Minutes from meal (60 g carbohydrate at 0)")
    left.set_ylabel("Modeled glucose (mg/dL)")
    left.set_title("Same 30-min activity bout at different times", loc="left")
    left.legend(fontsize=8)

    right.axhline(0, color=INK2, linewidth=0.8)
    right.plot(bouts["bout_start_min"], bouts["iauc_0_180_mgdl_min_vs_no_activity"], color=BLUE,
               linewidth=2, marker="o", markersize=8)
    right.set_xlabel("Bout start (minutes from meal)")
    right.set_ylabel("Change in 3-h iAUC vs no activity\n(mg/dL·min)")
    right.set_title("Effect on the 3-h meal response", loc="left")
    fig.suptitle("Model-based sensitivity analysis (simulated, not observed)", x=0.01, ha="left",
                 fontsize=10, color=INK2)
    fig.tight_layout()
    save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("outputs/ode_folds"))
    args = parser.parse_args()
    out = args.results_dir / "report"
    out.mkdir(parents=True, exist_ok=True)

    params = pd.read_csv(args.results_dir / "params_by_fold.csv")
    windows = pd.read_csv(args.results_dir / "window_errors_per_participant.csv", dtype={"pid": str})
    groups = load_bio(RAW_CGMACROS / "bio.csv")[["pid", "group"]]

    # Parameter table.
    table = parameter_table(params)
    table.to_csv(out / "parameter_table.csv", index=False)
    (out / "parameter_table.md").write_text(markdown_table(table))
    print(markdown_table(table))

    # Post-meal error by health group (her table C layout), plus the overall mean.
    postmeal = pd.concat([windows[windows.subset == "postmeal"],
                          persistence_errors(args.results_dir / "predictions")]).merge(groups, on="pid")
    by_group = postmeal.pivot_table(index=["horizon_min", "model"], columns="group", values="mae", aggfunc="mean")
    by_group["all participants"] = postmeal.groupby(["horizon_min", "model"])["mae"].mean()
    by_group.round(2).to_csv(out / "errors_by_group.csv")
    print(by_group.round(2).to_string(), "\n")

    # Observed vs predicted for representative held-out participants.
    picks = representative_participants(windows, groups)
    print(picks.to_string(index=False), "\n")
    df, _, _ = load_shared_data()
    plot_observed_vs_predicted(df, picks, args.results_dir / "predictions", out / "fig_ode_observed_vs_predicted.png")

    # Activity-timing sensitivity, using the mean of the fold estimates.
    mean_params = ODEParameters(**{**asdict(ODEParameters()), **params[list(FIT_NAMES)].mean().to_dict()})
    curves, summary = activity_timing(mean_params)
    summary.round(2).to_csv(out / "activity_timing.csv", index=False)
    print(summary.round(2).to_string(index=False))
    plot_activity_timing(curves, summary, out / "fig_activity_timing.png")


if __name__ == "__main__":
    main()
