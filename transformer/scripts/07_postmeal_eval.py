"""Step 7: post-meal evaluation of every model from its saved test predictions (no retraining).

Answers the project question directly:
  A. Meal response (shared outcome with the ODE side): peak, iAUC and time-to-peak error for the
     forecast made at each meal, over the next `meal_response_min` minutes.
  B. Post-meal forecast error split by activity in the forecast horizon (high vs low), where any
     benefit from wearables should show up most clearly.
  C. Errors by health group (healthy / prediabetes / T2D).
  D. Paired per-participant tests: does adding wearables beat meals alone?

All numbers are computed per participant, then averaged (mean +- SD across participants).
The activity threshold is fixed once from all post-meal test windows, so every model and fold
uses the same split.

Reads  outputs/baselines/predictions/fold*/      (written by 03_run_baselines.py)
       outputs/finetune/<model>/fold*/            (written by 05_train.py)
Writes outputs/postmeal_eval/{meal_response,window_errors}_per_participant.csv, summary.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from glucoformer.config import load_config  # noqa: E402
from glucoformer.metrics import (activity_level, meal_response,  # noqa: E402
                                 meal_response_per_participant, per_participant)

cfg = load_config()
W = cfg["windows"]
OUT = cfg["paths"]["outputs"]
MEAL_MIN = W.get("meal_response_min", 60)
ACT_Q = W.get("high_activity_quantile", 0.75)
PAIRS = [("T4_gmw_pre", "T3_gm_pre"), ("T4f_gmw_pre_future", "T3f_gm_pre_future"),
         ("T3f_gm_pre_future", "T3_gm_pre"), ("T4f_gmw_pre_future", "T4_gmw_pre"),
         ("T4f_gmw_reg", "T3f_gm_reg"), ("T4f_gmw_pmw", "T3f_gm_pmw"),
         ("HYB_T4f_ODE", "ODE"), ("HYB_T4f_ODE", "T4f_gmw_pre_future"), ("T4f_gmw_pre_future", "ODE"),
         ("ridge_gmw", "ridge_gm")]


def runs():
    """Yield (model, fold, arrays, meta) for every saved set of test predictions."""
    for d in sorted((OUT / "baselines" / "predictions").glob("fold*")):
        meta = pd.read_parquet(d / "test_meta.parquet")
        for f in sorted(d.glob("*.npz")):
            yield f.stem, int(d.name[4:]), np.load(f), meta
    for f in sorted((OUT / "finetune").glob("*/fold*/test_predictions.npz")):
        yield f.parent.parent.name, int(f.parent.name[4:]), np.load(f), pd.read_parquet(f.parent / "test_meta.parquet")


loaded = list(runs())
if not loaded:
    sys.exit("no saved predictions -- run 03_run_baselines.py and the fine-tuning jobs first")

# One activity threshold for everything: upper quantile of horizon activity over post-meal test windows.
metas = {fold: meta for _, fold, _, meta in loaded}
pm_act = pd.concat([m.loc[m["postmeal"], "horizon_act_kcal"] for m in metas.values()]).dropna()
THR = float(pm_act.quantile(ACT_Q))

groups = pd.read_csv(cfg["paths"]["bio"], dtype={"pid": str})[["pid", "group"]]

win_rows, meal_rows = [], []
for model, fold, a, meta in loaded:
    pid_str = meta["pid"].astype(str)
    meta = meta.assign(pid=pid_str)
    act = activity_level(meta["horizon_act_kcal"].to_numpy(), THR)
    pm = meta["postmeal"].to_numpy()
    for name, mask in [("all", None), ("postmeal", pm),
                       ("postmeal_lowact", pm & (act == "low")), ("postmeal_highact", pm & (act == "high"))]:
        pp = per_participant(a["pred"], a["y"], a["y_obs"], meta, W["eval_horizons_min"], mask)
        pp["subset"], pp["model"], pp["fold"] = name, model, fold
        win_rows.append(pp)
    meals = meal_response(a["pred"], a["y"], a["y_obs"], a["last"], meta, MEAL_MIN)
    meals["activity"] = activity_level(meals["horizon_act_kcal"].to_numpy(), THR)
    for name, m in [("all_meals", meals), ("lowact_meals", meals[meals.activity == "low"]),
                    ("highact_meals", meals[meals.activity == "high"])]:
        if len(m):
            r = meal_response_per_participant(m)
            r["subset"], r["model"], r["fold"] = name, model, fold
            meal_rows.append(r)

win = pd.concat(win_rows, ignore_index=True).merge(groups, on="pid", how="left")
meal = pd.concat(meal_rows, ignore_index=True).merge(groups, on="pid", how="left")
dest = OUT / "postmeal_eval"
dest.mkdir(parents=True, exist_ok=True)
win.to_csv(dest / "window_errors_per_participant.csv", index=False)
meal.to_csv(dest / "meal_response_per_participant.csv", index=False)

pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 500)
lines = []
say = lambda s="": (print(s), lines.append(s))  # noqa: E731
fmt = lambda t: t.round(2).to_string()  # noqa: E731

say(f"High activity = mean activity calories over the horizon >= {THR:.2f} kcal per 5 min "
    f"(the {ACT_Q:.0%} quantile of post-meal test windows).")
say(f"Meal response measured over {MEAL_MIN} min after each meal. Mean +- SD across participants.\n")

say("== A. Meal response errors (per participant, all folds) ==")
t = meal.groupby(["subset", "model"])[["peak_mae", "peak_bias", "iauc_mae", "t_peak_mae", "n_meals"]]
say(fmt(t.agg({"peak_mae": ["mean", "std"], "peak_bias": "mean", "iauc_mae": ["mean", "std"],
               "t_peak_mae": "mean", "n_meals": "sum"})))

say("\n== B. Post-meal forecast MAE by activity in the horizon (mg/dL) ==")
t = win[win.subset.str.startswith("postmeal")].pivot_table(
    index=["horizon_min", "model"], columns="subset", values="mae", aggfunc="mean")
say(fmt(t))

say("\n== C. Post-meal forecast MAE by health group (mg/dL) ==")
t = win[win.subset == "postmeal"].pivot_table(index=["horizon_min", "model"], columns="group",
                                              values="mae", aggfunc="mean")
say(fmt(t))

say("\n== D. Paired tests across participants: A minus B (negative = A is better) ==")
say("   Wilcoxon signed-rank; each participant counted once (a participant is in one test fold).")
tests = []
for a_m, b_m in PAIRS:
    for src, metric, subsets in [(win, "mae", ["postmeal", "postmeal_highact"]),
                                 (meal, "peak_mae", ["all_meals", "highact_meals"]),
                                 (meal, "iauc_mae", ["all_meals", "highact_meals"])]:
        for sub in subsets:
            for h in ([30, 60] if src is win else [MEAL_MIN]):
                s = src[src.subset == sub]
                if src is win:
                    s = s[s.horizon_min == h]
                x = s[s.model == a_m].set_index("pid")[metric]
                y = s[s.model == b_m].set_index("pid")[metric]
                both = x.index.intersection(y.index)
                if len(both) < 6:
                    continue
                d = (x[both] - y[both]).dropna()
                p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
                tests.append(dict(A=a_m, B=b_m, metric=metric, subset=sub, horizon_min=h, n=len(d),
                                  mean_diff=d.mean(), median_diff=d.median(), A_better_frac=(d < 0).mean(), p=p))
if tests:
    say(pd.DataFrame(tests).round(4).to_string(index=False))
else:
    say("   (no model pairs available yet)")

(dest / "summary.txt").write_text("\n".join(lines) + "\n")
print(f"\nwrote {dest}/")
