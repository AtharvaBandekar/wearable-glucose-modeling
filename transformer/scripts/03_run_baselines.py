"""Step 3: simple baselines on every fold (participant-level MAE/RMSE at 30/60 min).

Ridge variants already give a first, cheap answer to "do wearables help?":
  ridge_g     glucose lags only
  ridge_gm    + meal macros
  ridge_gmw   + meal macros + wearables
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from glucoformer.baselines import RidgeForecaster, linear_extrapolation, persistence  # noqa: E402
from glucoformer.config import load_config  # noqa: E402
from glucoformer.metrics import per_participant  # noqa: E402
from glucoformer.windows import Scaler, WindowSet, add_meal_context  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--folds", type=int, nargs="*", default=None)
args = ap.parse_args()
cfg = load_config(args.config)
W = cfg["windows"]
out_dir = cfg["paths"]["outputs"] / "baselines"
out_dir.mkdir(parents=True, exist_ok=True)

df = add_meal_context(pd.read_parquet(cfg["paths"]["processed"]))
splits = json.load(open(cfg["paths"]["splits"]))["folds"]
ALPHAS = [0.1, 1.0, 10.0, 100.0]

all_pp = []
for fo in splits:
    if args.folds is not None and fo["fold"] not in args.folds:
        continue
    scaler = Scaler.fit(df[df.pid.isin(fo["train"])])
    mk = lambda pids, stride: WindowSet(df, pids, scaler, W["context_steps"], W["horizon_steps"],  # noqa: E731
                                        stride, W["postmeal_hours"])
    tr, va, te = mk(fo["train"], W["stride_train"]), mk(fo["val"], W["stride_eval"]), mk(fo["test"], W["stride_eval"])
    bva, bte = va.batch(np.arange(len(va))), te.batch(np.arange(len(te)))
    print(f"fold {fo['fold']}: windows train={len(tr):,} val={len(va):,} test={len(te):,}")

    preds = {"persistence": persistence(bte), "linear_extrap": linear_extrapolation(bte)}
    for name, (um, uw) in {"ridge_g": (0, 0), "ridge_gm": (1, 0), "ridge_gmw": (1, 1)}.items():
        # choose alpha on the validation PARTICIPANTS (never the test fold)
        best = min(ALPHAS, key=lambda a: np.nanmean(np.abs(
            RidgeForecaster(um, uw, a).fit(tr).predict(bva)[:, -1] - bva["y"][:, -1])))
        preds[name] = RidgeForecaster(um, uw, best).fit(tr).predict(bte)

    pred_dir = out_dir / "predictions" / f"fold{fo['fold']}"      # read by 07_postmeal_eval.py
    pred_dir.mkdir(parents=True, exist_ok=True)
    te.meta.to_parquet(pred_dir / "test_meta.parquet", index=False)
    for name, p in preds.items():
        np.savez_compressed(pred_dir / f"{name}.npz", pred=p, y=bte["y"], y_obs=bte["y_obs"], last=bte["last"])
        for subset_name, mask in [("all", None), ("postmeal", te.meta["postmeal"].to_numpy())]:
            pp = per_participant(p, bte["y"], bte["y_obs"], te.meta, W["eval_horizons_min"], mask)
            pp["model"], pp["subset"], pp["fold"] = name, subset_name, fo["fold"]
            all_pp.append(pp)

pp = pd.concat(all_pp, ignore_index=True)
pp.to_csv(out_dir / "per_participant.csv", index=False)
summary = (pp.groupby(["subset", "model", "horizon_min"])[["mae", "rmse"]]
             .agg(["mean", "std"]).round(2))
summary.to_csv(out_dir / "summary.csv")
pd.set_option("display.width", 200)
print(summary.to_string())
