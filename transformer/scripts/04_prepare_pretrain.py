"""Step 4: GlucoFM-Bench -> glucose-only 5-min table with the same schema as CGMacros.

* Drops CGMacros rows (they would leak our test participants into pretraining).
* GlucoFM-Bench's train/test is a per-subject temporal split, so for PRETRAINING we join both
  parts back together; evaluation happens only on CGMacros.
* Gaps > 5 min (benchmark already filled gaps < 1 h) start a new segment.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from glucoformer.config import ROOT, load_config  # noqa: E402
from glucoformer.data.cgmacros import MACROS, WEARABLES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
args = ap.parse_args()
cfg = load_config(args.config)
PT, D = cfg["pretrain"], cfg["data"]
raw = ROOT / PT["raw_dir"]

rows = pd.concat([pd.read_parquet(raw / f"{s}.parquet") for s in ("train", "test")], ignore_index=True)
before = rows["dataset"].nunique()
rows = rows[~rows["dataset"].isin(PT["exclude_datasets"])]
print(f"datasets kept: {rows['dataset'].nunique()}/{before}  (excluded {PT['exclude_datasets']})")

frames = []
for (ds, sid), g in rows.groupby(["dataset", "subject_id"], sort=False):
    t = np.concatenate(g["timestamp"].to_list()).astype(float)
    v = np.concatenate(g["BGvalue"].to_list()).astype(float)
    o = np.argsort(t, kind="stable")
    t, v = t[o], v[o]
    keep = np.r_[True, np.diff(t) > 0]                        # drop duplicate timestamps
    t, v = t[keep], v[keep]
    seg = np.r_[0, np.cumsum(np.diff(t) > 300)]
    frames.append(pd.DataFrame({"pid": f"{ds}:{sid}", "dataset": ds,
                                "timestamp": pd.to_datetime(t, unit="s"), "glucose": v, "segment": seg}))
df = pd.concat(frames, ignore_index=True)

# Drop short segments, renumber per subject.
sz = df.groupby(["pid", "segment"])["glucose"].transform("size")
df.loc[(sz < D["min_segment_steps"]) | df["glucose"].isna(), "segment"] = -1
df = df[df["segment"] >= 0].copy()
df["segment"] = df.groupby("pid")["segment"].rank(method="dense").astype(int) - 1

# Same schema as CGMacros: covariates absent, masks 0.
df["glucose_obs"] = 1
df["glucose_alt"] = np.nan
for c in WEARABLES:
    df[c] = np.nan
    df[f"{c}_obs"] = 0
for c in ["meal_flag"] + MACROS:
    df[c] = 0.0

out = ROOT / PT["processed"]
df.to_parquet(out, index=False)
print(f"wrote {out}  points={len(df):,}  subjects={df.pid.nunique()}")
print(df.groupby("dataset").agg(subjects=("pid", "nunique"), points=("glucose", "size")).to_string())
