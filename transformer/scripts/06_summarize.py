"""Step 6: one table comparing baselines and transformer variants (participant-level, all folds)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from glucoformer.config import load_config  # noqa: E402

cfg = load_config()
out = cfg["paths"]["outputs"]
frames = []
b = out / "baselines" / "per_participant.csv"
if b.exists():
    frames.append(pd.read_csv(b, dtype={"pid": str}))
for f in sorted((out / "finetune").glob("*/fold*/per_participant.csv")):
    d = pd.read_csv(f, dtype={"pid": str})
    d["model"], d["fold"] = f.parent.parent.name, int(f.parent.name[4:])
    frames.append(d)
if not frames:
    sys.exit("no results yet")
pp = pd.concat(frames, ignore_index=True)
n_folds = pp.groupby("model")["fold"].nunique()
tab = (pp.groupby(["subset", "horizon_min", "model"])[["mae", "rmse"]].agg(["mean", "std"]).round(2))
tab[("folds", "")] = tab.index.get_level_values("model").map(n_folds)
pd.set_option("display.width", 200)
print(tab.to_string())
tab.to_csv(out / "comparison.csv")
print(f"\nwrote {out / 'comparison.csv'}")
