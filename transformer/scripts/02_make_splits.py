"""Step 2: write the shared participant-disjoint splits file (used by BOTH the transformer and ODE)."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from glucoformer.config import load_config  # noqa: E402
from glucoformer.splits import make_splits  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
args = ap.parse_args()
cfg = load_config(args.config)
S = cfg["splits"]

bio = pd.read_csv(cfg["paths"]["bio"], dtype={"pid": str})
splits = make_splits(bio, S["n_folds"], S["n_val_per_fold"], S["seed"])
with open(cfg["paths"]["splits"], "w") as f:
    json.dump(splits, f, indent=2)

grp = bio.set_index("pid")["group"]
for fo in splits["folds"]:
    counts = {k: grp.loc[fo[k]].value_counts().to_dict() for k in ("train", "val", "test")}
    print(f"fold {fo['fold']}: train={len(fo['train'])} val={len(fo['val'])} test={len(fo['test'])}  test groups={counts['test']}")
