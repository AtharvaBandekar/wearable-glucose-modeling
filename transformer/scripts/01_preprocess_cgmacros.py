"""Step 1: raw CGMacros CSVs -> one tidy 5-min parquet + participant table."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from glucoformer.config import load_config  # noqa: E402
from glucoformer.data.cgmacros import load_bio, process_all  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
args = ap.parse_args()
cfg = load_config(args.config)
P, D = cfg["paths"], cfg["data"]

df = process_all(P["raw_cgmacros"], target_sensor=D["target_sensor"],
                 max_fill_steps=D["max_fill_steps"], min_segment_steps=D["min_segment_steps"])
for col, cap in D.get("meal_caps", {}).items():
    n = int((df[col] > cap).sum())
    if n:
        print(f"capping {col} at {cap}: {n} meal(s)")
    df[col] = df[col].clip(upper=cap)

P["processed"].parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(P["processed"], index=False)

bio = load_bio(P["raw_cgmacros"] / "bio.csv")
present = set(df["pid"].unique())
bio = bio[bio["pid"].isin(present)]
bio.to_csv(P["bio"], index=False)

print(f"wrote {P['processed']}  rows={len(df):,}  participants={df.pid.nunique()}")
print(bio["group"].value_counts().to_string())
missing = present - set(bio["pid"])
if missing:
    print("WARNING: participants without bio rows:", sorted(missing))
