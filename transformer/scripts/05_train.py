"""Step 5: pretrain (GlucoFM-Bench, glucose only) or fine-tune / evaluate on a CGMacros fold.

Ablation grid (slide 5 / workflow Phase 6):
  T1  --variant g                                   (no pretraining, glucose only)
  T2  --variant g   --init outputs/pretrain/best.pt
  T3  --variant gm  --init outputs/pretrain/best.pt (+ meals)
  T4  --variant gmw --init outputs/pretrain/best.pt (+ meals + wearables)

Examples:
  python scripts/05_train.py --stage pretrain
  python scripts/05_train.py --stage finetune --fold 0 --variant gmw --init outputs/pretrain/best.pt --tag T4
  python scripts/05_train.py --stage finetune --fold 0 --variant gmw --smoke   # tiny CPU check
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from glucoformer.config import ROOT, load_config  # noqa: E402
from glucoformer.metrics import per_participant  # noqa: E402
from glucoformer.model import GlucoFormer  # noqa: E402
from glucoformer.train import fit, pick_device, predict  # noqa: E402
from glucoformer.windows import Scaler, WindowSet, add_meal_context  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--stage", choices=["pretrain", "finetune"], required=True)
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--variant", default="gmw", choices=["g", "gm", "gw", "gmw"])
ap.add_argument("--init", default=None, help="checkpoint to initialize from (pretrained glucose model)")
ap.add_argument("--tag", default=None, help="output sub-folder name (default: variant)")
ap.add_argument("--smoke", action="store_true", help="2 epochs x 20 steps, for a quick CPU check")
ap.add_argument("--future-covariates", action="store_true",
                help="give the model the meals/activity actually recorded during the forecast horizon "
                     "(scenario mode, comparable to the ODE, which is driven by observed activity)")
ap.add_argument("--lr", type=float, default=None, help="override train.lr")
ap.add_argument("--dropout", type=float, default=None, help="override model.dropout")
ap.add_argument("--freeze-layers", type=int, default=0,
                help="freeze the glucose embedding and the first N encoder layers (fine-tuning only)")
ap.add_argument("--postmeal-weight", type=float, default=1.0,
                help="loss weight for windows starting within windows.postmeal_hours of a meal")
args = ap.parse_args()

cfg = load_config(args.config)
W, M, T = cfg["windows"], cfg["model"], dict(cfg["train"])
dev = pick_device(T["device"])
use_future = bool(W["use_future_covariates"]) or args.future_covariates
M = dict(M)
if args.lr is not None:
    T["lr"] = args.lr
if args.dropout is not None:
    M["dropout"] = args.dropout
T["postmeal_weight"] = args.postmeal_weight
max_steps = None
if args.smoke:
    T.update(max_epochs=2, patience=5)
    max_steps = 20
print(f"device={dev}  stage={args.stage}  variant={args.variant}  fold={args.fold}  init={args.init}")

if args.stage == "pretrain":
    PT = cfg["pretrain"]
    T.update(max_epochs=T["max_epochs"] if args.smoke else PT["max_epochs"],
             patience=T["patience"] if args.smoke else PT["patience"])
    df = add_meal_context(pd.read_parquet(ROOT / PT["processed"]))
    subjects = np.array(sorted(df.pid.unique()))
    rng = np.random.default_rng(cfg["splits"]["seed"])
    if args.smoke:                                   # full table needs ~10 GB RAM -> compute node only
        subjects = np.sort(rng.choice(subjects, 30, replace=False))
        df = df[df.pid.isin(subjects)]
    val = set(rng.choice(subjects, max(1, int(PT["val_frac"] * len(subjects))), replace=False))
    tr_p, va_p = [s for s in subjects if s not in val], sorted(val)
    scaler = Scaler.fit(df[df.pid.isin(tr_p)], tuple(W["glucose_scale"]))
    tr = WindowSet(df, tr_p, scaler, W["context_steps"], W["horizon_steps"], PT["stride"])
    va = WindowSet(df, va_p, scaler, W["context_steps"], W["horizon_steps"], PT["stride"])
    variant, out_dir, te = "g", cfg["paths"]["outputs"] / "pretrain" / (args.tag or ""), None
else:
    df = add_meal_context(pd.read_parquet(cfg["paths"]["processed"]))
    fo = json.load(open(cfg["paths"]["splits"]))["folds"][args.fold]
    scaler = Scaler.fit(df[df.pid.isin(fo["train"])], tuple(W["glucose_scale"]))
    mk = lambda p, s: WindowSet(df, p, scaler, W["context_steps"], W["horizon_steps"], s, W["postmeal_hours"])  # noqa: E731
    tr, va, te = mk(fo["train"], W["stride_train"]), mk(fo["val"], W["stride_eval"]), mk(fo["test"], W["stride_eval"])
    variant = args.variant
    out_dir = cfg["paths"]["outputs"] / "finetune" / (args.tag or args.variant) / f"fold{args.fold}"
if args.smoke:
    out_dir = cfg["paths"]["outputs"] / "smoke" / args.stage / variant
print(f"windows: train={len(tr):,}  val={len(va):,}" + (f"  test={len(te):,}" if te else ""))

model = GlucoFormer(W["context_steps"], W["horizon_steps"], M["patch_len"], M["d_model"], M["n_heads"],
                    M["n_layers"], M["dropout"], variant=variant, use_future_covariates=use_future)
if args.init:
    sd = torch.load(ROOT / args.init if not Path(args.init).is_absolute() else args.init, map_location="cpu",
                    weights_only=True)
    sd.pop("cov_mask", None)                       # keep THIS run's channel mask
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"loaded {args.init}  missing={missing}  unexpected={unexpected}")
if args.freeze_layers and args.stage == "finetune":
    frozen = [model.glu_embed] + list(model.encoder.layers[:args.freeze_layers])
    for mod in frozen:
        for prm in mod.parameters():
            prm.requires_grad_(False)
    print(f"froze glucose embedding + {args.freeze_layers} encoder layer(s)")
print(f"params: {sum(p.numel() for p in model.parameters()):,}  "
      f"trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}  "
      f"lr={T['lr']}  dropout={M['dropout']}  postmeal_weight={T['postmeal_weight']}")

res = fit(model, tr, va, T, out_dir, dev, use_future, max_steps)
json.dump(scaler.to_dict(), open(out_dir / "scaler.json", "w"), indent=1)
json.dump({"args": vars(args), "config": {k: v for k, v in cfg.items() if k != "paths"}, **res},
          open(out_dir / "run.json", "w"), indent=1, default=str)

if te is not None:
    pred = predict(model, te, dev, use_future=use_future)
    b = te.batch(np.arange(len(te)))
    np.savez_compressed(out_dir / "test_predictions.npz", pred=pred, y=b["y"], y_obs=b["y_obs"], last=b["last"])
    te.meta.to_parquet(out_dir / "test_meta.parquet", index=False)
    rows = []
    for name, mask in [("all", None), ("postmeal", te.meta["postmeal"].to_numpy())]:
        pp = per_participant(pred, b["y"], b["y_obs"], te.meta, W["eval_horizons_min"], mask)
        pp["subset"] = name
        rows.append(pp)
    pp = pd.concat(rows, ignore_index=True)
    pp.to_csv(out_dir / "per_participant.csv", index=False)
    print(pp.groupby(["subset", "horizon_min"])[["mae", "rmse"]].mean().round(2).to_string())
print(f"saved to {out_dir}")
