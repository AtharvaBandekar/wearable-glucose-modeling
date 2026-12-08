"""Step 10: hybrid = Atharva's fitted ODE + an activity multiplier learned by the frozen T4f transformer.

For each fold:
  1. Load Atharva's fitted ODE parameters for the fold (params_by_fold.csv from his
     scripts/run_ode_folds.py) and keep them FIXED.
  2. Load the fold's T4f transformer (meals + wearables, future-activity mode) and FREEZE it.
     Only its small activity head is trained (96 -> 6 per 30-min patch, about 600 weights).
     It outputs m(t) in [0, 5] for each 5-min step of the next hour; m = 1 is the plain ODE.
     The head starts at exactly m = 1, so training starts from the ODE's own forecast.
  3. m(t) scales the ODE's activity clearance term: eta * m(t) * a * G. The forecast is
     integrated with a PyTorch port of the ODE (glucoformer/ode_torch.py), and the head is
     trained on the TRAINING participants' post-meal windows (the windows the ODE was fitted
     on), with early stopping on the VALIDATION participants. Loss: MAE on recorded glucose.
  4. Predict every test window and save in the shared format, so 06/07/08 include the
     hybrid ("HYB_T4f_ODE") and the ODE ("ODE") next to all other models.

Hybrid vs ODE therefore isolates what the transformer's activity information adds.

Usage:
  python3 scripts/10_hybrid.py --ode-dir ~/wearable-glucose-modeling/outputs/ode_folds
  python3 scripts/10_hybrid.py --ode-dir ... --check-port      # torch port == his NumPy ODE?
  python3 scripts/10_hybrid.py --ode-dir ... --folds 0 --smoke # quick CPU test
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from glucoformer.config import ROOT, load_config  # noqa: E402
from glucoformer.metrics import per_participant  # noqa: E402
from glucoformer.model import GlucoFormer  # noqa: E402
from glucoformer.ode_torch import forecast, ode_inputs, origin_state  # noqa: E402
from glucoformer.train import pick_device  # noqa: E402
from glucoformer.windows import Scaler, WindowSet, add_meal_context  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ode-dir", type=Path, required=True,
                help="Atharva's run_ode_folds.py output dir (params_by_fold.csv, predictions/fold*/)")
ap.add_argument("--ode-repo", type=Path, default=Path.home() / "wearable-glucose-modeling",
                help="his repo, only needed for --check-port")
ap.add_argument("--teacher", default="T4f_gmw_pre_future", help="transformer run to freeze")
ap.add_argument("--tag", default="HYB_T4f_ODE")
ap.add_argument("--folds", type=int, nargs="*", default=None)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--patience", type=int, default=6)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch", type=int, default=2048)
ap.add_argument("--fit-stride", type=int, default=3, help="every n-th training window, as in his ODE fit")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--check-port", action="store_true")
args = ap.parse_args()

cfg = load_config()
W, M = cfg["windows"], cfg["model"]
L, H = W["context_steps"], W["horizon_steps"]
dev = pick_device(cfg["train"]["device"])
torch.manual_seed(cfg["train"]["seed"])
OUT = cfg["paths"]["outputs"] / "finetune"
DT = torch.float64                                    # ODE in double precision, like his NumPy version
M_INIT = float(np.log(np.e - 1.0))                    # softplus(M_INIT) = 1  ->  start at the plain ODE

df = add_meal_context(pd.read_parquet(cfg["paths"]["processed"]))
folds = json.load(open(cfg["paths"]["splits"]))["folds"]
params = pd.read_csv(args.ode_dir / "params_by_fold.csv").set_index("fold")
P_NAMES = ["k1", "k2", "k_g", "rho", "eta", "tau_hr", "tau_activity"]


def raw_inputs(ws: WindowSet, pids, idx):
    """Unscaled carbs / HR / past glucose aligned with `ws` (same construction as his window_inputs)."""
    d = df[df["pid"].isin(pids) & (df["segment"] >= 0)].sort_values(["pid", "timestamp"])
    assert np.allclose(d["glucose"].to_numpy(np.float32), ws.g, equal_nan=True), "row order mismatch"
    rows = ws.starts[idx][:, None] + np.arange(L + H)[None]
    hr_base = d.groupby("pid")["hr"].transform(lambda h: h.quantile(0.10)).to_numpy(float)
    return {"carbs": d["carbs"].to_numpy(float)[rows], "hr": d["hr"].to_numpy(float)[rows],
            "g_past": d["glucose"].to_numpy(float)[rows[:, :L]], "hr_base": hr_base[rows[:, 0]]}


def prepare(ws, pids, idx, p, model):
    """Everything the head needs for windows `idx`: frozen transformer features + ODE origin state."""
    b = ws.batch(idx)
    r = raw_inputs(ws, pids, idx)
    meal, act = ode_inputs(r["carbs"], r["hr"], r["hr_base"])
    t = lambda a: torch.as_tensor(a, dtype=DT, device=dev)  # noqa: E731
    meal, act, last = t(meal), t(act), t(b["last"])
    g_base = t(np.median(r["g_past"], axis=1))
    feats, state = [], []
    with torch.no_grad():
        for i in range(0, len(idx), 4096):
            s = slice(i, i + 4096)
            o = model(torch.as_tensor(b["x_past"][s], device=dev), torch.as_tensor(b["x_future"][s], device=dev),
                      return_hidden=True)
            feats.append(o["hidden"].float())
            state.append(origin_state(meal[s], act[s], last[s], g_base[s], p, L))
    state = tuple(torch.cat([st[j] for st in state]) for j in range(5))
    return {"h": torch.cat(feats), "state": state, "meal": meal, "act": act, "g_base": g_base,
            "y": t(b["y"]), "y_obs": torch.as_tensor(b["y_obs"], device=dev), "batch": b}


def multiplier(head, h):
    m = torch.nn.functional.softplus(head(h)).reshape(h.shape[0], -1)   # (n, H)
    return m.clamp(max=5.0).to(DT)                                      # same bound as his activity_multiplier


def run(head, data, sel, train=False, opt=None):
    """Forecast windows `sel` in batches; optionally take a gradient step per batch. Returns predictions."""
    preds = []
    order = np.random.permutation(sel) if train else sel
    for i in range(0, len(order), args.batch):
        j = torch.as_tensor(order[i:i + args.batch], device=dev)
        m = multiplier(head, data["h"][j])
        st = tuple(s[j] for s in data["state"])
        pred = forecast(st, data["meal"][j], data["act"][j], m, P, data["g_base"][j], L)
        if train:
            mask = data["y_obs"][j]
            loss = (pred - data["y"][j]).abs()[mask].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        preds.append(pred.detach())
    out = torch.cat(preds) if preds else torch.zeros(0, H, dtype=DT, device=dev)
    if train:
        return None
    return out


def postmeal_mae(pred, data, sel):
    err = (pred - data["y"][sel]).abs()[data["y_obs"][sel]]
    return float(err.mean())


def save_run(tag, fold, pred, b, meta, extra=None):
    d = OUT / tag / f"fold{fold}"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "test_predictions.npz", pred=pred, y=b["y"], y_obs=b["y_obs"], last=b["last"])
    meta.to_parquet(d / "test_meta.parquet", index=False)
    rows = []
    for name, mask in [("all", None), ("postmeal", meta["postmeal"].to_numpy())]:
        pp = per_participant(pred, b["y"], b["y_obs"], meta, W["eval_horizons_min"], mask)
        pp["subset"] = name
        rows.append(pp)
    pd.concat(rows, ignore_index=True).to_csv(d / "per_participant.csv", index=False)
    if extra is not None:
        json.dump(extra, open(d / "run.json", "w"), indent=1, default=str)
    return d


for fo in folds:
    k = fo["fold"]
    if args.folds is not None and k not in args.folds:
        continue
    t0 = time.time()
    P = {n: torch.tensor(float(params.loc[k, n]), dtype=DT, device=dev) for n in P_NAMES}
    scaler = Scaler.fit(df[df.pid.isin(fo["train"])], tuple(W["glucose_scale"]))
    mk = lambda pids, s: WindowSet(df, pids, scaler, L, H, s, W["postmeal_hours"])  # noqa: E731
    tr, va, te = mk(fo["train"], args.fit_stride), mk(fo["val"], 1), mk(fo["test"], 1)

    model = GlucoFormer(L, H, M["patch_len"], M["d_model"], M["n_heads"], M["n_layers"], M["dropout"],
                        variant="gmw", use_future_covariates=True).to(dev)
    sd = torch.load(OUT / args.teacher / f"fold{k}" / "best.pt", map_location=dev, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    head = torch.nn.Linear(M["d_model"], M["patch_len"]).to(dev)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.constant_(head.bias, M_INIT)

    tr_idx, va_idx = np.flatnonzero(tr.postmeal), np.flatnonzero(va.postmeal)
    if args.smoke:
        tr_idx, va_idx = tr_idx[:3000], va_idx[:1000]
    dtr = prepare(tr, fo["train"], tr_idx, P, model)
    dva = prepare(va, fo["val"], va_idx, P, model)
    dte = prepare(te, fo["test"], np.arange(len(te)), P, model)
    all_tr, all_va = np.arange(len(tr_idx)), np.arange(len(va_idx))

    if args.check_port:
        sys.path.insert(0, str(args.ode_repo / "src"))
        from glucose_model.ode import ODEParameters, simulate_windows
        n = min(2000, len(te))
        r = raw_inputs(te, fo["test"], np.arange(n))
        ref = simulate_windows(ODEParameters(**{p: float(params.loc[k, p]) for p in P_NAMES}),
                               r["carbs"], r["hr"], r["hr_base"], dte["batch"]["last"][:n],
                               np.median(r["g_past"], axis=1), L)
        ones = torch.ones(n, H, dtype=DT, device=dev)
        ours = forecast(tuple(s[:n] for s in dte["state"]), dte["meal"][:n], dte["act"][:n], ones, P,
                        dte["g_base"][:n], L).cpu().numpy()
        print(f"fold {k} port check: max |torch - numpy| = {np.abs(ours - ref).max():.2e} mg/dL")
        continue

    with torch.no_grad():
        ode_va = postmeal_mae(run(head, dva, all_va), dva, torch.as_tensor(all_va, device=dev))
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    best, best_ep, hist = ode_va, -1, [{"epoch": -1, "val_postmeal_mae": ode_va}]
    best_state = {kk: v.clone() for kk, v in head.state_dict().items()}
    print(f"fold {k}: train windows {len(tr_idx):,}, val {len(va_idx):,}, test {len(te):,}; "
          f"plain ODE (m=1) val post-meal MAE {ode_va:.2f}")
    for ep in range(2 if args.smoke else args.epochs):
        run(head, dtr, all_tr, train=True, opt=opt)
        with torch.no_grad():
            v = postmeal_mae(run(head, dva, all_va), dva, torch.as_tensor(all_va, device=dev))
        hist.append({"epoch": ep, "val_postmeal_mae": v})
        print(f"  epoch {ep:2d}  val post-meal MAE {v:.3f}")
        if v < best - 1e-3:
            best, best_ep = v, ep
            best_state = {kk: vv.clone() for kk, vv in head.state_dict().items()}
        elif ep - best_ep >= args.patience:
            break
    head.load_state_dict(best_state)

    with torch.no_grad():
        pred = run(head, dte, np.arange(len(te))).cpu().numpy()
        m_te = multiplier(head, dte["h"]).cpu().numpy()
    tag = args.tag if not args.smoke else "smoke_hybrid"
    d = save_run(tag, k, pred, dte["batch"], te.meta,
                 {"teacher": args.teacher, "ode_params": params.loc[k, P_NAMES].to_dict(),
                  "val_postmeal_mae_plain_ode": ode_va, "best_val_postmeal_mae": best, "best_epoch": best_ep,
                  "history": hist, "multiplier_test_mean": float(m_te.mean()),
                  "multiplier_test_p5_p95": np.percentile(m_te, [5, 95]).tolist(), "args": vars(args)})
    np.save(d / "test_multiplier.npy", m_te.astype(np.float32))
    torch.save(head.state_dict(), d / "activity_head.pt")

    # Bring the plain ODE's own test predictions into the shared results folder as model "ODE".
    src = args.ode_dir / "predictions" / f"fold{k}"
    if not args.smoke and (src / "test_predictions.npz").exists():
        a = np.load(src / "test_predictions.npz")
        meta = pd.read_parquet(src / "test_meta.parquet")
        assert np.allclose(a["y"], dte["batch"]["y"], equal_nan=True), "ODE windows differ from ours"
        save_run("ODE", k, a["pred"], {kk: a[kk] for kk in ("y", "y_obs", "last")}, meta)
    print(f"fold {k} done in {time.time() - t0:.0f}s: val post-meal MAE plain ODE {ode_va:.2f} -> hybrid {best:.2f}; "
          f"test multiplier mean {m_te.mean():.2f}")
