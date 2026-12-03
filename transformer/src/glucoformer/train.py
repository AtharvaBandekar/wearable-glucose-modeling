"""Training / prediction loop shared by pretraining and fine-tuning."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .windows import WindowSet


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _to(b: dict, dev) -> dict:
    return {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in b.items()}


def masked_l1(model_out: dict, b: dict, g_std: float, postmeal_weight: float = 1.0) -> torch.Tensor:
    """Mean absolute error of the predicted change, over real (not gap-filled) readings only.
    postmeal_weight > 1 counts windows that start within a few hours of a meal more heavily."""
    target = (b["y"] - b["last"][:, None]) / g_std
    err = (model_out["delta"] - target).abs()
    m = b["y_obs"].float()
    if postmeal_weight != 1.0 and "postmeal" in b:
        m = m * (1.0 + (postmeal_weight - 1.0) * b["postmeal"].float())[:, None]
    return (err * m).sum() / m.sum().clamp(min=1.0)


@torch.no_grad()
def predict(model, ws: WindowSet, device, batch_size: int = 1024, use_future: bool = False) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(ws), batch_size):
        b = _to(ws.batch(np.arange(i, min(i + batch_size, len(ws)))), device)
        o = model(b["x_past"], b["x_future"] if use_future else None)
        out.append((b["last"][:, None] + o["delta"] * ws.g_std).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, ws.horizon))


def val_mae(model, ws: WindowSet, device, use_future: bool, max_n: int = 30000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(ws)) if len(ws) <= max_n else np.sort(rng.choice(len(ws), max_n, replace=False))
    sub = _Subset(ws, idx)
    p = predict(model, sub, device, use_future=use_future)
    b = ws.batch(idx)
    return float(np.abs(p - b["y"])[b["y_obs"]].mean())


class _Subset:
    def __init__(self, ws, idx):
        self.ws, self.idx, self.horizon, self.g_std = ws, idx, ws.horizon, ws.g_std

    def __len__(self):
        return len(self.idx)

    def batch(self, i):
        return self.ws.batch(self.idx[np.asarray(i)])


def fit(model, tr: WindowSet, va: WindowSet, tcfg: dict, out_dir: Path, device,
        use_future: bool = False, max_steps_per_epoch: int | None = None, log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(tcfg["seed"])
    rng = np.random.default_rng(tcfg["seed"])
    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tcfg["lr"],
                            weight_decay=tcfg["weight_decay"])
    steps_per_epoch = int(np.ceil(len(tr) / tcfg["batch_size"]))
    if max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, max_steps_per_epoch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tcfg["lr"], pct_start=0.1,
                                                total_steps=steps_per_epoch * tcfg["max_epochs"])
    best, best_ep, history = np.inf, -1, []
    ckpt = out_dir / "best.pt"
    for ep in range(tcfg["max_epochs"]):
        model.train()
        t0, losses = time.time(), []
        perm = rng.permutation(len(tr))
        for s in range(steps_per_epoch):
            b = _to(tr.batch(perm[s * tcfg["batch_size"]:(s + 1) * tcfg["batch_size"]]), device)
            out = model(b["x_past"], b["x_future"] if use_future else None)
            loss = masked_l1(out, b, tr.g_std, tcfg.get("postmeal_weight", 1.0))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        v = val_mae(model, va, device, use_future)
        history.append({"epoch": ep, "train_l1": float(np.mean(losses)), "val_mae_mgdl": v})
        log(f"epoch {ep:3d}  train_l1={np.mean(losses):.4f}  val_MAE={v:.2f} mg/dL  ({time.time() - t0:.0f}s)")
        if v < best - 1e-3:
            best, best_ep = v, ep
            torch.save(model.state_dict(), ckpt)
        elif ep - best_ep >= tcfg["patience"]:
            log(f"early stop at epoch {ep} (best {best:.2f} @ {best_ep})")
            break
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    return {"best_val_mae": best, "best_epoch": best_ep, "history": history}
