"""Step 8: report figures (PNG, 200 dpi) from the saved evaluation outputs. No retraining.

  fig1_wearable_gain.png     per-participant change in post-meal error from adding wearables,
                             mean +- 95% CI, by activity level; past-only vs. future-activity mode
  fig2_model_comparison.png  post-meal MAE of every model at 30 and 60 min
  fig3_example_meal.png      one high-activity meal: history, real glucose, T3f vs T4f forecasts,
                             and activity calories (separate panel, own axis)
  fig4_by_group.png          per-participant post-meal MAE by health group (T4f)

Needs: outputs/postmeal_eval/ (07_postmeal_eval.py) and outputs/finetune/T3f*, T4f*.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from glucoformer.config import load_config  # noqa: E402
from glucoformer.metrics import activity_level  # noqa: E402

cfg = load_config()
OUT = cfg["paths"]["outputs"]
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Reference palette (dataviz skill, light mode). Colour follows the entity in every figure.
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"        # categorical slots 1 and 2
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
})

NAMES = {"persistence": "Last value carried forward", "linear_extrap": "Linear extrapolation",
         "ridge_g": "Ridge, glucose", "ridge_gm": "Ridge + meals", "ridge_gmw": "Ridge + meals + wearables",
         "T1_g_scratch": "T1 glucose, no pretraining", "T2_g_pre": "T2 glucose, pretrained",
         "T3_gm_pre": "T3 + meals", "T4_gmw_pre": "T4 + meals + wearables",
         "T3f_gm_pre_future": "T3f + meals (future activity mode)",
         "T4f_gmw_pre_future": "T4f + meals + wearables (future activity mode)",
         "ODE": "ODE (Atharva)", "HYB_T4f_ODE": "Hybrid: ODE + T4f activity multiplier"}

win = pd.read_csv(OUT / "postmeal_eval" / "window_errors_per_participant.csv", dtype={"pid": str})


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


# ---------- Figure 1: wearable gain, paired per participant ----------
SUBS = [("postmeal", "All post-meal\nwindows"), ("postmeal_lowact", "Low activity\nafter meal"),
        ("postmeal_highact", "High activity\nafter meal")]
MODES = [("T4_gmw_pre", "T3_gm_pre", "Past data only (T4 − T3)", ORANGE, -0.12, "s"),
         ("T4f_gmw_pre_future", "T3f_gm_pre_future", "Activity after the meal visible (T4f − T3f)", BLUE, 0.12, "o")]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, h in zip(axes, (30, 60)):
    ax.axhline(0, color=INK2, lw=1)
    for a, b, label, col, dx, mk in MODES:
        for i, (sub, _) in enumerate(SUBS):
            s = win[(win.subset == sub) & (win.horizon_min == h)]
            d = (s[s.model == a].set_index("pid").mae - s[s.model == b].set_index("pid").mae).dropna()
            m, ci = d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))
            ax.errorbar(i + dx, m, yerr=ci, fmt=mk, ms=8, color=col, ecolor=col, elinewidth=2, capsize=0,
                        mec=SURF, mew=1.5, label=label if i == 0 else None)
            ax.annotate(f"{m:+.2f}", (i + dx, m + ci), textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=8, color=INK2)
    ax.set_xticks(range(len(SUBS)), [s[1] for s in SUBS])
    ax.set_title(f"{h} min ahead")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Change in MAE from adding wearables (mg/dL)\nbelow 0 = wearables help")
axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.2), ncol=2)
fig.suptitle("Adding wearables: no gain from past data alone; a small gain when activity after the meal is visible\n"
             "Mean per-participant change with 95% CI (t-interval), n = 45 participants", fontsize=11, y=1.03)
save(fig, "fig1_wearable_gain.png")

# ---------- Figure 2: post-meal MAE, every model ----------
ORDER = ["persistence", "ridge_g", "ridge_gm", "ridge_gmw", "T1_g_scratch", "T2_g_pre",
         "T3_gm_pre", "T4_gmw_pre", "T3f_gm_pre_future", "T4f_gmw_pre_future"]
ORDER = ORDER[:1] + [m for m in ("ODE", "HYB_T4f_ODE") if m in set(win.model)] + ORDER[1:]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
for ax, h in zip(axes, (30, 60)):
    s = win[(win.subset == "postmeal") & (win.horizon_min == h)].groupby("model").mae.mean().reindex(ORDER)
    y = np.arange(len(ORDER))[::-1]
    ax.barh(y, s.values, height=0.6, color=BLUE, edgecolor=SURF, linewidth=2)
    for yi, v in zip(y, s.values):
        ax.text(v + 0.3, yi, f"{v:.1f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [NAMES[m] for m in ORDER])
    ax.set_title(f"{h} min ahead")
    ax.set_xlabel("Post-meal MAE (mg/dL), lower is better")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, s.max() * 1.15)
fig.suptitle("Post-meal forecast error by model (0–3 h after a meal, mean over 45 participants)",
             fontsize=11, y=1.0)
save(fig, "fig2_model_comparison.png")

# ---------- Figure 3: example high-activity meal ----------
W = cfg["windows"]
L, H = W["context_steps"], W["horizon_steps"]
metas = [pd.read_parquet(OUT / "finetune" / "T3f_gm_pre_future" / f"fold{k}" / "test_meta.parquet") for k in range(5)]
thr = float(pd.concat([m.loc[m.postmeal, "horizon_act_kcal"] for m in metas]).dropna()
            .quantile(W.get("high_activity_quantile", 0.75)))      # same threshold as 07_postmeal_eval.py
cand = []
for fold in range(5):
    d3 = OUT / "finetune" / "T3f_gm_pre_future" / f"fold{fold}"
    d4 = OUT / "finetune" / "T4f_gmw_pre_future" / f"fold{fold}"
    a3, a4 = np.load(d3 / "test_predictions.npz"), np.load(d4 / "test_predictions.npz")
    meta = pd.read_parquet(d3 / "test_meta.parquet")
    hi = (meta.min_since_meal.to_numpy() == 0) & (activity_level(meta.horizon_act_kcal.to_numpy(), thr) == "high") \
        & a3["y_obs"].all(1)
    for i in np.flatnonzero(hi):
        e3, e4 = np.abs(a3["pred"][i] - a3["y"][i]).mean(), np.abs(a4["pred"][i] - a4["y"][i]).mean()
        cand.append(dict(fold=fold, i=i, pid=str(meta.pid.iloc[i]), origin=meta.origin.iloc[i], gain=e3 - e4,
                         p3=a3["pred"][i], p4=a4["pred"][i], y=a3["y"][i], last=a3["last"][i]))
cand = pd.DataFrame(cand).sort_values("gain").reset_index(drop=True)
ex = cand.iloc[int(0.75 * (len(cand) - 1))]          # 75th percentile of improvement: typical "helped" case
df = pd.read_parquet(cfg["paths"]["processed"])
p = df[df.pid.astype(str) == ex.pid].set_index("timestamp").sort_index()
t0 = pd.Timestamp(ex.origin)
hist = p.loc[t0 - pd.Timedelta(minutes=5 * 24):t0]
fut_t = t0 + pd.to_timedelta(5 * np.arange(1, H + 1), unit="min")
act = p.loc[t0 - pd.Timedelta(minutes=5 * 24):fut_t[-1], "act_kcal"]
rel = lambda t: (pd.DatetimeIndex(t) - t0).total_seconds() / 60  # noqa: E731

fig, (ax, axa) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
ax.plot(rel(hist.index), hist.glucose, color=INK2, lw=2, label="Glucose before the meal")
ax.plot(np.r_[0, rel(fut_t)], np.r_[ex["last"], ex.y], color=INK, lw=2, label="Real glucose after the meal")
ax.plot(np.r_[0, rel(fut_t)], np.r_[ex["last"], ex.p3], color=ORANGE, lw=2, ls="--",
        label=f"T3f meals only (MAE {np.abs(ex.p3 - ex.y).mean():.1f})")
ax.plot(np.r_[0, rel(fut_t)], np.r_[ex["last"], ex.p4], color=BLUE, lw=2,
        label=f"T4f + wearables (MAE {np.abs(ex.p4 - ex.y).mean():.1f})")
ax.axvline(0, color=INK2, lw=1, ls=":")
ax.annotate("meal", (0, ax.get_ylim()[1]), xytext=(4, -12), textcoords="offset points", fontsize=8, color=INK2)
ax.set_ylabel("Glucose (mg/dL)")
ax.legend(loc="upper left", fontsize=8)
ax.set_title("Example meal followed by high activity (forecast made at meal time)")
axa.bar(rel(act.index), act.values, width=4, color=INK2, edgecolor=SURF, linewidth=0.5)
axa.axvline(0, color=INK2, lw=1, ls=":")
axa.set_ylabel("Activity\n(kcal / 5 min)")
axa.set_xlabel("Minutes from meal")
axa.grid(axis="x", visible=False)
fig.text(0.01, -0.02, f"Chosen at the 75th percentile of T4f's improvement over T3f among {len(cand)} "
         "high-activity test meals, so it shows a typical case where wearables helped, not the best one.",
         fontsize=8, color=INK2)
save(fig, "fig3_example_meal.png")

# ---------- Figure 4: per-participant error by health group ----------
GROUPS = ["healthy", "prediabetes", "t2d"]
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=False)
rng = np.random.default_rng(0)
for ax, h in zip(axes, (30, 60)):
    s = win[(win.subset == "postmeal") & (win.horizon_min == h) & (win.model == "T4f_gmw_pre_future")]
    for i, g in enumerate(GROUPS):
        v = s[s.group == g].mae.to_numpy()
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=36, color=BLUE, alpha=0.75, edgecolor=SURF, lw=1)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=INK, lw=2)
        ax.annotate(f"mean {v.mean():.1f}\nn = {len(v)}", (i + 0.27, v.mean()), va="center", fontsize=8, color=INK2)
    ax.set_xticks(range(3), ["Healthy", "Prediabetes", "T2D"])
    ax.set_xlim(-0.5, 2.9)
    ax.set_title(f"{h} min ahead")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Post-meal MAE per participant (mg/dL)")
fig.suptitle("Forecast error is highest for people with type 2 diabetes (T4f, one dot per participant)",
             fontsize=11, y=1.01)
save(fig, "fig4_by_group.png")

# ---------- Figure 5: training curves ----------
import json  # noqa: E402

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
pre = json.load(open(OUT / "pretrain" / "run.json"))["history"]
ax = axes[0]
ep = [h["epoch"] for h in pre]
ax.plot(ep, [h["val_mae_mgdl"] for h in pre], color=BLUE, lw=2, marker="o", ms=5, label="Validation MAE (mg/dL)")
best = min(pre, key=lambda h: h["val_mae_mgdl"])
ax.scatter([best["epoch"]], [best["val_mae_mgdl"]], s=90, facecolor="none", edgecolor=INK, lw=1.5, zorder=3)
ax.annotate(f"best {best['val_mae_mgdl']:.2f} (epoch {best['epoch']}, saved)", (best["epoch"], best["val_mae_mgdl"]),
            xytext=(0, 40), textcoords="offset points", ha="center", fontsize=8, color=INK2,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax2 = axes[1]
ax2.plot(ep, [h["train_l1"] for h in pre], color=BLUE, lw=2, marker="o", ms=5)
ax2.set_title("Pretraining: training loss")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Training L1 loss (scaled units)")
ax.set_title("Pretraining (GlucoFM-Bench, 484 people)")
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation MAE, 60-min horizon avg (mg/dL)")
ax = axes[2]
for tag, col, lab in [("T3f_gm_pre_future", ORANGE, "T3f + meals"), ("T4f_gmw_pre_future", BLUE, "T4f + meals + wearables")]:
    for k in range(5):
        h = json.load(open(OUT / "finetune" / tag / f"fold{k}" / "run.json"))["history"]
        ax.plot([x["epoch"] for x in h], [x["val_mae_mgdl"] for x in h], color=col, lw=1.5, alpha=0.8,
                label=lab if k == 0 else None)
ax.set_title("Fine-tuning on CGMacros (5 folds each)")
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation MAE (mg/dL)")
ax.legend(fontsize=8)
from matplotlib.ticker import MaxNLocator  # noqa: E402
for a in axes:
    a.xaxis.set_major_locator(MaxNLocator(integer=True))
fig.tight_layout()
save(fig, "fig5_training_curves.png")

print(f"example meal: participant {ex.pid}, {t0}, fold {int(ex.fold)}, improvement {ex.gain:.1f} mg/dL")
