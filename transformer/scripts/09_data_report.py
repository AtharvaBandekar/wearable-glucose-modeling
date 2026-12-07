"""Step 9: data report for CGMacros (after preprocessing) -- tables + figures for the write-up.

Writes outputs/data_report.md and outputs/figures/data_*.png:
  data_coverage.png      share of each participant's time with each signal recorded
  data_glucose_by_group  glucose distribution (ECDF) by health group
  data_meals.png         meals per participant and carbs per meal
  data_example_day.png   one day of one participant: glucose, heart rate, activity, meals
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

cfg = load_config()
OUT = cfg["paths"]["outputs"]
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3 (pass all-pairs)
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
})
GROUPS = [("healthy", "Healthy", BLUE), ("prediabetes", "Prediabetes", ORANGE), ("t2d", "Type 2 diabetes", AQUA)]

d = pd.read_parquet(cfg["paths"]["processed"])
d["pid"] = d["pid"].astype(str)
bio = pd.read_csv(cfg["paths"]["bio"], dtype={"pid": str})
d = d.merge(bio[["pid", "group"]], on="pid", how="left")
g = d.groupby("pid")
days = g.timestamp.agg(lambda t: (t.max() - t.min()).total_seconds() / 86400)
meals = d[d.meal_flag > 0]


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


# ---- coverage ----
SIG = [("glucose_obs", "Glucose (value present)"), ("hr_obs", "Heart rate"),
       ("act_kcal_obs", "Activity calories"), ("mets_obs", "METs")]
cov = g[[c for c, _ in SIG]].mean()
fig, ax = plt.subplots(figsize=(8, 3.6))
rng = np.random.default_rng(0)
for i, (c, lab) in enumerate(SIG):
    v = cov[c].to_numpy()
    ax.scatter(v * 100, i + rng.uniform(-0.15, 0.15, len(v)), s=30, color=BLUE, alpha=0.7, edgecolor=SURF, lw=1)
    ax.plot([v.mean() * 100] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
    ax.annotate(f"mean {v.mean():.0%}", (v.mean() * 100, i + 0.32), ha="center", fontsize=8, color=INK2)
ax.set_yticks(range(len(SIG)), [s[1] for s in SIG])
ax.invert_yaxis()
ax.set_xlim(-3, 103)
ax.set_xlabel("Share of the participant's 5-min steps with the signal recorded (%)")
ax.set_title("Signal coverage per participant (one dot per participant, n = 45)")
ax.grid(axis="y", visible=False)
save(fig, "data_coverage.png")

# ---- glucose by group ----
fig, ax = plt.subplots(figsize=(7, 4))
for key, lab, col in GROUPS:
    v = np.sort(d.loc[(d.group == key) & (d.glucose_obs == 1), "glucose"].dropna().to_numpy())
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=2,
            label=f"{lab} (median {np.median(v):.0f} mg/dL)")
for x in (70, 180):
    ax.axvline(x, color=INK2, lw=1, ls=":")
ax.annotate("target range 70–180", (125, 0.03), ha="center", fontsize=8, color=INK2)
ax.set_xlabel("Glucose (mg/dL)")
ax.set_ylabel("Share of readings at or below")
ax.set_xlim(40, 350)
ax.legend(loc="lower right", fontsize=9)
ax.set_title("Glucose distribution by health group (Dexcom values present in the release)")
save(fig, "data_glucose_by_group.png")

# ---- meals ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
mp = meals.groupby("pid").size()
a1.hist(mp, bins=12, color=BLUE, edgecolor=SURF, linewidth=2)
a1.set_xlabel("Logged meals per participant")
a1.set_ylabel("Participants")
a1.set_title(f"Meals per participant (median {mp.median():.0f})")
a2.hist(meals.carbs, bins=np.arange(0, 205, 10), color=BLUE, edgecolor=SURF, linewidth=2)
a2.set_xlabel("Carbohydrate per meal (g, capped at 200)")
a2.set_ylabel("Meals")
a2.set_title(f"Carbs per meal (median {meals.carbs.median():.0f} g, n = {len(meals):,})")
for a in (a1, a2):
    a.grid(axis="x", visible=False)
save(fig, "data_meals.png")

# ---- example day ----
pid = cov.sort_values("hr_obs").index[len(cov) // 2]          # a participant with median HR coverage
p = d[d.pid == pid].set_index("timestamp").sort_index()
day = p.index.normalize().unique()[2]
s = p.loc[day:day + pd.Timedelta(days=1)]
fig, axs = plt.subplots(3, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
axs[0].plot(s.index, s.glucose, color=BLUE, lw=2)
for t in s.index[s.meal_flag > 0]:
    for a in axs:
        a.axvline(t, color=ORANGE, lw=1.2, ls="--")
    axs[0].annotate(f"{s.loc[t, 'carbs']:.0f} g", (t, axs[0].get_ylim()[1]), xytext=(3, -12),
                    textcoords="offset points", fontsize=8, color=INK2)
axs[0].set_ylabel("Glucose\n(mg/dL)")
axs[0].set_title(f"One day of participant {pid} ({s.group.iloc[0]}); dashed lines = logged meals (carbs)")
axs[1].plot(s.index, s.hr, color=INK2, lw=1.5)
axs[1].set_ylabel("Heart rate\n(bpm)")
axs[2].bar(s.index, s.act_kcal, width=0.003, color=INK2)
axs[2].set_ylabel("Activity\n(kcal / 5 min)")
axs[2].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
save(fig, "data_example_day.png")

# ---- markdown report ----
grp = bio.groupby("group").agg(n=("pid", "size"), age=("Age", "median"), bmi=("BMI", "median"),
                               a1c=("A1c PDL (Lab)", "median"))
gl = d[d.glucose_obs == 1].groupby("group").glucose.agg(median="median",
                                                        tir=lambda v: v.between(70, 180).mean())
grp = grp.join(gl).reindex([k for k, _, _ in GROUPS])
pre = pd.read_parquet(cfg["pretrain"]["processed"]) if Path(cfg["pretrain"]["processed"]).is_absolute() \
    else pd.read_parquet(Path(__file__).resolve().parents[1] / cfg["pretrain"]["processed"])
lines = [
    "# Data report (CGMacros after preprocessing)",
    "",
    f"- **{d.pid.nunique()} participants**, followed for a median of {days.median():.1f} days "
    f"(range {days.min():.1f}–{days.max():.1f}); {len(d):,} five-minute steps.",
    f"- **Glucose (Dexcom G6, native 5 min):** {d.glucose_obs.mean():.0%} of steps have a glucose value (the release is pre-interpolated to 1 min; gaps > 15 min left empty here); "
    f"median {d.loc[d.glucose_obs == 1, 'glucose'].median():.0f} mg/dL; "
    f"{d.loc[d.glucose_obs == 1, 'glucose'].between(70, 180).mean():.0%} of readings in 70–180 mg/dL.",
    f"- **Wearables:** heart rate recorded {d.hr_obs.mean():.0%} of the time, activity calories "
    f"{d.act_kcal_obs.mean():.0%}, METs {d.mets_obs.mean():.0%}; "
    f"{int((g.mets_obs.max() == 0).sum())} participants have no METs at all.",
    f"- **Meals:** {len(meals):,} logged meals, median {mp.median():.0f} per participant, "
    f"median {meals.carbs.median():.0f} g carbs (values above 200 g capped).",
    f"- **Pretraining data (GlucoFM-Bench without CGMacros):** {pre.pid.nunique()} people, "
    f"{len(pre):,} glucose readings, glucose only.",
    "",
    "| Group | n | Median age | Median BMI | Median A1c | Median glucose | Time in 70–180 |",
    "|---|---|---|---|---|---|---|",
]
for k, r in grp.iterrows():
    lines.append(f"| {k} | {int(r.n)} | {r.age:.0f} | {r.bmi:.1f} | {r.a1c:.1f} | {r['median']:.0f} | {r.tir:.0%} |")
lines += ["", "Figures: `figures/data_coverage.png`, `figures/data_glucose_by_group.png`, "
          "`figures/data_meals.png`, `figures/data_example_day.png`."]
(OUT / "data_report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
