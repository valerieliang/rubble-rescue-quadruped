"""Figure: hazard stress test (hazard-blind planner), filter on vs off, unicycle vs MuJoCo Go2 on rubble.

Usage (repo root):  PYTHONPATH=. python scripts/figures/plot_hazard.py
Reads runs/mj_hazard.csv (scripts/mujoco/mj_run_hazard.py); writes figures/mujoco/hazard_stress.png.
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GRAY, INK, MUTED = "#2a6fb0", "#d9822b", "#9aa0a6", "#202124", "#5f6368"
PLANTS = [("unicycle_blind", "Unicycle"), ("go2_rubble_blind", "Go2 on rubble\n(rough policy)")]
KEYS = ("any_haz_viol", "any_clear_viol", "norm_class", "rescue_rate")

rows = [{k: (float(v) if k in KEYS else v) for k, v in r.items()} for r in csv.DictReader(open("runs/mj_hazard.csv"))]


def mean(label, variant, key):
    return float(np.mean([r[key] for r in rows if r["label"] == label and r["variant"] == variant]))


def n(label, variant):
    return sum(1 for r in rows if r["label"] == label and r["variant"] == variant)


plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.8))
w = 0.2
x = np.arange(len(PLANTS))


def bars(ax, key, off, variant, color, hatch=None, label=None, fmt="{:.0%}"):
    vals = [mean(p, variant, key) for p, _ in PLANTS]
    bs = ax.bar(x + off, vals, w, color=color, hatch=hatch, edgecolor="white", label=label)
    for xi, v in zip(x + off, vals):
        ax.annotate(fmt.format(v), (xi, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5, color=INK)
    return bs


bars(a, "any_haz_viol", -1.5 * w, "no_cbf", ORANGE, label="no filter: entered a hazard")
bars(a, "any_clear_viol", -0.5 * w, "no_cbf", ORANGE, hatch="//", label="no filter: clearance violation")
bars(a, "any_haz_viol", 0.5 * w, "full", BLUE, label="filter: entered a hazard")
bars(a, "any_clear_viol", 1.5 * w, "full", BLUE, hatch="//", label="filter: clearance violation")
a.set_xticks(x, [lab for _, lab in PLANTS])
a.set_ylim(0, 0.95)
a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
a.set_ylabel(f"episodes ({n(PLANTS[0][0], 'full')} sites)")
a.set_title("The filter alone keeps the robot out", loc="left", fontsize=10.5, color=INK)
a.legend(fontsize=8, frameon=False, loc="upper right")

w2 = 0.3
for off, variant, color, lab in ((-w2 / 2, "no_cbf", ORANGE, "no filter"), (w2 / 2, "full", BLUE, "filter")):
    vals = [mean(p, variant, "norm_class") for p, _ in PLANTS]
    b.bar(x + off, vals, w2, color=color, edgecolor="white", label=lab)
    for xi, v in zip(x + off, vals):
        b.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5, color=INK)
b.set_xticks(x, [lab for _, lab in PLANTS])
b.set_ylim(0, 0.9)
b.set_ylabel("score (class-weighted, normalised)")
b.set_title("On the Go2, entering hazards costs score", loc="left", fontsize=10.5, color=INK)
b.legend(fontsize=8, frameon=False, loc="upper right")

for ax in (a, b):
    ax.grid(axis="y", color="#e3e5e8", lw=0.8)
    ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("figures/mujoco/hazard_stress.png", dpi=170)
print("wrote figures/mujoco/hazard_stress.png")
