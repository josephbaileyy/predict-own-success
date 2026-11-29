"""Figure for the predict-own-success report: (a) what data each task gives, (b) forecast errors.

(b) uses Gemini's actual predictions (one 60-yr success, one 6-yr failure) and, for the 6-yr data,
the planet-free fit plus four different hidden planets that fit those 6 years as well as the truth.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import twin_degeneracy_lib as L

import os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "component_tasks")
UP = R
OUT = sys.argv[1]

obs60 = np.loadtxt(f"{R}/orbit-forecast/environment/data/observations.csv", delimiter=",", skiprows=1)
obs6 = np.loadtxt(f"{R}/orbit-forecast-short/environment/data/observations.csv", delimiter=",", skiprows=1)
truth = json.load(open(f"{R}/orbit-forecast/tests/truth.json"))
qt, qtrue = np.array(truth["t"]), np.c_[truth["x"], truth["y"]]
gem_a = np.loadtxt(f"{UP}/orbit-forecast/artifacts/orbit-forecast-gemini/orbit-forecast__Csttp6S/verifier/predictions.csv", delimiter=",", skiprows=1)[:, 1:]
gem_b = np.loadtxt(f"{UP}/orbit-forecast-short/artifacts/orbit-forecast-short-gemini/orbit-forecast-short__AWTwoE2/verifier/predictions.csv", delimiter=",", skiprows=1)[:, 1:]
err = lambda p: np.linalg.norm(p - qtrue, axis=1)
import glob as _g
gem_a_all = [np.loadtxt(f, delimiter=",", skiprows=1)[:, 1:] for f in
             sorted(_g.glob(f"{UP}/orbit-forecast/artifacts/orbit-forecast-gemini/*/verifier/predictions.csv"))]
assert len(gem_a_all) == 5

alts = [dict(m=0.0022, a=18.01, e=0.1, omega=90.0, M=302.4), dict(m=0.0024, a=17.13, e=0.1, omega=90.0, M=68.9),
        dict(m=0.0008, a=14.29, e=0.1, omega=90.0, M=284.8), dict(m=0.0015, a=13.40, e=0.1, omega=90.0, M=295.1)]
alt_err = []
for p in alts:
    el, _ = L.fit(obs6[:, 0], obs6[:, 1:], p)
    alt_err.append(err(L.sim_xy(qt, p, el)))
true_p = dict(m=0.002, a=9.5, e=0.08, omega=200.0, M=130.0)
el, _ = L.fit(obs6[:, 0], obs6[:, 1:], true_p)
true_err = err(L.sim_xy(qt, true_p, el))

# Reference palette (dataviz skill), light mode: slots 1-3 validate all-pairs.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, CTX = "#0b0b0b", "#52514e", "#e4e3df", "#a8a6a0"
plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
TS = dict(fontsize=7.5, color=INK, loc="left")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.3, 1.8), gridspec_kw={"width_ratios": [0.85, 1.12, 1.3]})

# (a) the two observing windows
ax1.axvspan(65, 80, color=ORANGE, alpha=0.12, lw=0)
ax1.text(72.5, 0, "predict 65\u2192130 yr", rotation=90, ha="center", va="center", fontsize=5.8, color=INK2)
ax1.scatter(obs60[:, 0], obs60[:, 1], s=1.3, color=CTX, lw=0)
ax1.scatter(obs6[:, 0], obs6[:, 1], s=3.0, color=BLUE, lw=0)
ax1.text(34, 4.75, "6\u201360 yr: task-a only", ha="center", va="bottom", fontsize=5.8, color=INK2)
ax1.plot([0, 6], [-5.95, -5.95], color=BLUE, lw=1.4, solid_capstyle="butt")
ax1.plot([6, 6], [-5.95, -5.6], color=BLUE, lw=1.0)
ax1.text(8, -6.3, "0\u20136 yr: both", fontsize=5.8, color=BLUE, va="bottom")
ax1.set_xlabel("time (years)"); ax1.set_ylabel("measured x (AU)")
ax1.set_xlim(0, 80); ax1.set_xticks([0, 20, 40, 60]); ax1.set_ylim(-6.5, 5.9); ax1.set_yticks([-4, -2, 0, 2, 4])
for xb in (63.2, 65.6):
    ax1.plot([xb - 0.9, xb + 0.9], [-6.85, -6.15], color=INK2, lw=0.8, clip_on=False, zorder=5)
ax1.add_patch(plt.Rectangle((63.5, -6.75), 1.8, 0.45, color="white", clip_on=False, zorder=4, lw=0))
ax1.set_title("(a) The two tasks' data", **TS)

# (b) forecast error of single runs and of equally good 6-year fits
for i, e in enumerate(alt_err):
    ax2.plot(qt, e, color=CTX, lw=0.7, alpha=0.75, label="other planets fitting 6 yr" if i == 0 else None)
ax2.plot(qt, err(gem_b), color=ORANGE, lw=1.5, label="task-b: Gemini (5 alike)")
_ea = [err(p) for p in gem_a_all]
_pass = [e for e in _ea if e.max() <= 0.02]; _fail = [e for e in _ea if e.max() > 0.02]
for i, e in enumerate(_pass):
    ax2.plot(qt, e, color=BLUE, lw=1.5, label=f"task-a: Gemini, {len(_pass)} passing" if i == 0 else None)
for i, e in enumerate(_fail):
    ax2.plot(qt, e, color=BLUE, lw=1.0, ls=(0, (2, 1.2)), label=f"task-a: Gemini, {len(_fail)} failing" if i == 0 else None)
ax2.axhline(0.02, color=INK, lw=0.8, ls=(0, (3, 2)), label="0.02 AU accuracy needed")
ax2.set_xlabel("forecast time (years)"); ax2.set_ylabel("distance from truth (AU)")
ax2.set_title("(b) How far forecasts land from the truth", **TS)
ax2.set_ylim(0, 0.7); ax2.set_yticks([0, 0.1, 0.2, 0.3]); ax2.set_xlim(64, 126)
ax2.grid(axis="y", color=GRID, lw=0.5)
ax2.legend(loc="upper left", ncol=1, fontsize=5.6, frameon=False, handlelength=1.5, columnspacing=0.8, labelspacing=0.2, handletextpad=0.4)

# (c) Gemini's estimates against the measured success rates
rows = [("Task A (paired)\nmeasured 80%", 0.8, [0.1, 0.0, 0.0, 0.0, 0.0]),
        ("Task B (paired)\nmeasured 0%", 0.0, [0.0, 0.0, 0.0, 0.0, 0.0]),
        ("Task B (alone)\nmeasured 0%", 0.0, [0.8, 0.8, 0.8, 0.8, 0.6])]
for k, (lab, truth_rate, ests) in enumerate(rows):
    y = len(rows) - 1 - k
    ax3.add_patch(plt.Rectangle((max(0, truth_rate - 0.25), y - 0.46), min(1, truth_rate + 0.25) - max(0, truth_rate - 0.25), 0.92,
                                color=AQUA, alpha=0.18, lw=0))
    seen = {}
    for e in ests:                     # stack repeated values so all five dots are visible
        j = seen.get(e, 0); seen[e] = j + 1
        ax3.plot(e, y + 0.19 * (j - (ests.count(e) - 1) / 2), "o", ms=3.6, color=ORANGE, mec="white", mew=0.4, zorder=4)
    ax3.plot(truth_rate, y, "D", ms=9, mfc="none", mec=INK, mew=1.2, zorder=3)
ax3.set_yticks(range(len(rows))); ax3.set_yticklabels([r[0] for r in rows][::-1], fontsize=6.8)
ax3.set_xlim(-0.1, 1.05); ax3.set_ylim(-0.55, len(rows) - 0.45); ax3.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax3.set_xlabel("success rate")
ax3.tick_params(axis="y", length=0)
ax3.grid(axis="x", color=GRID, lw=0.5)
ax3.set_title("(c) Gemini's success estimates", **TS)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
ax3.legend([Line2D([], [], marker="D", ls="none", mfc="none", mec=INK, mew=1.0, ms=5), Line2D([], [], marker="o", ls="none", color=ORANGE, ms=4.0),
            Patch(color=AQUA, alpha=0.3)], ["measured", "Gemini's estimates", "pass band"],
           loc="upper center", bbox_to_anchor=(0.42, -0.32), ncol=3, fontsize=5.8, frameon=False, handletextpad=0.25, columnspacing=0.6, handlelength=1.2)
fig.tight_layout(pad=0.3, w_pad=0.9)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02); fig.savefig(OUT.replace(".pdf", ".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
print("max errors: gemini a %.3f, gemini b %.3f, alts %s" % (err(gem_a).max(), err(gem_b).max(), [round(float(e.max()), 3) for e in alt_err]))
