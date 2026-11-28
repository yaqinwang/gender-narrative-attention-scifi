"""Figure 4 of the DSH paper (Section 3.2): entry vs persistence per novel. Added 8 Nov 2026, branch fig4-no-inertia.

A copy of the Figure 4 part of code/v6/single_shuffle_figures.py (unchanged there) with one change: the diagonal
persistence = entry is labelled "No inertia (OR 1)" instead of "Random order (OR 1)". Within-chapter shuffles keep
each chapter's female share, so their persistence lies well above entry (Table 4); the diagonal is the line of no
inertia, not the shuffled baseline. Points, lines and axes are drawn exactly as before.

Usage (from the repo root):
    python code/v6/fig4_entry_persistence_no_inertia.py results/v6/results.pkl results/v6_fig4_no_inertia
"""
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

PKL, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
res = pickle.load(open(PKL, "rb"))

# style and helpers of figures_v5_r2.py, unchanged
AUTH = {"female": dict(color="#6250d6", marker="o", label="Female-authored"),
        "male": dict(color="#1baf7a", marker="s", label="Male-authored")}
LANGS = [("chinese", "Chinese"), ("english", "English"), ("french", "French")]
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "xtick.color": "#444444", "ytick.color": "#444444",
                     "axes.labelcolor": INK, "axes.titlecolor": INK})
notes = []


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def author_legend(fig, extra=(), ncol=2):
    h = [Line2D([], [], ls="none", marker=st["marker"], markersize=7, markerfacecolor=st["color"], markeredgecolor="white",
                label=st["label"]) for st in AUTH.values()] + list(extra)
    fig.legend(handles=h, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, -0.02))


# ------------------------------------------------------------- Figure 4 (paper numbering): entry vs persistence (RQ2), code of figures_v5_r2.py, unchanged
nv = res["novel_after"]
logit = lambda p: np.log(p / (1 - p))
ok = nv.entry.between(0, 1, inclusive="neither") & nv.persist.between(0, 1, inclusive="neither")
for r in nv[~ok].itertuples():
    notes.append(dict(figure="fig2", item=r.novel, value=f"dropped: entry {r.entry:.4f}, persistence {r.persist:.4f} (0, 1 or undefined)"))
nv = nv[ok]
XT = [0.01, 0.03, 0.1, 0.3, 0.5, 0.7]
YT = [0.2, 0.3, 0.5, 0.7, 0.9, 0.97, 0.99]
xlo, xhi, ylo, yhi = logit(0.005), logit(0.8), logit(0.15), logit(0.995)
fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.0), sharex=True, sharey=True)
for ax, (L, Ln) in zip(axes, LANGS):
    xx = np.linspace(xlo, xhi, 50)
    for orv, ls in ((3, ":"), (10, "-"), (30, ":")):
        ax.plot(xx, xx + np.log(orv), color="#9a9a9a", lw=0.9, ls=ls, zorder=1)
        xl = min(xhi - 0.25, yhi - 0.35 - np.log(orv))
        ax.text(xl, xl + np.log(orv) + 0.08, f"OR {orv}", fontsize=7, color=MUTED, ha="right", va="bottom",
                rotation=45, rotation_mode="anchor", transform_rotates_text=True)
    ax.plot(xx, xx, color="#d62728", lw=1.1, ls="--", zorder=1)
    ax.text(xhi - 0.25, xhi - 0.33, "No inertia", fontsize=7.5, color="#d62728", ha="right", va="top",
            rotation=45, rotation_mode="anchor", transform_rotates_text=True)
    for ag, st in AUTH.items():
        x = nv[(nv.language == L) & (nv.author_gender == ag)]
        ax.scatter(logit(x.entry), logit(x.persist), s=30, color=st["color"], marker=st["marker"], edgecolor="white",
                   linewidth=1, zorder=3)
        ax.scatter(np.median(logit(x.entry)), np.median(logit(x.persist)), s=170, facecolor="none", edgecolor=st["color"],
                   marker=st["marker"], linewidth=2, zorder=4)
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
    ax.set_xticks(logit(np.array(XT))); ax.set_xticklabels([f"{t:g}" for t in XT], fontsize=7.5)
    ax.set_yticks(logit(np.array(YT))); ax.set_yticklabels([f"{t:g}" for t in YT], fontsize=7.5)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title(Ln, fontsize=10); ax.set_xlabel("Entry: P(female | previous male)")
axes[0].set_ylabel("Persistence: P(female | previous female)")
author_legend(fig, [Line2D([], [], ls="none", marker="o", markersize=10, markerfacecolor="none", markeredgecolor=MUTED,
                           markeredgewidth=1.8, label="Group median"),
                    Line2D([], [], color="#9a9a9a", lw=0.9, label="Constant odds ratio (3, 10, 30)"),
                    Line2D([], [], color="#d62728", lw=1.1, ls="--", label="No inertia (OR 1)")], ncol=5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "fig4_entry_persistence")

pd.DataFrame(notes).to_csv(f"{OUT}/fig4_notes.csv", index=False)
print("written to", OUT)
