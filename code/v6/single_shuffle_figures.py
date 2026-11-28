"""Figures 4 and 5 of the DSH paper, from the single shared random-order simulation (code/v6/single_shuffle.py).

Figure 4 (entry vs persistence, Section 3.2): the drawing code of code/06_analysis/figures_v5_r2.py (its "Figure 2"),
copied unchanged. It plots each novel's observed entry and persistence (results/v6/results.pkl, novel_after) on logit
axes; its "Random order" line is the diagonal persistence = entry (odds ratio 1), drawn analytically, so no simulated
baseline enters this figure and it is the same as the paper's Figure 4.
Figure 5 (episode survival, Section 3.3): the drawing code of code/v6/fig5_episode_survival.py, copied unchanged,
reading the observed and random survival values of the single simulation (OUTDIR/episode_survival_values.csv) instead
of running its own shuffles.

Usage (from the repo root):
    python code/v6/single_shuffle_figures.py results/v6/results.pkl results/v6_single_shuffle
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
    ax.text(xhi - 0.25, xhi - 0.33, "Random order", fontsize=7.5, color="#d62728", ha="right", va="top",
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
                    Line2D([], [], color="#d62728", lw=1.1, ls="--", label="Random order (OR 1)")], ncol=5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "fig4_entry_persistence")

# ------------------------------------------------------------- Figure 5: episode survival, from the single simulation
v = pd.read_csv(f"{OUT}/episode_survival_values.csv")
KMAX = int(v.k.max())
grp = (v.dropna(subset=["observed"]).groupby(["language", "author_gender", "gender", "k"])
       [["observed", "random"]].mean().reset_index())
nn = v.dropna(subset=["observed"]).groupby(["language", "author_gender", "gender"]).novel.nunique().rename("novels")
grp = grp.merge(nn.reset_index(), on=["language", "author_gender", "gender"])
grp.to_csv(f"{OUT}/fig5_episode_survival_groups.csv", index=False)

# ---------------------------------------------------------------- draw
COL = {"F": "#7F77DD", "M": "#1D9E75"}          # subject colours of Figure 1
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "xtick.color": "#444444", "ytick.color": "#444444",
                     "axes.labelcolor": INK, "axes.titlecolor": INK})
LANGS = [("chinese", "Chinese"), ("english", "English"), ("french", "French")]
AUTH = [("female", "Female-authored"), ("male", "Male-authored")]
fig, axes = plt.subplots(3, 2, figsize=(7.6, 8.4), sharex=True, sharey=True)
for i, (L, Ln) in enumerate(LANGS):
    for j, (ag, An) in enumerate(AUTH):
        ax = axes[i, j]
        lab = []
        for G in "FM":
            x = grp[(grp.language == L) & (grp.author_gender == ag) & (grp.gender == G)].sort_values("k")
            ax.plot(x.k, 100 * x.observed, color=COL[G], lw=2.0, zorder=3)
            ax.plot(x.k, 100 * x.random, color=COL[G], lw=1.4, ls=(0, (3, 2)), zorder=2)
            o5, r5 = x[x.k == 5].observed.iloc[0] * 100, x[x.k == 5].random.iloc[0] * 100
            lab.append(f"{G}  5+: {o5:.0f}% vs {r5:.0f}%")
        ax.text(0.03, 0.04, "\n".join(lab), transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color=INK,
                linespacing=1.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#dddddd", lw=0.6))
        ax.set_yscale("log"); ax.set_ylim(0.5, 100); ax.set_xlim(1, KMAX)
        ax.set_yticks([1, 2, 5, 10, 20, 50, 100]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50", "100"])
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.axvline(5, color="#bbbbbb", lw=0.7, ls=":", zorder=1)
        ax.grid(True, which="major", axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        if i == 0:
            ax.set_title(An, fontsize=10, fontweight="bold")
        if j == 0:
            ax.set_ylabel(f"{Ln}\n% of subjects in episodes ≥ k\n(log scale)", fontsize=9)
for ax in axes[-1]:
    ax.set_xlabel("Episode length k (sentences)")
h = [Line2D([], [], color=COL["F"], lw=2.0, label="Female subjects, observed"),
     Line2D([], [], color=COL["F"], lw=1.4, ls=(0, (3, 2)), label="Female subjects, random order"),
     Line2D([], [], color=COL["M"], lw=2.0, label="Male subjects, observed"),
     Line2D([], [], color=COL["M"], lw=1.4, ls=(0, (3, 2)), label="Male subjects, random order")]
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.005), fontsize=8.5)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(f"{OUT}/fig5_episode_survival.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{OUT}/fig5_episode_survival.pdf", bbox_inches="tight")
plt.close(fig)
pd.DataFrame(notes).to_csv(f"{OUT}/fig4_notes.csv", index=False)
print(f"Figure 4 and Figure 5 written to {OUT}")
