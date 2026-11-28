"""Figures 1-4 for results v5_r2 (PNG 300 dpi and PDF).
Usage: python figures_v5_r2.py DATA_ZIP OUTDIR
Reads OUTDIR/results.pkl (rq2_analysis.py) and OUTDIR/episode_summary.csv (run_v5_r2.py); writes OUTDIR/fig*_*.png|pdf
and OUTDIR/figures_v5_r2_notes.csv (novels dropped from Figure 2, Figure 3 row values)."""
import os
import pickle
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import episodes_baseline as eb

DATA, OUT = sys.argv[1:3]
res = pickle.load(open(f"{OUT}/results.pkl", "rb"))
summ = pd.read_csv(f"{OUT}/episode_summary.csv")
with zipfile.ZipFile(DATA) as z:
    raw = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)

AUTH = {"female": dict(color="#6250d6", marker="o", label="Female-authored"),
        "male": dict(color="#1baf7a", marker="s", label="Male-authored")}
SUBJ = {"F": "#eb6834", "M": "#2a78d6"}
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


# ------------------------------------------------------------- Figure 1: female share per novel (RQ1)
d = raw[raw.gender_final.isin(["F", "M"])]
share = d.groupby(["language", "novel", "author_gender"]).gender_final.apply(lambda x: (x == "F").mean() * 100).reset_index(name="pct")
rq1 = res["rq1_after"].set_index("language")
jit = np.random.default_rng(1)
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.9), sharey=True)
for ax, (L, Ln) in zip(axes, LANGS):
    r = rq1.loc[L]
    for i, (ag, st) in enumerate(AUTH.items()):
        x = share[(share.language == L) & (share.author_gender == ag)]
        ax.scatter(i + jit.uniform(-0.13, 0.13, len(x)), x.pct, s=36, color=st["color"], marker=st["marker"],
                   edgecolor="white", linewidth=1, zorder=3)
        g = 100 * (r.female_share_F_authors if ag == "female" else r.female_share_M_authors)
        ax.plot([i - 0.25, i + 0.25], [g, g], color="black", lw=2.2, solid_capstyle="butt", zorder=4)
        ax.text(i + 0.29, g, f"{g:.0f}%", va="center", fontsize=8, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Female-\nauthored", "Male-\nauthored"]); ax.set_xlim(-0.55, 1.75)
    ax.set_ylim(0, 100); ax.grid(True, axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    p = ("= " + f"{r.GEE_p:.3f}".lstrip("0")) if r.GEE_p >= 0.001 else "< .001"
    ax.set_title(f"{Ln}\nOR {r.GEE_OR:.2f} [{r.OR_lo:.2f}, {r.OR_hi:.2f}], p {p}", fontsize=9.5)
axes[0].set_ylabel("Female subjects (% of gendered subjects)")
author_legend(fig, [Line2D([], [], color="black", lw=2.2, label="Share over all mentions")], ncol=3)
fig.tight_layout(rect=(0, 0.07, 1, 1))
save(fig, "fig1_female_share")

# ------------------------------------------------------------- Figure 2: entry vs persistence (RQ2)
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
save(fig, "fig2_entry_persistence")

# ------------------------------------------------------------- Figure 3: one chapter vs random order (RQ3)
CH = "m_le_territoire_ch13"
s = eb.sequence(raw)
f = s[s.chapter_file == CH].F.values
rng = np.random.default_rng(eb.SEED)
rows = [("Observed", f)] + [(f"Random order {i}", rng.permutation(f)) for i in (1, 2, 3)]


def mean_runs(v):
    g, ln, _ = eb._runs(v, np.zeros(len(v), int))
    return ln[g == 1].mean(), ln[g == 0].mean()


fig, ax = plt.subplots(figsize=(9.6, 2.9))
for k, (lab, v) in enumerate(rows):
    y = len(rows) - 1 - k
    for i, x in enumerate(v):
        ax.add_patch(plt.Rectangle((i, y + 0.12), 1, 0.76, color=SUBJ["F" if x else "M"], lw=0))
    mF, mM = mean_runs(v)
    notes.append(dict(figure="fig3", item=lab, value=f"mean female episode {mF:.2f}, mean male episode {mM:.2f}"))
    ax.text(len(v) + 3, y + 0.5, f"F {mF:.1f}   M {mM:.1f}", va="center", fontsize=8.5, color=INK)
    ax.text(-3, y + 0.5, lab, va="center", ha="right", fontsize=8.5, color=INK)
ax.text(len(f) + 3, len(rows) + 0.15, "Mean episode length", fontsize=8, color=MUTED, va="bottom")
ax.set_xlim(0, len(f)); ax.set_ylim(0, len(rows) + 0.1)
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlabel(f"Sentence with a gendered subject (chapter {CH}, {len(f)} sentences, {f.mean():.0%} female)")
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SUBJ["F"], label="Female subject"),
                    plt.Rectangle((0, 0), 1, 1, color=SUBJ["M"], label="Male subject")],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0.08, 0.1, 0.9, 1))
save(fig, "fig3_chapter_vs_random")

# ------------------------------------------------------------- Figure 4: female mentions in 5+ episodes (RQ3)
m = summ[(summ.measure == "mentions_5plus") & (summ.gender == "F")]
fig, ax = plt.subplots(figsize=(7.2, 3.9))
labels = []
y = 0
for L, Ln in LANGS:
    for ag in ("female", "male"):
        r = m[(m.language == L) & (m.author_gender == ag)].iloc[0]; st = AUTH[ag]
        ex, ob = 100 * r.expected, 100 * r.observed
        ax.plot([ex, ob], [y, y], color=st["color"], lw=1.6, zorder=2)
        ax.scatter([ex], [y], s=70, facecolor="white", edgecolor=st["color"], marker=st["marker"], linewidth=1.8, zorder=3)
        ax.scatter([ob], [y], s=70, color=st["color"], marker=st["marker"], edgecolor="white", linewidth=1, zorder=4)
        ax.text(ex - 2, y, f"{ex:.0f}%", ha="right", va="center", fontsize=8, color=MUTED)
        ax.text(ob + 2, y, f"{ob:.0f}%", ha="left", va="center", fontsize=8, color=INK)
        labels.append(f"{Ln}, {st['label'].lower()}")
        y -= 1
    y -= 0.5
ys = [0, -1, -2.5, -3.5, -5, -6]
ax.set_yticks(ys); ax.set_yticklabels(labels); ax.set_xlim(0, 100); ax.set_ylim(-6.7, 0.7)
ax.set_xlabel("Female-subject sentences in episodes of 5+ sentences (%, mean over novels)")
ax.grid(True, axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
author_legend(fig, [Line2D([], [], ls="none", marker="o", markersize=7, markerfacecolor="white", markeredgecolor=MUTED,
                           markeredgewidth=1.6, label="Random order"),
                    Line2D([], [], ls="none", marker="o", markersize=7, markerfacecolor=MUTED, markeredgecolor="white",
                           label="Observed")], ncol=4)
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "fig4_episodes_vs_random")

pd.DataFrame(notes).to_csv(f"{OUT}/figures_v5_r2_notes.csv", index=False)
print("figures written")
