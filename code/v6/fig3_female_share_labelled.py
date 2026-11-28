"""Figure 3 of the DSH paper (Section 3.1): female share of gendered subjects per novel, with the novels named in
the text labelled. Added 7 Nov 2026, branch fig3-labels: a copy of code/v6/fig3_female_share_labelled.py (unchanged there)
with one addition, the LABELS block; points, jitter and group lines are drawn exactly as before.

Original docstring:
Figure 2 of the DSH paper (Section 3.1): female share of gendered subjects per novel, by author gender.

Same design as fig1_female_share in code/06_analysis/figures_v5_r2.py (results/v6/), renumbered for the paper
(Figure 1 is now the sentence-to-sequence figure). One change: the panel titles give the language only; the odds
ratios and p-values are reported in Table 3. Pass --stats to put them back in the titles.

Usage (from the repo root):
    python code/v6/fig3_female_share_labelled.py data/final/gendered_all_corrected_v6.zip results/v6/results.pkl results/v6_fig3_labelled

Outputs: fig3_female_share_labelled.png (300 dpi), .pdf, _values.csv. Originally: fig3_female_share_labelled.png (300 dpi), fig3_female_share_labelled.pdf, fig3_female_share_labelled_values.csv (every point drawn).
Read-only on the frozen data and on results/v6/.
"""
import hashlib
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

DATA, PKL, OUT = sys.argv[1:4]
STATS = "--stats" in sys.argv[4:]
os.makedirs(OUT, exist_ok=True)

with zipfile.ZipFile(DATA) as z:
    raw_bytes = z.read(z.namelist()[0])
sha = hashlib.sha256(raw_bytes).hexdigest()
raw = pd.read_csv(pd.io.common.BytesIO(raw_bytes), low_memory=False,
                  usecols=["novel", "language", "author_gender", "gender_final"])
rq1 = pickle.load(open(PKL, "rb"))["rq1_after"].set_index("language")

AUTH = {"female": dict(color="#6250d6", marker="o", label="Female-authored"),
        "male": dict(color="#1baf7a", marker="s", label="Male-authored")}
LANGS = [("chinese", "Chinese"), ("english", "English"), ("french", "French")]
INK, GRID = "#222222", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "xtick.color": "#444444", "ytick.color": "#444444",
                     "axes.labelcolor": INK, "axes.titlecolor": INK})

d = raw[raw.gender_final.isin(["F", "M"])]
share = (d.groupby(["language", "novel", "author_gender"]).gender_final
         .agg(n="size", pct=lambda x: (x == "F").mean() * 100).reset_index())

# the group lines must equal the analysis of record
for L, _ in LANGS:
    for ag, col in [("female", "female_share_F_authors"), ("male", "female_share_M_authors")]:
        x = d[(d.language == L) & (d.author_gender == ag)]
        assert abs((x.gender_final == "F").mean() - rq1.loc[L, col]) < 1e-12, f"{L}/{ag}: share differs from results.pkl"

# novels named in Section 3.1; Chinese titles as their English glosses in the text
LABELS = {
    "f_weiwang": ("The Undying Day", 14, 6, "left"),
    "f_2037huaxue": ("Chemical Notes\nof 2037", -12, 4, "right"),
    "m_yinhezhixin": ("The Heart of\nthe Galaxy", 12, -2, "left"),
    "m_qifengzhicheng": ("The City Where\nthe Wind Rises", 12, 6, "left"),
    "m_santi": ("Death\u2019s End", 12, 4, "left"),
    "f_ancillary": ("Ancillary Justice", 12, -2, "left"),
    "f_jonathan": ("Jonathan Strange\n& Mr Norrell", 12, -8, "left"),
    "f_the_calculating": ("The Calculating\nStars", -12, 0, "right"),
    "m_gateway": ("Gateway", 12, 4, "left"),
    "f_levangile": ("L\u2019\u00c9vangile\nselon Myriam", -12, -6, "right"),
    "f_le_gout": ("Le Go\u00fbt de\nl\u2019immortalit\u00e9", -12, 6, "right"),
}

jit = np.random.default_rng(1)          # same jitter seed as the v5_r2/v6 figure
rows = []
fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.2 if not STATS else 4.4), sharey=True)
for ax, (L, Ln) in zip(axes, LANGS):
    r = rq1.loc[L]
    for i, (ag, st) in enumerate(AUTH.items()):
        x = share[(share.language == L) & (share.author_gender == ag)]
        xs = i + jit.uniform(-0.13, 0.13, len(x))
        ax.scatter(xs, x.pct, s=36, color=st["color"], marker=st["marker"], edgecolor="white", linewidth=1, zorder=3)
        g = 100 * (r.female_share_F_authors if ag == "female" else r.female_share_M_authors)
        ax.plot([i - 0.25, i + 0.25], [g, g], color="black", lw=2.2, solid_capstyle="butt", zorder=4)
        ax.text(i + 0.29, g, f"{g:.0f}%", va="center", fontsize=8, color=INK)
        for n, xx, p in zip(x.novel, xs, x.pct):
            if n in LABELS:
                t, dx, dy, ha = LABELS[n]
                ax.annotate(t, (xx, p), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                            fontsize=6.8, fontstyle="italic", color="#444444", zorder=5,
                            arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.6, shrinkA=0, shrinkB=3))
        rows += [dict(language=L, author_gender=ag, novel=n, mentions=k, female_pct=p, x_drawn=xx)
                 for n, k, p, xx in zip(x.novel, x.n, x.pct, xs)]
        rows.append(dict(language=L, author_gender=ag, novel="(all mentions)", mentions=len(d[(d.language == L) & (d.author_gender == ag)]),
                         female_pct=g, x_drawn=np.nan))
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Female-\nauthored", "Male-\nauthored"]); ax.set_xlim(-0.95, 2.0)
    ax.set_ylim(0, 100); ax.grid(True, axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    if STATS:
        p = ("= " + f"{r.GEE_p:.3f}".lstrip("0")) if r.GEE_p >= 0.001 else "< .001"
        ax.set_title(f"{Ln}\nOR {r.GEE_OR:.2f} [{r.OR_lo:.2f}, {r.OR_hi:.2f}], p {p}", fontsize=9.5)
    else:
        ax.set_title(Ln, fontsize=10)
axes[0].set_ylabel("Female subjects (% of gendered subjects)")
h = [Line2D([], [], ls="none", marker=st["marker"], markersize=7, markerfacecolor=st["color"], markeredgecolor="white",
            label=st["label"]) for st in AUTH.values()]
h.append(Line2D([], [], color="black", lw=2.2, label="Share over all mentions"))
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(f"{OUT}/fig3_female_share_labelled.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{OUT}/fig3_female_share_labelled.pdf", bbox_inches="tight")
plt.close(fig)

v = pd.DataFrame(rows)
v.to_csv(f"{OUT}/fig3_female_share_labelled_values.csv", index=False)
with open(f"{OUT}/fig3_female_share_labelled_values.csv", "a") as fh:
    fh.write(f"# input {os.path.basename(DATA)} csv sha256 {sha}; group lines checked against {PKL}\n")
print(f"input sha256 {sha}\nnovels drawn: {(v.novel != '(all mentions)').sum()}\nwritten to {OUT}")
