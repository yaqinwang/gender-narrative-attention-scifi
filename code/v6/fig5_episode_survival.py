"""Figure 5 of the DSH paper (Section 3.3): how long the narration stays with female and male subjects,
observed and under random order.

For each novel and gender, the curve gives the share of that gender's subjects that stand in episodes of at least
k sentences (k = 1..KMAX). k = 2 is 1 minus the one-sentence share, k = 5 is the 5+ share of Table 7 (Table 6 after
the renumbering). Curves are means over novels in each language x author group, as in Table 7.

Random order: the same within-chapter shuffles as results/v6/episode_novels.csv (code/06_analysis/episodes_baseline.py:
seed 20261023, 1,000 shuffles, novels in the same order, same permutation call), so the k = 1, 2 and 5 values reproduce
that file exactly; the script stops if they do not.

Usage (from the repo root):
    python code/v6/fig5_episode_survival.py data/final/gendered_all_corrected_v6.zip results/v6/episode_novels.csv results/v6_fig5

Outputs: fig5_episode_survival.png (300 dpi), .pdf, fig5_episode_survival_values.csv (per novel, gender, k: observed
and random mean), fig5_episode_survival_groups.csv (group means drawn). Read-only on the frozen data and results/v6/.
"""
import hashlib
import os
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "06_analysis"))
import episodes_baseline as eb

DATA, EPN, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
KMAX = 20
K = np.arange(1, KMAX + 1)

with zipfile.ZipFile(DATA) as z:
    raw_bytes = z.read(z.namelist()[0])
sha = hashlib.sha256(raw_bytes).hexdigest()
raw = pd.read_csv(pd.io.common.BytesIO(raw_bytes), low_memory=False,
                  usecols=["novel", "language", "author_gender", "chapter_file", "sent_id", "token_id", "gender_final"])
s = eb.sequence(raw[raw.gender_final.isin(["F", "M"])])


def survival(f, c):
    """Share of F (code 1) and M (code 0) subjects in episodes of length >= k, k = 1..KMAX."""
    g, ln, _ = eb._runs(f, c)
    out = {}
    for code, G in ((1, "F"), (0, "M")):
        l = ln[g == code]
        tot = l.sum()
        out[G] = np.full(KMAX, np.nan) if tot == 0 else np.array([l[l >= k].sum() for k in K]) / tot
    return out


rng = np.random.default_rng(eb.SEED)          # same seed, same order of draws as eb.episode_novels
rows = []
for (L, nov), d in s.groupby(["language", "novel"], sort=True):
    c = pd.factorize(d.chapter_file)[0]; f = d.F.values
    obs = survival(f, c)
    acc = {"F": np.zeros(KMAX), "M": np.zeros(KMAX)}
    for _ in range(eb.N_PERM):
        x = survival(f[np.lexsort((rng.random(len(f)), c))], c)
        for G in "FM":
            acc[G] += x[G]
    ag = d.author_gender.iloc[0]
    for G in "FM":
        exp = acc[G] / eb.N_PERM
        rows += [dict(language=L, novel=nov, author_gender=ag, gender=G, k=int(k), observed=o, random=e)
                 for k, o, e in zip(K, obs[G], exp)]
v = pd.DataFrame(rows)

# ---------------------------------------------------------------- check against the analysis of record
ref = pd.read_csv(EPN)
chk = v[v.k.isin([2, 5])].pivot_table(index=["novel", "gender"], columns="k", values=["observed", "random"])
for (nov, G), r in chk.iterrows():
    e = ref[(ref.novel == nov) & (ref.gender == G)].iloc[0]
    pairs = [(r[("observed", 2)], e.mentions_2plus), (r[("observed", 5)], e.mentions_5plus),
             (r[("random", 2)], e.mentions_2plus_expected), (r[("random", 5)], e.mentions_5plus_expected)]
    for a, b in pairs:
        assert (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-9, f"{nov}/{G}: {a} vs {b} (episode_novels.csv)"

grp = (v.dropna(subset=["observed"]).groupby(["language", "author_gender", "gender", "k"])
       [["observed", "random"]].mean().reset_index())
nn = v.dropna(subset=["observed"]).groupby(["language", "author_gender", "gender"]).novel.nunique().rename("novels")
grp = grp.merge(nn.reset_index(), on=["language", "author_gender", "gender"])
v.to_csv(f"{OUT}/fig5_episode_survival_values.csv", index=False)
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
print(f"input sha256 {sha}\nnovels: {v.novel.nunique()}; k=2 and k=5 reproduce {EPN}\nwritten to {OUT}")
