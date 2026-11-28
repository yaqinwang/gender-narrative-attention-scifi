"""Section 3.3, first paragraph: the example chapter (Le Territoire humain, ch. 13) against 1,000 shuffles.

Added 19 Nov 2026, branch submission. The values were first computed in a chat session; this script recomputes them
from the sequence written by code/v6/fig_methods_split.py (fig_methods_values.json, key figure_2), so that the
paragraph can be regenerated from the repository.
The chapter's sequence of gendered subjects (first gendered subject per sentence, as in Figure 2) is shuffled 1,000
times with numpy default_rng(20261023), keeping its length and its number of female subjects. For each shuffle the
mean length of female and of male episodes is computed; the script reports the observed means, the mean over the
shuffles, the central 95% interval and the maximum.

Usage (from the repo root):
    python code/v6/chapter_example_shuffles.py results/v6_fig1_fig2_r2/fig_methods_values.json OUTDIR
Output: chapter_example_shuffles.csv and chapter_example_shuffles_log.md.
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

VALUES, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
fig2 = json.load(open(VALUES, encoding="utf-8"))["figure_2"]
seq = np.array(list(fig2["sequence"]))
assert fig2["chapter_file"] == "m_le_territoire_ch13" and len(seq) == 167 and (seq == "F").sum() == 27


def mean_len(s, g):
    return float(np.mean([len(list(v)) for k, v in itertools.groupby(s) if k == g]))


def runs(s, g):
    return [len(list(v)) for k, v in itertools.groupby(s) if k == g]


rng = np.random.default_rng(20261023)
sh = [(mean_len(p, "F"), mean_len(p, "M")) for p in (rng.permutation(seq) for _ in range(1000))]
F, M = np.array([x[0] for x in sh]), np.array([x[1] for x in sh])
rows = []
for g, obs, arr in [("F", mean_len(seq, "F"), F), ("M", mean_len(seq, "M"), M)]:
    lo, hi = np.percentile(arr, [2.5, 97.5])
    rows.append(dict(gender=g, subjects=int((seq == g).sum()), episodes=len(runs(seq, g)),
                     longest_episode=max(runs(seq, g)), observed_mean=obs, shuffled_mean=arr.mean(),
                     shuffled_lo95=lo, shuffled_hi95=hi, shuffled_max=arr.max(), shuffles_at_or_above_observed=int((arr >= obs).sum())))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "chapter_example_shuffles.csv"), index=False)
L_ = ["# Le Territoire humain, ch. 13, against 1,000 shuffles (seed 20261023)", "",
      "| Gender | Subjects | Episodes | Longest | Observed mean | Shuffled mean | 95% interval | Max | Shuffles >= observed |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for r in res.itertuples():
    L_.append(f"| {r.gender} | {r.subjects} | {r.episodes} | {r.longest_episode} | {r.observed_mean:.2f} | {r.shuffled_mean:.2f} | "
              f"{r.shuffled_lo95:.2f}–{r.shuffled_hi95:.2f} | {r.shuffled_max:.2f} | {r.shuffles_at_or_above_observed} |")
open(os.path.join(OUT, "chapter_example_shuffles_log.md"), "w").write("\n".join(L_) + "\n")
print("\n".join(L_))
