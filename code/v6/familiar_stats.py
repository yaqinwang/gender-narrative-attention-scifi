"""Main-text statistics for RQ1 and RQ2 with novels as units (Welch t, Cohen's d, regression with interaction,
2x2 transition tables). Added 5 Nov 2026 on branch familiar-stats; the mention-level GEE and fixed-effects models of
results/v6 and results/v6_rq1_pooled move to the supplement as robustness checks.

Usage (from the repo root):
    python code/v6/familiar_stats.py data/final/gendered_all_corrected_v6.zip results/v6/results.pkl results/v6_familiar

RQ1 (Table 3)
  - corpus-level female share per language x author group (all gendered subjects);
  - novel-level female share: means, SDs, Welch's t, Cohen's d (pooled SD);
  - across languages: OLS on novel shares, share ~ author * language vs share ~ author + language (F test of the
    interaction), and the common author difference from the additive model; also excluding f_mao and f_ancillary.
RQ2 (Table 5)
  - per novel, the 2x2 table of consecutive gendered subjects within chapters (previous F/M x current F/M; first
    gendered subject per sentence, as in the pipeline), odds ratio with 0.5 added to every cell (Haldane);
  - per language: median OR by author group, Welch's t and Cohen's d on log OR, novels with OR > 1.
Checks: corpus shares equal results.pkl rq1_after; transition counts per language x author equal results.pkl rq2_after.
Read-only on the frozen data and on results/v6/.
"""
import hashlib
import os
import pickle
import sys
import zipfile

import numpy as np
import pandas as pd
import scipy
import statsmodels
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "06_analysis"))
import episodes_baseline as eb

DATA, PKL, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
LANGS = ["chinese", "english", "french"]

with zipfile.ZipFile(DATA) as z:
    raw_bytes = z.read(z.namelist()[0])
sha = hashlib.sha256(raw_bytes).hexdigest()
raw = pd.read_csv(pd.io.common.BytesIO(raw_bytes), low_memory=False,
                  usecols=["novel", "language", "author_gender", "chapter_file", "sent_id", "token_id", "gender_final"])
d = raw[raw.gender_final.isin(["F", "M"])].copy()
d["F"] = (d.gender_final == "F").astype(int)
res = pickle.load(open(PKL, "rb"))


def welch(a, b):
    t = stats.ttest_ind(a, b, equal_var=False)
    sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return t.statistic, t.pvalue, (a.mean() - b.mean()) / sp


# ================================================================ RQ1
nov = d.groupby(["language", "author_gender", "novel"]).F.agg(n="size", share="mean").reset_index()
nov["share"] *= 100
rows = []
ref = res["rq1_after"].set_index("language")
for L in LANGS:
    x = d[d.language == L]
    cf, cm = 100 * x[x.author_gender == "female"].F.mean(), 100 * x[x.author_gender == "male"].F.mean()
    assert abs(cf / 100 - ref.loc[L, "female_share_F_authors"]) < 1e-12 and abs(cm / 100 - ref.loc[L, "female_share_M_authors"]) < 1e-12
    a = nov[(nov.language == L) & (nov.author_gender == "female")].share
    b = nov[(nov.language == L) & (nov.author_gender == "male")].share
    t, p, dd = welch(a, b)
    rows.append(dict(language=L, corpus_F_authors=cf, corpus_M_authors=cm, corpus_gap_pp=cf - cm,
                     novels_F=len(a), novels_M=len(b), mean_F=a.mean(), sd_F=a.std(), mean_M=b.mean(), sd_M=b.std(),
                     diff_pp=a.mean() - b.mean(), welch_t=t, welch_df=None, p=p, cohen_d=dd))
cf, cm = 100 * d[d.author_gender == "female"].F.mean(), 100 * d[d.author_gender == "male"].F.mean()
rows.append(dict(language="all three", corpus_F_authors=cf, corpus_M_authors=cm, corpus_gap_pp=cf - cm))
rq1 = pd.DataFrame(rows).drop(columns="welch_df")
rq1.to_csv(f"{OUT}/rq1_table.csv", index=False)

pooled = []
for label, excl in [("All novels", []), ("Excluding f_mao", ["f_mao"]), ("Excluding f_ancillary", ["f_ancillary"])]:
    w = nov[~nov.novel.isin(excl)].copy()
    w["female_author"] = (w.author_gender == "female").astype(int)
    full = smf.ols("share ~ female_author * C(language)", w).fit()
    add = smf.ols("share ~ female_author + C(language)", w).fit()
    av = anova_lm(add, full)
    lo, hi = add.conf_int().loc["female_author"]
    pooled.append(dict(variant=label, novels=len(w), interaction_F=av.F.iloc[1], df_num=int(av.df_diff.iloc[1]),
                       df_den=int(full.df_resid), interaction_p=av["Pr(>F)"].iloc[1],
                       common_diff_pp=add.params["female_author"], ci_lo=lo, ci_hi=hi, common_p=add.pvalues["female_author"]))
    if excl:   # per-language Welch with the exclusion, for the supplement
        for L in LANGS:
            a = w[(w.language == L) & (w.female_author == 1)].share; b = w[(w.language == L) & (w.female_author == 0)].share
            t, p, dd = welch(a, b)
            pooled[-1][f"{L}_welch_p"] = p; pooled[-1][f"{L}_d"] = dd
pooled = pd.DataFrame(pooled)
pooled.to_csv(f"{OUT}/rq1_pooled_novel_level.csv", index=False)

# ================================================================ RQ2: 2x2 transition tables per novel
s = eb.sequence(raw[raw.gender_final.isin(["F", "M"])])
s["prev"] = s.groupby("chapter_file").F.shift()
t2 = s.dropna(subset=["prev"])
tab = (t2.assign(FF=(t2.prev == 1) & (t2.F == 1), FM=(t2.prev == 1) & (t2.F == 0),
                 MF=(t2.prev == 0) & (t2.F == 1), MM=(t2.prev == 0) & (t2.F == 0))
       .groupby(["language", "author_gender", "novel"])[["FF", "FM", "MF", "MM"]].sum().reset_index())
# check: transition counts equal the pipeline's
r2 = res["rq2_after"].set_index(["language", "author_gender"])
for (L, ag), g in tab.groupby(["language", "author_gender"]):
    assert g[["FF", "FM", "MF", "MM"]].sum().sum() == r2.loc[(L, ag), "n_transitions"], (L, ag)
    assert abs(g.MF.sum() / (g.MF.sum() + g.MM.sum()) - r2.loc[(L, ag), "entry"]) < 1e-12
tab["OR"] = ((tab.FF + .5) * (tab.MM + .5)) / ((tab.FM + .5) * (tab.MF + .5))
tab["logOR"] = np.log(tab.OR)
tab["no_female_transition"] = (tab.FF + tab.FM) == 0
tab.to_csv(f"{OUT}/rq2_novel_2x2.csv", index=False)

rows = []
for L in LANGS:
    x = tab[tab.language == L]
    a, b = x[x.author_gender == "female"].logOR, x[x.author_gender == "male"].logOR
    t, p, dd = welch(a, b)
    rows.append(dict(language=L, median_OR_F_authors=np.exp(a.median()), median_OR_M_authors=np.exp(b.median()),
                     welch_t=t, p=p, cohen_d=dd, novels=len(x), novels_OR_above_1=int((x.OR > 1).sum())))
# sensitivity: excluding novels with no transition from a female subject (OR then rests on the 0.5 correction)
for L in LANGS:
    x = tab[(tab.language == L) & ~tab.no_female_transition]
    a, b = x[x.author_gender == "female"].logOR, x[x.author_gender == "male"].logOR
    t, p, dd = welch(a, b)
    rows.append(dict(language=f"{L} (excl. novels without F->x transitions)", median_OR_F_authors=np.exp(a.median()),
                     median_OR_M_authors=np.exp(b.median()), welch_t=t, p=p, cohen_d=dd, novels=len(x),
                     novels_OR_above_1=int((x.OR > 1).sum())))
rq2 = pd.DataFrame(rows)
rq2.to_csv(f"{OUT}/rq2_or_table.csv", index=False)

# ================================================================ log
def pv(v):
    return "< .001" if v < .001 else f"{v:.3f}".lstrip("0")


L_ = ["# Main-text statistics with novels as units (v6 data)", "",
      f"Generated by `code/v6/familiar_stats.py` from `{DATA}` (CSV sha256 {sha[:12]}…). "
      f"Python {sys.version.split()[0]}, statsmodels {statsmodels.__version__}, SciPy {scipy.__version__}, pandas {pd.__version__}. "
      "Corpus shares and transition counts checked against `results/v6/results.pkl`.", "",
      "## RQ1 (Table 3)", "",
      "| Language | Corpus % F / M authors | Gap (pp) | Novel mean ± SD, F authors | M authors | Welch t | p | d |",
      "|---|---:|---:|---:|---:|---:|---:|---:|"]
for r in rq1.itertuples():
    if r.language == "all three":
        L_.append(f"| all three | {r.corpus_F_authors:.1f} / {r.corpus_M_authors:.1f} | {r.corpus_gap_pp:.1f} | | | | | |")
    else:
        L_.append(f"| {r.language} | {r.corpus_F_authors:.1f} / {r.corpus_M_authors:.1f} | {r.corpus_gap_pp:.1f} | "
                  f"{r.mean_F:.1f} ± {r.sd_F:.1f} | {r.mean_M:.1f} ± {r.sd_M:.1f} | {r.welch_t:.2f} | {pv(r.p)} | {r.cohen_d:.2f} |")
L_ += ["", "Across languages (OLS on novel shares):", "",
       "| Variant | Novels | Author × language F(df) | p | Common difference, pp [95% CI] | p |", "|---|---:|---:|---:|---:|---:|"]
for r in pooled.itertuples():
    L_.append(f"| {r.variant} | {r.novels} | {r.interaction_F:.2f} ({r.df_num}, {r.df_den}) | {pv(r.interaction_p)} | "
              f"{r.common_diff_pp:.1f} [{r.ci_lo:.1f}, {r.ci_hi:.1f}] | {pv(r.common_p)} |")
L_ += ["", "## RQ2 (Table 5): odds ratio of the 2x2 transition table per novel", "",
       "| Language | Median OR, F / M authors | Welch t (log OR) | p | d | Novels with OR > 1 |", "|---|---:|---:|---:|---:|---:|"]
for r in rq2.itertuples():
    L_.append(f"| {r.language} | {r.median_OR_F_authors:.1f} / {r.median_OR_M_authors:.1f} | {r.welch_t:.2f} | {pv(r.p)} | "
              f"{r.cohen_d:.2f} | {r.novels_OR_above_1} / {r.novels} |")
open(f"{OUT}/familiar_stats_log.md", "w").write("\n".join(L_) + "\n")
print("\n".join(L_))
