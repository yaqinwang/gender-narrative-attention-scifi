"""
RQ1 across the three languages: one model on all 49 novels (added 2 Nov 2026, branch rq1-pooled).

Question: does the author-gender gap in female subjects differ between Chinese, English and French?
Read-only on the frozen data; writes only to OUTDIR (a new folder, never results/v6/).

Usage: python code/v6/rq1_pooled.py data/final/gendered_all_corrected_v6.zip results/v6/results.pkl OUTDIR

Models (same coding as rq2_analysis.prep: gender_final in F/M, F = female subject, Fa = female author):
  1. Mention-level logistic GEE, clustered by novel, Independence (primary, as in rq2_analysis.rq1)
     and Exchangeable (robustness):
       interaction model  F ~ Fa * C(language)   -> Wald test of Fa x language (2 df);
                                                   language-specific ORs (must equal the per-language models)
       common-effect model F ~ Fa + C(language)  -> common author-gender OR
  2. Novel level: female share (%) per novel, OLS with HC3 standard errors:
       share ~ author * language (Wald test of the interaction) and share ~ author + language (common difference, pp)
  Each set is run on all novels and on variant G (excluding f_mao), as in rq2_analysis.

Check: the language-specific ORs from the Independence/Exchangeable interaction models are compared with
rq1_after / rq1_after_exch in results/v6/results.pkl.
"""
import os
import pickle
import sys
import warnings
import zipfile

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

DATA, PKL, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
LANGS = ["chinese", "english", "french"]

with zipfile.ZipFile(DATA) as z:
    raw = pd.read_csv(z.open(z.namelist()[0]), low_memory=False,
                      usecols=["novel", "language", "author_gender", "gender_final"])

# same preparation as rq2_analysis.prep(raw, "gender_final"); row order kept as in the file
d = raw[raw.gender_final.isin(["F", "M"])].copy()
d["F"] = (d.gender_final == "F").astype(int)
d["Fa"] = (d.author_gender == "female").astype(int)
d["language"] = pd.Categorical(d.language, categories=LANGS)

COV = {"Independence": sm.cov_struct.Independence, "Exchangeable": sm.cov_struct.Exchangeable}
VARIANTS = {"All novels": lambda x: x, "G Excluding f_mao": lambda x: x[x.novel != "f_mao"]}

gee_rows, lang_rows, novel_rows = [], [], []
for vname, vf in VARIANTS.items():
    x = vf(d)
    for cname, cov in COV.items():
        full = smf.gee("F ~ Fa * C(language)", groups="novel", data=x,
                       family=sm.families.Binomial(), cov_struct=cov()).fit()
        wt = full.wald_test_terms(scalar=True).table.loc["Fa:C(language)"]
        common = smf.gee("F ~ Fa + C(language)", groups="novel", data=x,
                         family=sm.families.Binomial(), cov_struct=cov()).fit()
        ci = np.exp(common.conf_int().loc["Fa"])
        gee_rows.append(dict(variant=vname, working_correlation=cname, n_subjects=len(x), n_novels=x.novel.nunique(),
                             interaction_chi2=float(wt["statistic"]), interaction_df=int(wt["df_constraint"]),
                             interaction_p=float(wt["pvalue"]),
                             common_OR=float(np.exp(common.params["Fa"])), common_OR_lo=float(ci[0]),
                             common_OR_hi=float(ci[1]), common_p=float(common.pvalues["Fa"])))
        # language-specific author-gender ORs implied by the interaction model
        b, V = full.params, full.cov_params()
        for L in LANGS:
            names = ["Fa"] + ([] if L == LANGS[0] else [f"Fa:C(language)[T.{L}]"])
            est = b[names].sum()
            se = np.sqrt(V.loc[names, names].values.sum())
            z_ = est / se
            from scipy import stats
            lang_rows.append(dict(variant=vname, working_correlation=cname, language=L,
                                  OR=float(np.exp(est)), OR_lo=float(np.exp(est - 1.959964 * se)),
                                  OR_hi=float(np.exp(est + 1.959964 * se)), p=float(2 * stats.norm.sf(abs(z_)))))

    w = x.groupby(["language", "author_gender", "novel"], observed=True).F.mean().mul(100).rename("share").reset_index()
    full = smf.ols("share ~ C(author_gender, Treatment('male')) * language", w).fit(cov_type="HC3")
    term = [t for t in full.wald_test_terms(scalar=True).table.index if ":" in t][0]
    wt = full.wald_test_terms(scalar=True).table.loc[term]
    add = smf.ols("share ~ C(author_gender, Treatment('male')) + language", w).fit(cov_type="HC3")
    k = [t for t in add.params.index if t.startswith("C(author_gender")][0]
    lo, hi = add.conf_int().loc[k]
    novel_rows.append(dict(variant=vname, n_novels=len(w), interaction_stat=float(wt["statistic"]),
                           interaction_df=int(wt["df_constraint"]), interaction_p=float(wt["pvalue"]),
                           common_diff_pp=float(add.params[k]), diff_lo=float(lo), diff_hi=float(hi),
                           common_p=float(add.pvalues[k])))

gee = pd.DataFrame(gee_rows); lang = pd.DataFrame(lang_rows); nov = pd.DataFrame(novel_rows)
gee.to_csv(f"{OUT}/rq1_pooled_gee.csv", index=False)
lang.to_csv(f"{OUT}/rq1_pooled_language_or.csv", index=False)
nov.to_csv(f"{OUT}/rq1_pooled_novel_level.csv", index=False)

# ---------------------------------------------------------------- check against the analysis of record
res = pickle.load(open(PKL, "rb"))
chk = []
for cname, key in [("Independence", "rq1_after"), ("Exchangeable", "rq1_after_exch")]:
    ref = res[key].set_index("language")
    for L in LANGS:
        mine = lang[(lang.variant == "All novels") & (lang.working_correlation == cname) & (lang.language == L)].iloc[0]
        chk.append(dict(working_correlation=cname, language=L, OR_pooled_model=mine.OR,
                        OR_results_v6=ref.loc[L, "GEE_OR"], abs_diff=abs(mine.OR - ref.loc[L, "GEE_OR"])))
chk = pd.DataFrame(chk)
chk.to_csv(f"{OUT}/check_vs_results_v6.csv", index=False)

# ---------------------------------------------------------------- log
def p(v):
    return "< .001" if v < .001 else f"{v:.3f}".lstrip("0")

L = ["# RQ1 across languages: pooled model (v6 data)", "",
     f"Generated by `code/v6/rq1_pooled.py` from `{DATA}`; check against `{PKL}`. "
     f"statsmodels {statsmodels.__version__}, pandas {pd.__version__}, numpy {np.__version__}. "
     "Read-only on the frozen data; `results/v6/` is not modified.", "",
     "## Mention-level GEE (clustered by novel)", "",
     "| Variant | Working correlation | Novels | Author × language χ²(df) | p | Common OR [95% CI] | p |",
     "|---|---|---:|---:|---:|---:|---:|"]
for r in gee.itertuples():
    L.append(f"| {r.variant} | {r.working_correlation} | {r.n_novels} | {r.interaction_chi2:.2f} ({r.interaction_df}) | "
             f"{p(r.interaction_p)} | {r.common_OR:.2f} [{r.common_OR_lo:.2f}, {r.common_OR_hi:.2f}] | {p(r.common_p)} |")
L += ["", "## Novel level (female share %, OLS, HC3)", "",
      "| Variant | Novels | Author × language Wald χ²(df) | p | Common difference F − M authors, pp [95% CI] | p |",
      "|---|---:|---:|---:|---:|---:|"]
for r in nov.itertuples():
    L.append(f"| {r.variant} | {r.n_novels} | {r.interaction_stat:.2f} ({r.interaction_df}) | {p(r.interaction_p)} | "
             f"{r.common_diff_pp:.1f} [{r.diff_lo:.1f}, {r.diff_hi:.1f}] | {p(r.common_p)} |")
L += ["", "## Language-specific ORs from the interaction model", "",
      "| Variant | Working correlation | Language | OR [95% CI] | p |", "|---|---|---|---:|---:|"]
for r in lang.itertuples():
    L.append(f"| {r.variant} | {r.working_correlation} | {r.language} | {r.OR:.2f} [{r.OR_lo:.2f}, {r.OR_hi:.2f}] | {p(r.p)} |")
ind = chk[chk.working_correlation == "Independence"].abs_diff.max()
exc = chk[chk.working_correlation == "Exchangeable"].abs_diff.max()
L += ["", "## Check against results/v6 (per-language models)", "",
      f"- Independence: largest absolute difference in OR {ind:.1e} "
      f"({'reproduced' if ind < 1e-6 else 'NOT reproduced - see check_vs_results_v6.csv'}). Under Independence the "
      "pooled interaction model is the per-language models fitted jointly, so the ORs must be identical.",
      f"- Exchangeable: largest absolute difference in OR {exc:.1e}. A small difference is expected: the pooled "
      "model estimates one within-novel correlation for all three languages, the per-language models one each."]
open(f"{OUT}/rq1_pooled_log.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
