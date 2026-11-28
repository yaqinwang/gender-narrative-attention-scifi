"""Supplementary tables S1-S6 of the DSH paper as one workbook (data v6). Added 19 Nov 2026, branch submission.
Same as code/v6/build_supplement_r3.py (unchanged), plus Table S6, the corpus (formerly Appendix A of the manuscript):
one row per work with author, title, award, word tokens, chapters analysed and gendered subjects. Author, title,
award and word tokens are read from data/metadata/novels_v6.csv (word tokens were counted from the source texts,
which cannot be released; see code/submission/README.md); chapters and gendered subjects are recomputed here from the
frozen data, and the script stops if they differ from the metadata file. Output: DSH_supplementary_tables_v6_r4.xlsx.
Usage (from the repo root):
    python code/v6/build_supplement_r4.py data/final/gendered_all_corrected_v6.zip results/paper_v6/supplementary

Docstring of build_supplement_r3.py:
Supplementary tables S1-S5 of the DSH paper as one workbook (data v6). Added 8 Nov 2026, branch supp-r3.

Same as code/v6/build_supplement_r2.py (unchanged), except: (1) old S1 and S2 (RQ1 by language; across languages) are
one table, S1 (parts A and B); (2) the decomposition of the gap (old S3.B) is dropped, as the main text no longer
reports it; (3) the persistence baseline (old S3.C) is read from the single 1,000-shuffle run shared with the episode
measure (results/v6_single_shuffle/persistence_vs_random.csv) instead of the 500-shuffle run; (4) old S3-S6 become
S2-S5. Output: DSH_supplementary_tables_v6_r4.xlsx.

Earlier docstring (r2):
Supplementary tables S1-S6 of the DSH paper as one workbook (data v6). Added 6 Nov 2026, branch supp-no-variants.

Same as code/v6/build_supplement.py (branch supplementary-v6), except that the robustness variants B-G (old S5)
are dropped, because the main text no longer reports them; old S6 and S7 become S5 and S6. The exclusions of
Ancillary Justice and f_mao for RQ1 stay in S1 and S2. Output: DSH_supplementary_tables_v6_r2.xlsx.

Usage (from the repo root):
    python code/v6/build_supplement_r3.py data/final/gendered_all_corrected_v6.zip results/paper_v6/supplementary

Reads (never writes): the frozen data; results/v6/ (results.pkl, episode_summary.csv,
episode_novels.csv); results/v6_rq1_pooled/; results/v6_familiar/. Computes only what is not yet in those folders:
the mention-level GEE excluding Ancillary Justice (RQ1, per language and pooled), with the specification of
code/06_analysis/rq2_analysis.py, and novel-level Welch tests of entry and persistence.
Every value in the workbook is script output, not a formula.
"""
import hashlib
import os
import pickle
import sys
import warnings
import zipfile

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy import stats

warnings.filterwarnings("ignore")
DATA, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
LANGS = ["chinese", "english", "french"]
LN = {"chinese": "Chinese", "english": "English", "french": "French"}
R6, RP, RF = "results/v6", "results/v6_rq1_pooled", "results/v6_familiar"

with zipfile.ZipFile(DATA) as z:
    raw_bytes = z.read(z.namelist()[0])
sha = hashlib.sha256(raw_bytes).hexdigest()
raw = pd.read_csv(pd.io.common.BytesIO(raw_bytes), low_memory=False,
                  usecols=["novel", "language", "author_gender", "gender_final"])
d = raw[raw.gender_final.isin(["F", "M"])].copy()
d["F"] = (d.gender_final == "F").astype(int)
d["Fa"] = (d.author_gender == "female").astype(int)
res = pickle.load(open(f"{R6}/results.pkl", "rb"))
COV = {"Independence": sm.cov_struct.Independence, "Exchangeable": sm.cov_struct.Exchangeable}


def welch(a, b):
    t = stats.ttest_ind(a, b, equal_var=False)
    sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return t.statistic, t.pvalue, (a.mean() - b.mean()) / sp


def gee_lang(x, cov):
    m = smf.gee("F ~ Fa", groups="novel", data=x, family=sm.families.Binomial(), cov_struct=cov()).fit()
    ci = np.exp(m.conf_int().loc["Fa"])
    return np.exp(m.params["Fa"]), ci[0], ci[1], m.pvalues["Fa"]


# ================================================================ S1: RQ1 by language
VAR = {"All novels": [], "Excluding f_mao (猫)": ["f_mao"], "Excluding Ancillary Justice": ["f_ancillary"]}
s1 = []
for vname, excl in VAR.items():
    x0 = d[~d.novel.isin(excl)]
    for L in LANGS:
        x = x0[x0.language == L]
        w = x.groupby(["novel", "author_gender"]).F.mean().mul(100).reset_index()
        a, b = w[w.author_gender == "female"].F, w[w.author_gender == "male"].F
        t, p, dd = welch(a, b)
        row = dict(Variant=vname, Language=LN[L], **{"Novels F / M authors": f"{len(a)} / {len(b)}",
                   "Novel mean F authors (%)": a.mean(), "Novel mean M authors (%)": b.mean(),
                   "Welch t": t, "Welch p": p, "Cohen d": dd})
        for cname, cov in COV.items():
            if not excl or (excl == ["f_mao"] and L == "chinese") or (excl == ["f_ancillary"] and L == "english"):
                orv, lo, hi, pg = gee_lang(x, cov)
            else:                       # exclusion does not touch this language: same fit as all novels
                prev = [r for r in s1 if r["Variant"] == "All novels" and r["Language"] == LN[L]][0]
                orv, lo, hi, pg = (prev[f"GEE {cname} OR"], prev[f"GEE {cname} CI low"],
                                   prev[f"GEE {cname} CI high"], prev[f"GEE {cname} p"])
            row.update({f"GEE {cname} OR": orv, f"GEE {cname} CI low": lo, f"GEE {cname} CI high": hi, f"GEE {cname} p": pg})
        s1.append(row)
s1 = pd.DataFrame(s1)
# checks against the analysis of record
ref = res["rq1_after"].set_index("language"); refx = res["rq1_after_exch"].set_index("language")
for L in LANGS:
    r = s1[(s1.Variant == "All novels") & (s1.Language == LN[L])].iloc[0]
    assert abs(r["GEE Independence OR"] - ref.loc[L, "GEE_OR"]) < 1e-6 and abs(r["GEE Exchangeable OR"] - refx.loc[L, "GEE_OR"]) < 1e-6
g = res["rq1_robustness"]; g = g[(g.variant == "G Excluding f_mao") & g.model.str.startswith("mention")].set_index("language")
assert abs(s1[(s1.Variant.str.startswith("Excluding f_mao")) & (s1.Language == "Chinese")]["GEE Independence OR"].iloc[0] - g.loc["chinese", "GEE_OR"]) < 1e-6

# ================================================================ S2: RQ1 across languages
nov = pd.read_csv(f"{RF}/rq1_pooled_novel_level.csv")
gee = pd.read_csv(f"{RP}/rq1_pooled_gee.csv")
s2 = []
for r in nov.itertuples():
    s2.append({"Variant": r.variant.replace("f_ancillary", "Ancillary Justice").replace("f_mao", "f_mao (猫)"),
               "Model": "Novel level: OLS on novel shares (main text)", "Novels": r.novels,
               "Interaction test": f"F({r.df_num}, {r.df_den}) = {r.interaction_F:.2f}", "Interaction p": r.interaction_p,
               "Common effect": "difference, pp", "Estimate": r.common_diff_pp, "CI low": r.ci_lo, "CI high": r.ci_hi, "p": r.common_p})
for r in gee.itertuples():
    s2.append({"Variant": r.variant.replace("G Excluding f_mao", "Excluding f_mao (猫)"),
               "Model": f"Mention level: GEE, {r.working_correlation}", "Novels": r.n_novels,
               "Interaction test": f"Wald χ²({r.interaction_df}) = {r.interaction_chi2:.2f}", "Interaction p": r.interaction_p,
               "Common effect": "odds ratio", "Estimate": r.common_OR, "CI low": r.common_OR_lo, "CI high": r.common_OR_hi, "p": r.common_p})
x = d[d.novel != "f_ancillary"].copy(); x["language"] = pd.Categorical(x.language, categories=LANGS)
for cname, cov in COV.items():
    full = smf.gee("F ~ Fa * C(language)", groups="novel", data=x, family=sm.families.Binomial(), cov_struct=cov()).fit()
    wt = full.wald_test_terms(scalar=True).table.loc["Fa:C(language)"]
    com = smf.gee("F ~ Fa + C(language)", groups="novel", data=x, family=sm.families.Binomial(), cov_struct=cov()).fit()
    ci = np.exp(com.conf_int().loc["Fa"])
    s2.append({"Variant": "Excluding Ancillary Justice", "Model": f"Mention level: GEE, {cname}", "Novels": x.novel.nunique(),
               "Interaction test": f"Wald χ²({int(wt['df_constraint'])}) = {wt['statistic']:.2f}", "Interaction p": wt["pvalue"],
               "Common effect": "odds ratio", "Estimate": np.exp(com.params["Fa"]), "CI low": ci[0], "CI high": ci[1], "p": com.pvalues["Fa"]})
s2 = pd.DataFrame(s2)
s2["_m"] = s2.Model.map(lambda m: 0 if m.startswith("Novel") else (1 if "Independence" in m else 2))
s2["_v"] = s2.Variant.map({"All novels": 0, "Excluding f_mao (猫)": 1, "Excluding Ancillary Justice": 2})
s2 = s2.sort_values(["_m", "_v"]).drop(columns=["_m", "_v"])

# ================================================================ S3: RQ2
na = res["novel_after"]
s3a = []
for L in LANGS:
    x = na[na.language == L]
    row = {"Language": LN[L]}
    for m, lab in [("entry", "Entry"), ("persist", "Persistence")]:
        a = x[x.author_gender == "female"][m].dropna() * 100; b = x[x.author_gender == "male"][m].dropna() * 100
        t, p, dd = welch(a, b)
        row.update({f"{lab}: mean F authors (%)": a.mean(), f"{lab}: mean M authors (%)": b.mean(),
                    f"{lab}: Welch t": t, f"{lab}: p": p, f"{lab}: d": dd})
    s3a.append(row)
s3a = pd.DataFrame(s3a)
for r in s3a.itertuples():            # check against the analysis of record
    rr = res["rq2_after"].query("language == @r.Language.lower()").iloc[0]
    assert abs(r[5] - rr.work_entry_p) < 1e-9 and abs(r[10] - rr.work_persist_p) < 1e-9
rq2 = res["rq2_after"].drop_duplicates("language").set_index("language")
s3b = pd.DataFrame([{"Language": LN[L], "Long-run gap (pp)": rq2.loc[L, "gap_pp"],
                     "Share of gap accounted for by entry": rq2.loc[L, "entry_share"],
                     "Share of gap accounted for by persistence": rq2.loc[L, "persistence_share"]} for L in LANGS])
pa = pd.read_csv("results/v6_single_shuffle/persistence_vs_random.csv")   # single shared 1,000-shuffle run
s3c = pd.DataFrame([{"Language": LN[r.language], "Authors": r.author_gender, "Persistence F observed": r.obs_persist_F,
                     "Persistence F random": r.null_persist_F, "z (F)": r.z_F, "Persistence M observed": r.obs_persist_M,
                     "Persistence M random": r.null_persist_M, "z (M)": r.z_M} for r in pa.itertuples()])
inr = res["inertia"]; inr = inr[inr.variant == "AFTER validation (baseline)"]
s3d = pd.DataFrame([{"Language": LN[r.language], "Model": r.model, "Inertia OR": r.inertia_OR, "CI low": r.inertia_OR_lo,
                     "CI high": r.inertia_OR_hi, "p": r.inertia_p, "× female author OR": r.inertia_x_author_OR,
                     "× female author p": r.inertia_x_author_p, "Distance OR (log gap)": r.distance_decay_lgap_OR,
                     "Distance p": r.distance_decay_lgap_p} for r in inr.itertuples()])
orr = pd.read_csv(f"{RF}/rq2_or_table.csv")
s3e = orr.rename(columns={"language": "Language", "median_OR_F_authors": "Median OR F authors", "median_OR_M_authors": "Median OR M authors",
                          "welch_t": "Welch t", "p": "p", "cohen_d": "Cohen d", "novels": "Novels", "novels_OR_above_1": "Novels with OR > 1"})
s3e["Language"] = s3e.Language.str.replace("chinese", "Chinese").str.replace("english", "English").str.replace("french", "French")

# ================================================================ S4: episodes, both genders, all measures
MEAS = {"mentions_single": "Subjects in 1-sentence episodes", "mentions_2plus": "Subjects in 2+ episodes",
        "mentions_5plus": "Subjects in 5+ episodes", "episodes_single": "Episodes of 1 sentence (share of episodes)",
        "episodes_5plus": "Episodes of 5+ sentences (share of episodes)"}
es = pd.read_csv(f"{R6}/episode_summary.csv")
s4 = pd.DataFrame([{"Measure": MEAS[r.measure], "Language": LN[r.language], "Authors": r.author_gender, "Subjects": r.gender,
                    "Novels": r.n, "Observed (mean over novels)": r.observed, "Random order (mean)": r.expected,
                    "Wilcoxon p": r.wilcoxon_p, "Novels above random": r.above, "Novels below random": r.below}
                   for r in es.itertuples()])

# ================================================================ S5 (old S6): precision of gender coding (Methods 2.4)
s6 = pd.DataFrame([
    {"Language": "Chinese", "Sample": "v5 sample for the 14 unchanged novels + 36 tokens re-drawn from the 3 re-split novels",
     "Tokens judged": 192, "Correct, original coding": 183, "Original (%)": 95.3, "95% CI": "91.3–97.8",
     "Tokens coded F/M after validation": 187, "Correct, final coding": 187, "Final (%)": 100.0, "95% CI (final)": "98.1–100.0"},
    {"Language": "English", "Sample": "v5 sample (not re-drawn for v6)", "Tokens judged": 182, "Correct, original coding": 171,
     "Original (%)": 94.0, "95% CI": "89.4–96.9", "Tokens coded F/M after validation": 175, "Correct, final coding": 175,
     "Final (%)": 100.0, "95% CI (final)": "97.9–100.0"},
    {"Language": "French", "Sample": "v5 sample (not re-drawn for v6)", "Tokens judged": 200, "Correct, original coding": 193,
     "Original (%)": 96.5, "95% CI": "92.9–98.6", "Tokens coded F/M after validation": 200, "Correct, final coding": 200,
     "Final (%)": 100.0, "95% CI (final)": "98.2–100.0"}])

# ================================================================ S6 (old S7): per-novel values
share = d.groupby(["language", "author_gender", "novel"]).F.agg(n="size", share="mean").reset_index()
tab = pd.read_csv(f"{RF}/rq2_novel_2x2.csv")[["novel", "FF", "FM", "MF", "MM", "OR"]]
en = pd.read_csv(f"{R6}/episode_novels.csv")
ep = {}
for G in "FM":
    e = en[en.gender == G].set_index("novel")
    ep[G] = e[["mentions_single", "mentions_single_expected", "mentions_5plus", "mentions_5plus_expected"]].add_prefix(f"{G}_")
s7 = (share.merge(na[["novel", "entry", "persist"]], on="novel", how="left").merge(tab, on="novel", how="left")
      .merge(ep["F"], left_on="novel", right_index=True, how="left").merge(ep["M"], left_on="novel", right_index=True, how="left"))
s7 = s7.rename(columns={"language": "Language", "author_gender": "Authors", "novel": "Novel ID (titles: Appendix A)",
                        "n": "Gendered subjects", "share": "Female share", "entry": "Entry", "persist": "Persistence",
                        "FF": "F→F", "FM": "F→M", "MF": "M→F", "MM": "M→M", "OR": "Inertia OR (2×2, +0.5)",
                        "F_mentions_single": "F in 1-sentence episodes", "F_mentions_single_expected": "F in 1-sentence, random",
                        "F_mentions_5plus": "F in 5+ episodes", "F_mentions_5plus_expected": "F in 5+, random",
                        "M_mentions_single": "M in 1-sentence episodes", "M_mentions_single_expected": "M in 1-sentence, random",
                        "M_mentions_5plus": "M in 5+ episodes", "M_mentions_5plus_expected": "M in 5+, random"})
s7["Language"] = s7.Language.map(LN)

# ================================================================ write the workbook
HEAD = PatternFill("solid", fgColor="3B4A6B")
F_T, F_H, F_B, F_N = (Font(name="Arial", size=12, bold=True), Font(name="Arial", size=10, bold=True, color="FFFFFF"),
                      Font(name="Arial", size=10), Font(name="Arial", size=9, italic=True, color="555555"))
PCOLS = ("p", "Welch p", "Interaction p", "× female author p", "Distance p", "Wilcoxon p", "Entry: p", "Persistence: p")
SHARE_COLS = ("Female share", "Entry", "Persistence", "Observed", "Random order", "Observed (mean over novels)", "Random order (mean)",
              "Persistence F observed", "Persistence F random", "Persistence M observed", "Persistence M random",
              "Share of gap accounted for by entry", "Share of gap accounted for by persistence")


def fmt(col):
    if col in PCOLS or col.endswith(" p"):
        return "0.000"
    if col in SHARE_COLS or col.startswith(("F in", "M in")):
        return "0.0%"
    if col in ("Gendered subjects", "Novels", "F→F", "F→M", "M→F", "M→M", "Novels above", "Novels below",
               "Novels above random", "Novels below random", "Tokens judged", "Correct, original coding",
               "Tokens coded F/M after validation", "Correct, final coding", "Novels with OR > 1"):
        return "#,##0"
    return "0.00"


def block(ws, r0, title, df, note=None):
    ws.cell(r0, 1, title).font = Font(name="Arial", size=10, bold=True)
    r0 += 1
    for j, c in enumerate(df.columns, 1):
        cell = ws.cell(r0, j, c); cell.font = F_H; cell.fill = HEAD
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for i, row in enumerate(df.itertuples(index=False), r0 + 1):
        for j, (c, v) in enumerate(zip(df.columns, row), 1):
            if isinstance(v, float) and np.isnan(v):
                v = None
            cell = ws.cell(i, j, v.item() if hasattr(v, "item") else v); cell.font = F_B
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                cell.number_format = fmt(c)
    r = r0 + len(df) + 1
    if note:
        ws.cell(r, 1, note).font = F_N; r += 1
    return r + 1


def sheet(wb, name, title, blocks, widths=None):
    ws = wb.create_sheet(name)
    ws.cell(1, 1, title).font = F_T
    r = 3
    for b in blocks:
        r = block(ws, r, *b)
    ncol = max(len(b[1].columns) for b in blocks)
    for j in range(1, ncol + 1):
        ws.column_dimensions[get_column_letter(j)].width = (widths or {}).get(j, 16)
    ws.freeze_panes = "A3"
    return ws


wb = Workbook(); ws = wb.active; ws.title = "README"
readme = [
    ("Supplementary material: Whom the narrative turns to (DSH)", F_T),
    ("", F_B),
    (f"Data: {DATA} (CSV sha256 {sha}).", F_B),
    ("Built by code/v6/build_supplement_r4.py (branch submission). All values are script output, not formulas.", F_B),
    ("Main text uses novels as units (Welch's t, Cohen's d, OLS with interaction, 2×2 transition odds ratios); the mention-level models "
     "(logistic GEE clustered by novel; novel fixed effects for inertia) are robustness checks here.", F_B),
    ("", F_B),
    ("S1  RQ1: author-gender gap by language (A) and across languages (B); novel-level tests and mention-level GEE; "
     "all novels, excluding 猫 (f_mao), excluding Ancillary Justice", F_B),
    ("S2  RQ2: novel-level entry and persistence; persistence vs random order; mention-level inertia models; 2×2 inertia sensitivity", F_B),
    ("S3  RQ3: episodes against random order, female and male subjects, all measures", F_B),
    ("S4  Precision of the gender coding (Methods 2.4)", F_B),
    ("S5  Per-novel values (novel IDs; titles and authors in Table S6)", F_B),
    ("S6  The corpus: author, title, award, word tokens, chapters analysed and gendered subjects for each of the 49 works", F_B),
    ("", F_B),
    ("Sources: results/v6 (analysis of record), results/v6_rq1_pooled, results/v6_familiar, results/v6_single_shuffle (persistence baseline); computed here: GEE excluding Ancillary Justice, "
     "novel-level Welch tests of entry and persistence (checked against results/v6).", F_N),
]
for i, (t, f_) in enumerate(readme, 1):
    ws.cell(i, 1, t).font = f_
ws.column_dimensions["A"].width = 140

sheet(wb, "S1", "Table S1. Author-gender gap in female subjects (RQ1)", [
    ("A. By language: novel-level tests (main text: All novels) and mention-level GEE (OR for female authorship, clustered by novel)", s1,
     "Independence: every subject weighted equally; Exchangeable: novels weighted approximately equally. "
     "An exclusion that does not touch a language repeats the all-novels fit."),
    ("B. Across the three languages: author gender × language interaction and common author-gender effect, 49 novels", s2,
     "Novel level: share ~ author × language vs share ~ author + language (F test). Mention level: logistic GEE clustered by novel (Wald test).")],
    {1: 30, 2: 44, 4: 22})
sheet(wb, "S2", "Table S2. Entry and persistence (RQ2): supplementary results", [
    ("A. Novel-level comparison of entry and persistence between author groups", s3a,
     "Means over novels; 未亡日 (f_weiwang) has no transition from a female subject and no persistence value."),
    ("B. Persistence observed and under random order (1,000 within-chapter shuffles, the same as for episodes; main text, Table 4)", s3c,
     "z = (observed − random mean) / SD of the shuffles."),
    ("C. Mention-level inertia models (logistic GEE clustered by novel)", s3d,
     "Within-novel = novel fixed effects (primary mention-level model); pooled and exchangeable as further checks. "
     "Distance = log of sentences since the previous gendered subject."),
    ("D. Inertia from 2×2 tables (main text, Table 5), with a sensitivity check", s3e,
     "Rows marked 'excl.' drop novels with no transition from a female subject, whose OR rests on the 0.5 correction alone.")],
    {1: 26, 2: 30})
sheet(wb, "S3", "Table S3. Episodes against random order, female and male subjects (RQ3)", [
    ("Means over novels; random = mean of 1,000 within-chapter shuffles; Wilcoxon signed-rank test, novels as units", s4,
     "Novels above / below = novels outside the central 95% of their own shuffles.")], {1: 40})
sheet(wb, "S4", "Table S4. Precision of the gender coding of names (hand-annotated random samples)", [
    ("Share of sampled name tokens coded with the correct gender, before and after validation", s6,
     "Source: results/v6/v5_vs_v6.md, section 2 (Chinese v6 sample in data/v6_work/precision/). Exact binomial 95% CIs. "
     "Open: 13 English sample tokens could not be matched to v6 keys (12 in Blackout after re-splitting, 1 Paladin duplicate).")],
    {2: 60})
sheet(wb, "S5", "Table S5. Per-novel values", [("One row per novel", s7, "Titles and authors: Table S6.")], {3: 22})

# ---------------------------------------------------------------- S6: the corpus (formerly Appendix A)
meta = pd.read_csv("data/metadata/novels_v6.csv")
with zipfile.ZipFile(DATA) as z6:
    d6 = pd.read_csv(z6.open(z6.namelist()[0]), low_memory=False, usecols=["novel", "chapter_file", "gender_final"])
g6 = d6[d6.gender_final.isin(["F", "M"])].groupby("novel").agg(chapters=("chapter_file", "nunique"),
                                                               subjects=("gender_final", "size"))
chk = meta.set_index("novel").join(g6, how="outer")
assert len(chk) == 49 and chk.notna().all().all(), "novel ids differ between metadata and data"
assert (chk.chapters == chk.chapters_analysed).all() and (chk.subjects == chk.gendered_subjects).all(), "counts differ"
order = {"chinese": 0, "english": 1, "french": 2}
s6 = meta.assign(o=meta.language.map(order), a=meta.author_gender.map({"female": 0, "male": 1}))\
    .sort_values(["o", "a", "title"]).drop(columns=["o", "a"])
s6 = s6.rename(columns={"novel": "Novel ID", "language": "Language", "author_gender": "Author gender", "author": "Author",
                        "title": "Title", "award": "Award", "word_tokens": "Word tokens",
                        "chapters_analysed": "Chapters analysed", "gendered_subjects": "Gendered subjects"})
s6["Language"] = s6["Language"].str.capitalize()
sheet(wb, "S6", "Table S6. The corpus", [("All 49 works (novels, novellas and two story collections)", s6,
      "Word tokens exclude punctuation; Chinese counts follow the word segmentation of the source texts (jieba). "
      "Chapters analysed are chapters with at least one gendered subject; gendered subjects are mentions coded F or M "
      "after validation. Chinese names are family name first; English glosses of Chinese titles are ours where no "
      "English edition exists. Hugo and Rosny-Aîné years are ceremony years; Galaxy Award years are the award year "
      "(年度) as listed in the source.")], {1: 20, 4: 26, 5: 44, 6: 40})

path = f"{OUT}/DSH_supplementary_tables_v6_r4.xlsx"
wb.save(path)
print("written", path)
print(s1[["Variant", "Language", "Welch p", "Cohen d", "GEE Independence OR", "GEE Independence p"]].round(3).to_string())
print(s2[["Variant", "Model", "Interaction p", "Estimate", "p"]].round(3).to_string())
