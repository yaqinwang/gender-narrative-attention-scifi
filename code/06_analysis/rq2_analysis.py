"""
Preliminary RQ1/RQ2 analysis on the corrected dataset, with before/after comparison.
Usage: python rq2_analysis.py gendered_all_corrected.csv gazetteer_v4.xlsx OUTDIR
"""
import sys, warnings, pickle
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf, statsmodels.api as sm
from openpyxl import load_workbook
warnings.filterwarnings("ignore")

DATA, WB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
LANGS = ["chinese", "english", "french"]
rng = np.random.default_rng(20261015)

raw = pd.read_csv(DATA, low_memory=False)
raw["in_dialogue"] = raw.dialogue_status.isin(["in_quote", "dash_dialogue_line"])

# non-human named characters (for a robustness variant)
wb = load_workbook(WB, data_only=True)
r = list(wb["Review_queue"].values); q = pd.DataFrame(r[1:], columns=r[0])
r = list(wb["Name_inventory"].values); inv = pd.DataFrame(r[1:], columns=r[0])
nonhuman = set(zip(q[q.ai_character_type.isin(["animal", "alien", "AI/robot", "other non-human"])].novel,
                   q[q.ai_character_type.isin(["animal", "alien", "AI/robot", "other non-human"])].name))
nonhuman |= set(zip(inv[inv.notes.astype(str).str.contains("non-human")].novel,
                    inv[inv.notes.astype(str).str.contains("non-human")].name))
raw["nonhuman_name"] = [(n, s) in nonhuman for n, s in zip(raw.novel, raw.subject_span)]
raw["nonhuman_name"] &= raw.gender_source == "name"

def prep(d, gcol):
    d = d[d[gcol].isin(["F", "M"])].copy()
    d["F"] = (d[gcol] == "F").astype(int)
    d["Fa"] = (d.author_gender == "female").astype(int)
    return d

# ----------------------------------------------------------------- RQ1
RQ1_MAIN = "mention-level (Independence working correlation)"
RQ1_EXCH = "Exchangeable working correlation (approximately equal weight per novel)"

def rq1(d, model=RQ1_MAIN):
    # primary: one row per subject mention, clustered by novel, Independence working correlation.
    # robustness: the earlier Exchangeable model, which comes close to weighting each novel equally.
    cov = sm.cov_struct.Independence if model == RQ1_MAIN else sm.cov_struct.Exchangeable
    rows = []
    for L in LANGS:
        x = d[d.language == L]
        m = smf.gee("F ~ Fa", groups="novel", data=x, family=sm.families.Binomial(),
                    cov_struct=cov()).fit()
        ci = np.exp(m.conf_int().loc["Fa"])
        w = x.groupby(["novel", "author_gender"]).F.mean().reset_index()
        a, b = w[w.author_gender == "female"].F * 100, w[w.author_gender == "male"].F * 100
        sd = np.sqrt((a.var() + b.var()) / 2)
        rows.append(dict(model=model, language=L, n_subjects=len(x),
                         female_share_F_authors=x[x.Fa == 1].F.mean(), female_share_M_authors=x[x.Fa == 0].F.mean(),
                         GEE_OR=np.exp(m.params["Fa"]), OR_lo=ci[0], OR_hi=ci[1], GEE_p=m.pvalues["Fa"],
                         work_mean_F_authors=a.mean(), work_mean_M_authors=b.mean(),
                         work_welch_p=stats.ttest_ind(a, b, equal_var=False).pvalue, cohen_d=(a.mean() - b.mean()) / sd))
    return pd.DataFrame(rows)

# ----------------------------------------------------------------- RQ2 building blocks
def seq(d, first_only=True):
    d = d.sort_values(["chapter_file", "sent_id", "token_id"])
    if first_only:
        d = d.drop_duplicates(["chapter_file", "sent_id"])
    s = d[["language", "novel", "author_gender", "Fa", "chapter_file", "sent_id", "F"]].copy()
    s["prevF"] = s.groupby("chapter_file").F.shift()
    s["gap"] = s.sent_id - s.groupby("chapter_file").sent_id.shift()
    return s

def episodes(s):
    out = []
    for (L, ag, nov, ch), g in s.groupby(["language", "author_gender", "novel", "chapter_file"], sort=False):
        f = g.F.values; p = f.mean(); i = 0
        while i < len(f):
            j = i
            while j + 1 < len(f) and f[j + 1] == f[i]:
                j += 1
            out.append((L, ag, nov, ch, "F" if f[i] else "M", j - i + 1, p, len(f)))
            i = j + 1
    return pd.DataFrame(out, columns=["language", "author_gender", "novel", "chapter_file", "g", "len", "p_ch", "n_ch"])

def stationary(e, x):
    return e / (e + x)

INERTIA = []  # one row per variant x inertia model x language
FIT_WARNINGS = []
INERTIA_FE = "within-novel (novel fixed effects, Independence)"
INERTIA_POOLED = "pooled across novels (Independence)"

def rq2(d, first_only=True, label=""):
    s = seq(d, first_only)
    t = s.dropna(subset=["prevF"]).copy()
    t["lgap"] = np.log(t.gap.clip(lower=1))
    e = episodes(s)
    rows, novel_rows = [], []
    for L in LANGS:
        tl = t[t.language == L]
        # inertia (within-novel stickiness): primary = novel fixed effects, Independence working correlation,
        # novel-clustered robust SEs. Fa is constant within a novel, so its main effect is absorbed by C(novel).
        # Robustness rows: the pooled model (Independence) and the original Exchangeable model.
        fits = {}
        for mod, form, cov in [(INERTIA_FE, "F ~ prevF + prevF:Fa + lgap + C(novel)", sm.cov_struct.Independence),
                               (INERTIA_POOLED, "F ~ prevF*Fa + lgap", sm.cov_struct.Independence),
                               (RQ1_EXCH, "F ~ prevF*Fa + lgap", sm.cov_struct.Exchangeable)]:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                fits[mod] = smf.gee(form, groups="novel", data=tl, family=sm.families.Binomial(), cov_struct=cov()).fit()
            for x in w:
                FIT_WARNINGS.append(dict(variant=label, model=mod, language=L, warning=f"{x.category.__name__}: {x.message}"))
            if mod == INERTIA_FE:  # novels whose outcome is constant: their fixed effect is not identified (separation)
                for nov, f in tl.groupby("novel").F:
                    if f.nunique() < 2:
                        FIT_WARNINGS.append(dict(variant=label, model=mod, language=L,
                                                 warning=f"separation: novel {nov} has only {'female' if f.iloc[0] else 'male'} subjects in the transitions (n = {len(f)})"))
        for mod, fm in fits.items():
            ci = np.exp(fm.conf_int().loc["prevF"])
            INERTIA.append(dict(variant=label, model=mod, language=L, inertia_OR=np.exp(fm.params["prevF"]),
                                inertia_OR_lo=ci[0], inertia_OR_hi=ci[1], inertia_p=fm.pvalues["prevF"],
                                inertia_x_author_OR=np.exp(fm.params["prevF:Fa"]), inertia_x_author_p=fm.pvalues["prevF:Fa"],
                                distance_decay_lgap_OR=np.exp(fm.params["lgap"]), distance_decay_lgap_p=fm.pvalues["lgap"]))
        m = fits[INERTIA_FE]
        g = tl.groupby(["author_gender", "prevF"]).F.mean()
        eF, xF, eM, xM = g["female", 0], 1 - g["female", 1], g["male", 0], 1 - g["male", 1]
        gap = stationary(eF, xF) - stationary(eM, xM)
        # per-novel entry/persistence for work-level tests
        pn = tl.groupby(["novel", "author_gender", "prevF"]).F.mean().unstack()
        pn.columns = ["entry", "persist"]; pn = pn.reset_index()
        # episode stats per novel
        el = e[e.language == L]
        ws = el[el.g == "F"].groupby(["novel", "author_gender"])["len"].apply(lambda x: (x == 1).mean()).reset_index(name="single_F")
        # base-rate adjusted clustering: observed mean run / expected under random order, within chapter
        ch = el[(el.p_ch > 0) & (el.p_ch < 1) & (el.n_ch >= 10)].copy()
        ch["ratio"] = np.where(ch.g == "F", ch["len"] * (1 - ch.p_ch), ch["len"] * ch.p_ch)
        chm = ch.groupby(["novel", "author_gender", "chapter_file", "g"]).agg(r=("ratio", "mean"), n=("n_ch", "first")).reset_index()
        nov = chm.groupby(["novel", "author_gender", "g"]).apply(lambda z: np.average(z.r, weights=z.n)).unstack().reset_index()
        nov.columns = ["novel", "author_gender", "clust_F", "clust_M"]
        nv = pn.merge(ws, on=["novel", "author_gender"], how="left").merge(nov, on=["novel", "author_gender"], how="left")
        nv["language"] = L; novel_rows.append(nv)
        A, B = nv[nv.author_gender == "female"], nv[nv.author_gender == "male"]
        for ag in ["female", "male"]:
            x = el[el.author_gender == ag]; xf, xm = x[x.g == "F"]["len"], x[x.g == "M"]["len"]
            nn = nv[nv.author_gender == ag].dropna(subset=["clust_F", "clust_M"])
            rows.append(dict(variant=label, language=L, author_gender=ag,
                n_transitions=int((tl.author_gender == ag).sum()),
                female_share=s[(s.language == L) & (s.author_gender == ag)].F.mean(),
                entry=g[ag, 0], persistence_F=g[ag, 1], persistence_M=1 - g[ag, 0],
                single_F=(xf == 1).mean(), single_M=(xm == 1).mean(),
                five_plus_F=(xf >= 5).mean(), five_plus_M=(xm >= 5).mean(),
                clust_F=nn.clust_F.mean(), clust_M=nn.clust_M.mean(),
                clust_paired_p=stats.wilcoxon(nn.clust_F, nn.clust_M).pvalue if len(nn) >= 5 else np.nan,
                inertia_OR=np.exp(m.params["prevF"]), inertia_x_author_OR=np.exp(m.params["prevF:Fa"]),
                inertia_x_author_p=m.pvalues["prevF:Fa"], distance_decay_lgap_OR=np.exp(m.params["lgap"]),
                gap_pp=gap * 100,
                entry_share=(stationary(eF, xM) - stationary(eM, xM)) / gap,
                persistence_share=(stationary(eM, xF) - stationary(eM, xM)) / gap,
                work_entry_p=stats.ttest_ind(A.entry, B.entry, equal_var=False, nan_policy="omit").pvalue,
                work_persist_p=stats.ttest_ind(A.persist, B.persist, equal_var=False, nan_policy="omit").pvalue,
                work_singleF_p=stats.ttest_ind(A.single_F, B.single_F, equal_var=False, nan_policy="omit").pvalue))
    nv = pd.concat(novel_rows)
    nv["log_clust_FM"] = np.log(nv.clust_F / nv.clust_M)
    z = nv.dropna(subset=["log_clust_FM"])
    pooled = dict(variant=label,
                  clust_all_paired_p=stats.wilcoxon(z.clust_F, z.clust_M).pvalue,
                  clust_author_contrast_p=stats.mannwhitneyu(z[z.author_gender == "female"].log_clust_FM,
                                                             z[z.author_gender == "male"].log_clust_FM).pvalue,
                  n_novels=len(z))
    return pd.DataFrame(rows), nv, pooled, e, s

def permutation(s, n_perm=500):
    out = []
    for (L, ag), g in s.groupby(["language", "author_gender"]):
        g = g.copy()
        def stay(gg):
            p = gg.groupby("chapter_file").F.shift(); m = p.notna()
            return gg.F[m][p[m] == 1].mean(), 1 - gg.F[m][p[m] == 0].mean()
        oF, oM = stay(g)
        nF, nM = [], []
        codes = g.chapter_file.values; Fv = g.F.values.copy()
        idx = pd.Series(np.arange(len(g))).groupby(codes).apply(lambda x: x.values)
        for _ in range(n_perm):
            perm = Fv.copy()
            for ix in idx:
                perm[ix] = rng.permutation(Fv[ix])
            g["F"] = perm; a, b = stay(g); nF.append(a); nM.append(b)
        nF, nM = np.array(nF), np.array(nM)
        out.append(dict(language=L, author_gender=ag, obs_persist_F=oF, null_persist_F=nF.mean(),
                        z_F=(oF - nF.mean()) / nF.std(), obs_persist_M=oM, null_persist_M=nM.mean(),
                        z_M=(oM - nM.mean()) / nM.std()))
    return pd.DataFrame(out)

# ----------------------------------------------------------------- run
before = prep(raw, "gender_orig")
after = prep(raw, "gender_final")

res = {}
res["rq1_before"], res["rq1_after"] = rq1(before), rq1(after)
res["rq1_before_exch"], res["rq1_after_exch"] = rq1(before, RQ1_EXCH), rq1(after, RQ1_EXCH)
no_mao = after[after.novel != "f_mao"]
res["rq1_robustness"] = pd.concat([rq1(after).assign(variant="AFTER validation (baseline)"),
                                   rq1(after, RQ1_EXCH).assign(variant="AFTER validation (baseline)"),
                                   rq1(no_mao).assign(variant="G Excluding f_mao"),
                                   rq1(no_mao, RQ1_EXCH).assign(variant="G Excluding f_mao")], ignore_index=True)
rb, nvb, pb, eb, sb = rq2(before, label="BEFORE validation (baseline)")
ra, nva, pa, ea, sa = rq2(after, label="AFTER validation (baseline)")
res["rq2_before"], res["rq2_after"] = rb, ra
res["novel_after"] = nva
res["episodes_after"] = ea
res["pooled"] = pd.DataFrame([pb, pa])
print("permutation...", file=sys.stderr)
res["perm_after"] = permutation(sa)

variants = [
    ("B Excluding Ancillary Justice", after[after.novel != "f_ancillary"], True),
    ("C Pronoun subjects only", after[after.gender_source == "pronoun"], True),
    ("D Excluding subjects in dialogue", after[~after.in_dialogue], True),
    ("E All gendered subjects per sentence", after, False),
    ("F Excluding non-human named characters", after[~after.nonhuman_name], True),
    ("G Excluding f_mao", no_mao, True),
]
rob = [ra]; pooled = [pa]
for lab, d, fo in variants:
    print(lab, file=sys.stderr)
    r_, _, p_, _, _ = rq2(d, fo, lab)
    rob.append(r_); pooled.append(p_)
res["robustness"] = pd.concat(rob, ignore_index=True)
res["robustness_pooled"] = pd.DataFrame(pooled)
res["inertia"] = pd.DataFrame(INERTIA)
res["inertia_fit_warnings"] = pd.DataFrame(FIT_WARNINGS, columns=["variant", "model", "language", "warning"])
pickle.dump(res, open(f"{OUT}/results.pkl", "wb"))

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
for k in ["rq1_before", "rq1_after", "rq1_before_exch", "rq1_after_exch", "rq1_robustness"]:
    print("\n==", k); print(res[k].round(4).to_string())
cols = ["language", "author_gender", "female_share", "entry", "persistence_F", "persistence_M", "single_F", "single_M",
        "five_plus_F", "five_plus_M", "clust_F", "clust_M", "clust_paired_p", "inertia_OR", "inertia_x_author_p", "gap_pp",
        "entry_share", "persistence_share", "work_entry_p", "work_persist_p", "work_singleF_p"]
for k in ["rq2_before", "rq2_after"]:
    print("\n==", k); print(res[k][cols].round(3).to_string())
print("\n== pooled"); print(res["pooled"].to_string())
print("\n== permutation"); print(res["perm_after"].round(3).to_string())
print("\n== robustness"); print(res["robustness"][["variant"] + cols].round(3).to_string())
print(res["robustness_pooled"].to_string())
print("\n== inertia"); print(res["inertia"].round(4).to_string())
print("\n== inertia fit warnings"); print(res["inertia_fit_warnings"].to_string())
