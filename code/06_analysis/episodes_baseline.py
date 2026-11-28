"""
RQ3 (results v5_r2): episode measures against a random-order baseline, and the enclave (clustering) measure
with its random-order baseline. New module; it does not change any existing analysis function.

Definitions (TASK_episode_mentions.md, TASK_enclave_check.md):
  sequence  gender_final in {F, M}, sorted by chapter_file, sent_id, token_id; first gendered subject per sentence
            (all gendered subjects for variant E, as in rq2_analysis.py).
  runs      maximal runs of one gender within a chapter (never across chapters).
  episode measures, per novel and gender g, all chapters:
    mentions_single / mentions_2plus / mentions_5plus = share of g's sentences in runs of length 1 / >= 2 / >= 5;
    episodes_single / episodes_5plus = share of g's runs of length 1 / >= 5.
  enclave measure, per novel: chapters with n >= 10 and 0 < p < 1; clust_F = mean female run length x (1 - p),
    clust_M = mean male run length x p; both averaged over chapters weighted by n; observed = log(clust_F / clust_M).
  null      gendered subjects shuffled within each chapter, n_perm times, one generator (seed 20261023) used
            novel by novel in (language, novel) order. Each of the two measures uses its own generator.
"""
import numpy as np
import pandas as pd
from scipy import stats

SEED, N_PERM = 20261023, 1000
LANGS = ["chinese", "english", "french"]
MEASURES = ["mentions_single", "mentions_2plus", "mentions_5plus", "episodes_single", "episodes_5plus"]
VARIANTS = ["B Excluding Ancillary Justice", "C Pronoun subjects only", "D Excluding subjects in dialogue",
            "E All gendered subjects per sentence", "F Excluding non-human named characters", "G Excluding f_mao"]


# ----------------------------------------------------------------- data
def add_flags(raw, wb):
    """The two row flags rq2_analysis.py uses for variants D and F, built the same way."""
    raw = raw.copy()
    raw["in_dialogue"] = raw.dialogue_status.isin(["in_quote", "dash_dialogue_line"])
    r = list(wb["Review_queue"].values); q = pd.DataFrame(r[1:], columns=r[0])
    r = list(wb["Name_inventory"].values); inv = pd.DataFrame(r[1:], columns=r[0])
    nh = q[q.ai_character_type.isin(["animal", "alien", "AI/robot", "other non-human"])]
    nonhuman = set(zip(nh.novel, nh.name))
    ni = inv[inv.notes.astype(str).str.contains("non-human")]
    nonhuman |= set(zip(ni.novel, ni.name))
    raw["nonhuman_name"] = [(n, s) in nonhuman for n, s in zip(raw.novel, raw.subject_span)]
    raw["nonhuman_name"] &= raw.gender_source == "name"
    return raw


def variant_rows(after, variant):
    """Rows and first_only flag of a robustness variant, as defined in rq2_analysis.py."""
    if variant is None or variant.startswith("AFTER"):
        return after, True
    return {"B Excluding Ancillary Justice": (after[after.novel != "f_ancillary"], True),
            "C Pronoun subjects only": (after[after.gender_source == "pronoun"], True),
            "D Excluding subjects in dialogue": (after[~after.in_dialogue], True),
            "E All gendered subjects per sentence": (after, False),
            "F Excluding non-human named characters": (after[~after.nonhuman_name], True),
            "G Excluding f_mao": (after[after.novel != "f_mao"], True)}[variant]


def sequence(d, first_only=True):
    d = d[d.gender_final.isin(["F", "M"])].sort_values(["chapter_file", "sent_id", "token_id"])
    if first_only:
        d = d.drop_duplicates(["chapter_file", "sent_id"])
    d = d.copy()
    d["F"] = (d.gender_final == "F").astype(np.int8)
    return d


def _runs(f, c):
    start = np.ones(len(f), bool)
    start[1:] = (f[1:] != f[:-1]) | (c[1:] != c[:-1])
    idx = np.flatnonzero(start)
    return f[idx], np.diff(np.append(idx, len(f))), c[idx]


# ----------------------------------------------------------------- episode measures
def _episode_measures(f, c):
    g, ln, _ = _runs(f, c)
    out = {}
    for code, G in ((1, "F"), (0, "M")):
        l = ln[g == code]; tot = l.sum()
        if tot == 0:
            out[G] = {m: np.nan for m in MEASURES}
            continue
        out[G] = dict(mentions_single=l[l == 1].sum() / tot, mentions_2plus=l[l >= 2].sum() / tot,
                      mentions_5plus=l[l >= 5].sum() / tot, episodes_single=(l == 1).mean(), episodes_5plus=(l >= 5).mean())
    return out


def episode_novels(s, n_perm=N_PERM, seed=SEED, measures=MEASURES):
    """One row per novel x gender: observed, expected (null mean) and null 95% interval for every measure."""
    rng = np.random.default_rng(seed)
    rows = []
    for (L, nov), d in s.groupby(["language", "novel"], sort=True):
        c = pd.factorize(d.chapter_file)[0]; f = d.F.values
        obs = _episode_measures(f, c)
        null = {G: {m: np.empty(n_perm) for m in measures} for G in "FM"}
        for i in range(n_perm):
            x = _episode_measures(f[np.lexsort((rng.random(len(f)), c))], c)
            for G in "FM":
                for m in measures:
                    null[G][m][i] = x[G][m]
        for G in "FM":
            r = dict(language=L, novel=nov, author_gender=d.author_gender.iloc[0], gender=G,
                     sentences=int((f == (G == "F")).sum()), chapters=int(c.max() + 1))
            for m in measures:
                v = null[G][m]; allnan = np.isnan(v).all()
                r[m] = obs[G][m]
                r[f"{m}_expected"] = np.nan if allnan else v.mean()
                r[f"{m}_lo"] = np.nan if allnan else np.percentile(v, 2.5)
                r[f"{m}_hi"] = np.nan if allnan else np.percentile(v, 97.5)
            rows.append(r)
    return pd.DataFrame(rows)


def episode_summary(nv, measures=MEASURES):
    """Per language x author group x gender: mean observed, mean expected, Wilcoxon p (observed vs expected),
    novels above / below their own null 95% interval. No between-author test of observed / expected."""
    out = []
    for m in measures:
        for L in LANGS:
            for ag in ("male", "female"):
                for G in ("F", "M"):
                    d = nv[(nv.language == L) & (nv.author_gender == ag) & (nv.gender == G)].dropna(subset=[m])
                    diff = d[m] - d[f"{m}_expected"]
                    p = stats.wilcoxon(d[m], d[f"{m}_expected"]).pvalue if len(d) >= 5 and (diff != 0).any() else np.nan
                    out.append(dict(language=L, author_gender=ag, gender=G, n=len(d), observed=d[m].mean(),
                                    expected=d[f"{m}_expected"].mean(), wilcoxon_p=p,
                                    above=int((d[m] > d[f"{m}_hi"]).sum()), below=int((d[m] < d[f"{m}_lo"]).sum()),
                                    measure=m))
    return pd.DataFrame(out)


def episode_robustness(after, n_perm=N_PERM, seed=SEED):
    """Female mentions_single and mentions_5plus, observed vs random, under the six variants B-G."""
    out = []
    for v in VARIANTS:
        d, fo = variant_rows(after, v)
        nv = episode_novels(sequence(d, fo), n_perm, seed, ["mentions_single", "mentions_5plus"])
        sm = episode_summary(nv[nv.gender == "F"], ["mentions_single", "mentions_5plus"])
        out.append(sm[sm.gender == "F"].assign(variant=v))
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------- enclave measure with baseline
def _enclave(f, c, n_ch, nF_ch, elig):
    g, ln, rc = _runs(f, c)
    K = len(n_ch)
    kF = np.bincount(rc[g == 1], minlength=K); kM = np.bincount(rc[g == 0], minlength=K)
    p = nF_ch / n_ch
    with np.errstate(divide="ignore", invalid="ignore"):
        cF = (nF_ch / kF) * (1 - p); cM = ((n_ch - nF_ch) / kM) * p
    if not elig.any():
        return np.nan
    w = n_ch[elig]
    return np.log((np.sum(w * cF[elig]) / w.sum()) / (np.sum(w * cM[elig]) / w.sum()))


def enclave_novels(s, n_perm=N_PERM, seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for (L, nov), d in s.groupby(["language", "novel"], sort=True):
        c = pd.factorize(d.chapter_file)[0]; f = d.F.values
        n_ch = np.bincount(c).astype(float); nF_ch = np.bincount(c, weights=f)
        elig = (n_ch >= 10) & (nF_ch > 0) & (nF_ch < n_ch)
        obs = _enclave(f, c, n_ch, nF_ch, elig)
        null = np.array([_enclave(f[np.lexsort((rng.random(len(f)), c))], c, n_ch, nF_ch, elig) for _ in range(n_perm)])
        rows.append(dict(language=L, novel=nov, author_gender=d.author_gender.iloc[0], female_share=f.mean(),
                         eligible_chapters=int(elig.sum()), observed=obs, null_lr=null.mean(),
                         null_lo=np.percentile(null, 2.5), null_hi=np.percentile(null, 97.5)))
    nv = pd.DataFrame(rows)
    nv["excess"] = nv.observed - nv.null_lr
    return nv


def enclave_tests(nv):
    """Tests of enclave_check_log.md section 3 (per language, Chinese without f_mao, pooled) and the section 5 contrasts."""
    def tests(d, label):
        d = d.dropna(subset=["observed"])
        A, B = d[d.author_gender == "female"], d[d.author_gender == "male"]
        out = dict(set=label, n_female=len(A), n_male=len(B))
        for col in ("observed", "excess"):
            out[f"MW_author_p_{col}"] = stats.mannwhitneyu(A[col], B[col]).pvalue
            out[f"mean_F_authors_{col}"] = A[col].mean(); out[f"mean_M_authors_{col}"] = B[col].mean()
            out[f"median_F_authors_{col}"] = A[col].median(); out[f"median_M_authors_{col}"] = B[col].median()
            out[f"wilcoxon0_female_p_{col}"] = stats.wilcoxon(A[col]).pvalue if len(A) >= 5 else np.nan
            out[f"wilcoxon0_male_p_{col}"] = stats.wilcoxon(B[col]).pvalue if len(B) >= 5 else np.nan
        co = out["median_M_authors_observed"] - out["median_F_authors_observed"]
        cx = out["median_M_authors_excess"] - out["median_F_authors_excess"]
        out.update(contrast_median_observed=co, contrast_median_excess=cx,
                   share_accounted_for=(1 - cx / co) if out["MW_author_p_observed"] < .05 else np.nan)
        if label.startswith("pooled"):
            out.update(wilcoxon0_all_p_observed=stats.wilcoxon(d.observed).pvalue,
                       wilcoxon0_all_p_excess=stats.wilcoxon(d.excess).pvalue)
        return out
    sets = [(L, nv[nv.language == L]) for L in LANGS]
    sets += [("chinese excl. f_mao", nv[(nv.language == "chinese") & (nv.novel != "f_mao")]),
             ("pooled", nv), ("pooled excl. f_mao", nv[nv.novel != "f_mao"])]
    return pd.DataFrame([tests(d, lab) for lab, d in sets])
