"""One shared random-order baseline for persistence (RQ2) and episode length (RQ3), data v6.

Before this, the two baselines came from two independent simulations:
  - persistence: rq2_analysis.permutation(), 500 within-chapter shuffles per language x author group, drawn from the
    script-wide generator (seed 20261015) -> results/v6/results.pkl["perm_after"], Table S3.C;
  - episodes: episodes_baseline.episode_novels(), 1,000 within-chapter shuffles per novel, seed 20261023
    -> results/v6/episode_novels.csv, episode_summary.csv, Tables S4-S5, Figure 5.
Here one simulation feeds both. The sequence is the same in both (the first gendered subject of each sentence, F/M by
gender_final, in chapter and sentence order: episodes_baseline.sequence). Each chapter is shuffled 1,000 times
(chapter length and female count kept, no subject crosses a chapter boundary), seed 20261023. Shuffle i of a novel is
used for both measures:
  (a) persistence, as rq2_analysis.permutation(): for each language x author group, transitions within chapters of
      all its novels in shuffle i are pooled: P(F | previous F) and P(M | previous M); random = mean over the 1,000
      shuffles, z = (observed - mean) / sd (sd with ddof 0, as before);
  (b) episodes, as episodes_baseline.episode_novels(): per novel, the shares of female / male subjects in 1-sentence
      episodes, 2+ and 5+ episodes, and the episode-based shares; random = mean, 95% interval = 2.5 / 97.5 percentiles;
      plus the survival curve k = 1..20 used by Figure 5 (share of subjects in episodes of at least k sentences).
Draw order: novels sorted by (language, novel); for each novel its 1,000 shuffles in turn, each drawn as
episodes_baseline does (np.lexsort((rng.random(n), chapter))). This is the draw order of the old episode simulation, so
the episode baseline must come out identical to results/v6/episode_novels.csv (checked); what changes is the persistence
baseline, which now uses these same shuffles.

Usage (from the repo root):
    python code/v6/single_shuffle.py data/final/gendered_all_corrected_v6.zip results/v6 results/v6_fig5 results/v6_single_shuffle
Read-only on the frozen data and on the old results folders.
"""
import hashlib, os, pickle, sys, zipfile
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "06_analysis"))
import episodes_baseline as eb  # noqa: E402

DATA, OLD, OLD_FIG5, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
SEED, N = eb.SEED, eb.N_PERM            # 20261023, 1000
KMAX = 20
K = np.arange(1, KMAX + 1)
MEAS = eb.MEASURES

with zipfile.ZipFile(DATA) as z:
    raw_bytes = z.read(z.namelist()[0])
sha = hashlib.sha256(raw_bytes).hexdigest()
raw = pd.read_csv(pd.io.common.BytesIO(raw_bytes), low_memory=False,
                  usecols=["novel", "language", "author_gender", "chapter_file", "sent_id", "token_id", "gender_final"])
s = eb.sequence(raw[raw.gender_final.isin(["F", "M"])])


def counts(f, c):
    """Within-chapter transitions: (prev F, F->F, prev M, M->M)."""
    same = c[1:] == c[:-1]
    p, q = f[:-1][same], f[1:][same]
    return np.array([(p == 1).sum(), ((p == 1) & (q == 1)).sum(), (p == 0).sum(), ((p == 0) & (q == 0)).sum()])


def survival(f, c):
    g, ln, _ = eb._runs(f, c)
    out = {}
    for code, G in ((1, "F"), (0, "M")):
        l = ln[g == code]; tot = l.sum()
        out[G] = np.full(KMAX, np.nan) if tot == 0 else np.array([l[l >= k].sum() for k in K]) / tot
    return out


# ---------------------------------------------------------------- the single simulation
rng = np.random.default_rng(SEED)
nov_rows, surv_rows, group_counts, obs_counts = [], [], {}, {}
for (L, nov), d in s.groupby(["language", "novel"], sort=True):
    c = pd.factorize(d.chapter_file)[0]; f = d.F.values; ag = d.author_gender.iloc[0]
    obs_ep, obs_sv, obs_ct = eb._episode_measures(f, c), survival(f, c), counts(f, c)
    null_ep = {G: {m: np.empty(N) for m in MEAS} for G in "FM"}
    null_sv = {G: np.zeros(KMAX) for G in "FM"}
    null_ct = np.empty((N, 4))
    for i in range(N):
        x = f[np.lexsort((rng.random(len(f)), c))]          # one shuffle of every chapter of the novel
        ep, sv = eb._episode_measures(x, c), survival(x, c)
        for G in "FM":
            for m in MEAS:
                null_ep[G][m][i] = ep[G][m]
            null_sv[G] += sv[G]
        null_ct[i] = counts(x, c)                          # (a) persistence from the same shuffle
    key = (L, ag)
    group_counts[key] = group_counts.get(key, 0) + null_ct
    obs_counts[key] = obs_counts.get(key, 0) + obs_ct
    for G in "FM":
        r = dict(language=L, novel=nov, author_gender=ag, gender=G, sentences=int((f == (G == "F")).sum()),
                 chapters=int(c.max() + 1))
        for m in MEAS:
            v = null_ep[G][m]; allnan = np.isnan(v).all()
            r[m] = obs_ep[G][m]
            r[f"{m}_expected"] = np.nan if allnan else v.mean()
            r[f"{m}_lo"] = np.nan if allnan else np.percentile(v, 2.5)
            r[f"{m}_hi"] = np.nan if allnan else np.percentile(v, 97.5)
        nov_rows.append(r)
        surv_rows += [dict(language=L, novel=nov, author_gender=ag, gender=G, k=int(k), observed=o, random=e)
                      for k, o, e in zip(K, obs_sv[G], null_sv[G] / N)]
nv = pd.DataFrame(nov_rows)
sv = pd.DataFrame(surv_rows)

pers = []
for (L, ag), ct in sorted(group_counts.items()):
    o = obs_counts[(L, ag)]
    oF, oM = o[1] / o[0], o[3] / o[2]
    nF, nM = ct[:, 1] / ct[:, 0], ct[:, 3] / ct[:, 2]
    pers.append(dict(language=L, author_gender=ag, obs_persist_F=oF, null_persist_F=nF.mean(), z_F=(oF - nF.mean()) / nF.std(),
                     null_F_lo=np.percentile(nF, 2.5), null_F_hi=np.percentile(nF, 97.5),
                     obs_persist_M=oM, null_persist_M=nM.mean(), z_M=(oM - nM.mean()) / nM.std(),
                     null_M_lo=np.percentile(nM, 2.5), null_M_hi=np.percentile(nM, 97.5), shuffles=N))
pers = pd.DataFrame(pers)
summ = eb.episode_summary(nv)

# ---------------------------------------------------------------- checks against the two old simulations
old_perm = pickle.load(open(f"{OLD}/results.pkl", "rb"))["perm_after"]
old_nv = pd.read_csv(f"{OLD}/episode_novels.csv")
old_summ = pd.read_csv(f"{OLD}/episode_summary.csv")
op = old_perm.set_index(["language", "author_gender"]); npp = pers.set_index(["language", "author_gender"])
chk_obs_pers = bool(np.allclose(op.obs_persist_F, npp.loc[op.index].obs_persist_F, rtol=0, atol=1e-12)
                    and np.allclose(op.obs_persist_M, npp.loc[op.index].obs_persist_M, rtol=0, atol=1e-12))
k = ["novel", "gender"]
m = old_nv.merge(nv, on=k, suffixes=("_old", "_new"))
obs_cols = [c for c in MEAS]
chk_obs_ep = all(np.allclose(m[f"{c}_old"], m[f"{c}_new"], rtol=0, atol=1e-12, equal_nan=True) for c in obs_cols)
chk_null_ep = all(np.allclose(m[f"{c}_{s}_old"], m[f"{c}_{s}_new"], rtol=0, atol=1e-12, equal_nan=True)
                  for c in MEAS for s in ("expected", "lo", "hi"))
chk_summary = old_summ.round(12).equals(summ.round(12))
old_sv = pd.read_csv(f"{OLD_FIG5}/fig5_episode_survival_values.csv")
ms = old_sv.merge(sv, on=["novel", "gender", "k"], suffixes=("_old", "_new"))
chk_sv = bool(np.allclose(ms.observed_old, ms.observed_new, rtol=0, atol=1e-12, equal_nan=True)
              and np.allclose(ms.random_old, ms.random_new, rtol=0, atol=1e-12, equal_nan=True)) and len(ms) == len(sv)
assert chk_obs_pers and chk_obs_ep, "observed values differ from the old results: the sequences are not the same"

# ---------------------------------------------------------------- comparison tables
cmp_p = op.reset_index().merge(pers, on=["language", "author_gender"], suffixes=("_old500", "_new1000"))
cmp_p = pd.DataFrame({
    "language": cmp_p.language, "author_gender": cmp_p.author_gender,
    "persist_F_observed": cmp_p.obs_persist_F_new1000,
    "persist_F_random_old500": cmp_p.null_persist_F_old500, "persist_F_random_new1000": cmp_p.null_persist_F_new1000,
    "persist_F_random_diff": cmp_p.null_persist_F_new1000 - cmp_p.null_persist_F_old500,
    "z_F_old500": cmp_p.z_F_old500, "z_F_new1000": cmp_p.z_F_new1000, "z_F_diff": cmp_p.z_F_new1000 - cmp_p.z_F_old500,
    "persist_M_observed": cmp_p.obs_persist_M_new1000,
    "persist_M_random_old500": cmp_p.null_persist_M_old500, "persist_M_random_new1000": cmp_p.null_persist_M_new1000,
    "persist_M_random_diff": cmp_p.null_persist_M_new1000 - cmp_p.null_persist_M_old500,
    "z_M_old500": cmp_p.z_M_old500, "z_M_new1000": cmp_p.z_M_new1000, "z_M_diff": cmp_p.z_M_new1000 - cmp_p.z_M_old500})
rows = []
for r in m.itertuples():
    for meas in ("mentions_single", "mentions_5plus"):
        o, n_ = getattr(r, f"{meas}_expected_old"), getattr(r, f"{meas}_expected_new")
        rows.append(dict(language=r.language_new, novel=r.novel, author_gender=r.author_gender_new, gender=r.gender,
                         measure=meas, observed=getattr(r, f"{meas}_new"), random_old=o, random_new=n_, diff=n_ - o,
                         lo_old=getattr(r, f"{meas}_lo_old"), lo_new=getattr(r, f"{meas}_lo_new"),
                         hi_old=getattr(r, f"{meas}_hi_old"), hi_new=getattr(r, f"{meas}_hi_new")))
cmp_e = pd.DataFrame(rows).sort_values(["language", "author_gender", "novel", "gender", "measure"])

# ---------------------------------------------------------------- outputs
pers.to_csv(f"{OUT}/persistence_vs_random.csv", index=False)
nv.to_csv(f"{OUT}/episode_novels.csv", index=False)
summ.to_csv(f"{OUT}/episode_summary.csv", index=False)
sv.to_csv(f"{OUT}/episode_survival_values.csv", index=False)
cmp_p.to_csv(f"{OUT}/compare_persistence_baseline.csv", index=False)
cmp_e.to_csv(f"{OUT}/compare_episode_baseline.csv", index=False)
checks = dict(input_csv_sha256=sha, seed=SEED, shuffles=N,
              observed_persistence_equals_old=chk_obs_pers, observed_episodes_equal_old=chk_obs_ep,
              episode_baseline_equals_old_episode_novels=chk_null_ep, episode_summary_equals_old=chk_summary,
              survival_equals_old_fig5_values=chk_sv,
              persistence_random_max_abs_diff=float(np.abs(cmp_p[["persist_F_random_diff", "persist_M_random_diff"]]).max().max()),
              episode_random_max_abs_diff=float(np.nanmax(np.abs(cmp_e["diff"]))))
pd.Series(checks).to_csv(f"{OUT}/single_shuffle_checks.csv", header=["value"])
pd.set_option("display.width", 250)
print(pd.Series(checks).to_string())
print(cmp_p.round(4).to_string(index=False))
