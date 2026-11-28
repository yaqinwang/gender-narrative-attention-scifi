import sys, pickle, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

OUT = sys.argv[1]
r = pickle.load(open(f"{OUT}/results.pkl", "rb"))
log = pd.read_csv(f"{OUT}/corrections_log.csv")
F = "Arial"; H = Font(name=F, bold=True, color="FFFFFF"); HF = PatternFill("solid", fgColor="2F4F6F")
B = Font(name=F, size=10); T = Font(name=F, bold=True, size=14); BB = Font(name=F, bold=True, size=10)

def put(ws, df, start=1, fmt=None, widths=None):
    for j, c in enumerate(df.columns, 1):
        x = ws.cell(row=start, column=j, value=c); x.font = H; x.fill = HF
        x.alignment = Alignment(wrap_text=True, vertical="center")
    for i, rec in enumerate(df.itertuples(index=False), start + 1):
        for j, v in enumerate(rec, 1):
            c = ws.cell(row=i, column=j, value=None if pd.isna(v) else v); c.font = B
            col = df.columns[j - 1]
            if fmt and col in fmt: c.number_format = fmt[col]
    ws.row_dimensions[start].height = 42
    for j in range(1, len(df.columns) + 1):
        ws.column_dimensions[get_column_letter(j)].width = (widths or {}).get(df.columns[j - 1], 12)
    ws.freeze_panes = ws.cell(row=start + 1, column=1)
    return start + len(df) + 1

P3 = "0.000"; PCT = "0.0%"; D2 = "0.00"
wb = Workbook(); ws = wb.active; ws.title = "README"
lines = [
    ("Updated RQ1/RQ2 results after full validation (names, round 2, pronoun reference)", T),
    ("Run 22 Oct 2026 on gendered_all_corrected_v5.csv (final, frozen at tag data-v5-final), output in results/v5_final (140,867 subject mentions; 49 novels). All values are script output from rq2_analysis.py, not formulas.", B),
    ("", B),
    ("WHAT CHANGED IN THE DATA", BB),
    (f"{len(log):,} subject tokens ({len(log)/140867:.1%} of all subject mentions) changed: "
     f"{((log.gender_orig=='F')&(log.gender_final=='M')).sum():,} F→M, {((log.gender_orig=='M')&(log.gender_final=='F')).sum():,} M→F, "
     f"{(log.gender_final=='EXCLUDE').sum():,} excluded (not a character), {(log.gender_final=='NB').sum()} non-binary (excluded from F/M analyses).", B),
    ("Sources: name review round 1 (Review_queue, 165 names; Name_inventory, 30 names), Yskandr = M, name review round 2 (Review_round2, 124 names: 多拉, Speaker and Rama removed); 1,001 non-person/impersonal pronoun tokens removed (French single and short episodes, English vessels, one Chinese personification), 6 organisation tokens removed, 6 pronoun tokens recoded to the referent's gender; 雷诺 (f_qishibingchuan, 41 tokens) recoded M→F after the Chinese precision sample; Speaker (m_ringworld, 292 tokens) recoded back to M in v4 after the English precision sample; bare-title rule in v5 (159 tokens: Mayor, Minister, Fleet Captain, Lieutenant → F; Councilor, Sergeant, Lady → excluded); rule 'plural group name = not a character' for Greysteels; "
     "token overrides checked against the extraction: Fred female from ch12 s74 to ch15, Abram–Abra ch30 s78 = F, group subject Greysteel ch3 s2582, "
     "Demosthenes (historical orator), 'Seldon Plan', 'Eleven Lathe', and the Lebourgeois row in Token_overrides. Full list in corrections_log.csv.", B),
    ("Most CSV-based override proposals did not apply: the extraction keeps titled forms (Aunt/Miss/Dr Greysteel) separate, and non-name uses "
     "(mer de Jade, tribu de Juda, Li Qi, Gu Cheng…) never appear as grammatical subjects.", B),
    ("", B),
    ("SHEETS", BB),
    ("Before_after: key metrics before vs after validation, per language × author gender.", B),
    ("RQ1: author-gender gap in female subject share; GEE logistic, clustered by novel; work-level Welch test and Cohen's d. "
     "Primary model: mention-level (one row per subject mention, Independence working correlation). Robustness rows: "
     "Exchangeable working correlation (approximately equal weight per novel), and both models excluding f_mao.", B),
    ("MODEL RULE: All GEE models use an Independence working correlation with novel-clustered robust standard errors; "
     "Exchangeable estimates are reported as robustness checks.", BB),
    ("RQ2_after: Markov entry/persistence, inertia (GEE within novels, novel fixed effects), decomposition, episode lengths, base-rate-adjusted clustering, work-level tests.", B),
    ("Inertia: inertia is estimated within novels (novel fixed effects; Independence, novel-clustered SEs) = primary. "
     "Robustness checks: pooled across novels (Independence) and Exchangeable working correlation (approximately equal "
     "weight per novel). All three for the baseline, all robustness variants and the before-validation reference.", B),
    ("Robustness: RQ2 metrics under six alternative specifications (G = excluding f_mao). Robustness_pooled: pooled clustering tests.", B),
    ("Precision: share of correctly gendered tokens in random samples, original coding vs final, 95% Clopper–Pearson intervals.", B),
    ("Permutation: observed persistence vs within-chapter shuffled order (500 permutations).", B),
    ("Novel_level: per-novel entry, persistence, single-mention share, clustering ratios.", B),
    ("Corrections: count of changed tokens per name.", B),
    ("", B),
    ("METRIC DEFINITIONS", BB),
    ("Sequence unit = first gendered subject (pronoun or name) per sentence; sequences restart at chapter boundaries.", B),
    ("entry = P(next subject female | previous male). persistence_F = P(female | female). persistence_M = P(male | male).", B),
    ("single_F / single_M = share of female / male episodes lasting one sentence; five_plus = share lasting ≥5.", B),
    ("clust_F / clust_M = mean observed episode length ÷ length expected if subjects were randomly ordered within the chapter (chapter female share); "
     "chapters with ≥10 gendered sentences and both genders present; novel mean weighted by chapter size. >1 = clustering beyond chance.", B),
    ("clust_paired_p = Wilcoxon signed-rank, clust_F vs clust_M across novels within one language × author cell.", B),
    ("inertia_OR = within-novel GEE odds ratio for previous subject female, male-authored novels (model F ~ prevF + prevF × author gender "
     "+ log sentence gap + novel fixed effects, Independence working correlation, clustered by novel; one value per language; "
     "the author main effect is absorbed by the novel effects). inertia_x_author_p = p for the prevF × author-gender interaction. "
     "distance_decay_lgap_OR = effect of log gap.", B),
    ("gap_pp = Markov stationary female share, female minus male authors (percentage points). entry_share / persistence_share = share of the gap closed "
     "by giving male authors the female authors' entry or persistence rate.", B),
    ("work_entry_p / work_persist_p / work_singleF_p = Welch t-tests across novels, female- vs male-authored (same value on both rows of a language).", B),
]
for i, (t, f) in enumerate(lines, 1):
    c = ws.cell(row=i, column=1, value=t); c.font = f; c.alignment = Alignment(wrap_text=True, vertical="top")
ws.column_dimensions["A"].width = 130

# Before/after
ba = []
for (lab, k1, k2) in [("before", "rq1_before", "rq2_before"), ("after", "rq1_after", "rq2_after")]:
    a = r[k2][["language", "author_gender", "female_share", "entry", "persistence_F", "single_F", "single_M",
               "clust_F", "clust_M", "clust_paired_p", "inertia_OR", "inertia_x_author_p", "gap_pp", "entry_share", "persistence_share"]].copy()
    a = a.merge(r[k1][["language", "GEE_OR", "GEE_p"]], on="language")
    a.insert(0, "validation", lab); ba.append(a)
ba = pd.concat(ba).sort_values(["language", "author_gender", "validation"], ascending=[True, True, False])
fmt = {"female_share": PCT, "entry": P3, "persistence_F": P3, "single_F": PCT, "single_M": PCT, "clust_F": D2, "clust_M": D2,
       "clust_paired_p": P3, "inertia_OR": D2, "inertia_x_author_p": P3, "gap_pp": "0.0", "entry_share": "0%",
       "persistence_share": "0%", "GEE_OR": D2, "GEE_p": P3}
put(wb.create_sheet("Before_after"), ba, fmt=fmt)

rq1 = pd.concat([r["rq1_before"].assign(validation="before"), r["rq1_after"].assign(validation="after"),
                 r["rq1_before_exch"].assign(validation="before"), r["rq1_after_exch"].assign(validation="after"),
                 r["rq1_robustness"][r["rq1_robustness"].variant != "AFTER validation (baseline)"]
                 .assign(validation="after").drop(columns="variant").assign(model=lambda z: "G Excluding f_mao: " + z.model)])
rq1 = rq1[["validation"] + [c for c in rq1.columns if c != "validation"]]
put(wb.create_sheet("RQ1"), rq1, widths={"model": 44}, fmt={"female_share_F_authors": PCT, "female_share_M_authors": PCT, "GEE_OR": D2, "OR_lo": D2,
                                       "OR_hi": D2, "GEE_p": P3, "work_mean_F_authors": "0.0", "work_mean_M_authors": "0.0",
                                       "work_welch_p": P3, "cohen_d": D2, "n_subjects": "#,##0"})
f2 = {c: P3 for c in r["rq2_after"].columns if c.endswith("_p")}
f2.update({c: PCT for c in ["female_share", "single_F", "single_M", "five_plus_F", "five_plus_M"]})
f2.update({c: D2 for c in ["clust_F", "clust_M", "inertia_OR", "inertia_x_author_OR", "distance_decay_lgap_OR"]})
f2.update({"entry": P3, "persistence_F": P3, "persistence_M": P3, "gap_pp": "0.0", "entry_share": "0%", "persistence_share": "0%",
           "n_transitions": "#,##0"})
put(wb.create_sheet("RQ2_after"), r["rq2_after"], fmt=f2, widths={"variant": 30})
put(wb.create_sheet("Robustness"), r["robustness"], fmt=f2, widths={"variant": 38})
put(wb.create_sheet("Inertia"), r["inertia"],
    fmt={c: (P3 if c.endswith("_p") else D2) for c in r["inertia"].columns if c.startswith(("inertia", "distance"))},
    widths={"variant": 38, "model": 44})
put(wb.create_sheet("Robustness_pooled"), r["robustness_pooled"],
    fmt={"clust_all_paired_p": "0.0000", "clust_author_contrast_p": "0.0000"}, widths={"variant": 40})
put(wb.create_sheet("Permutation"), r["perm_after"], fmt={c: P3 for c in r["perm_after"].columns if "persist" in c} |
    {"z_F": "0.0", "z_M": "0.0"})
put(wb.create_sheet("Novel_level"), r["novel_after"][["language", "novel", "author_gender", "entry", "persist", "single_F",
                                                       "clust_F", "clust_M", "log_clust_FM"]],
    fmt={"entry": P3, "persist": P3, "single_F": PCT, "clust_F": D2, "clust_M": D2, "log_clust_FM": D2}, widths={"novel": 22})
c = (log.groupby(["language", "novel", "subject_span", "gender_orig", "gender_final", "correction_source"]).size()
     .reset_index(name="tokens").sort_values("tokens", ascending=False))
put(wb.create_sheet("Corrections"), c, widths={"novel": 22, "subject_span": 20, "correction_source": 60})

# Precision of the gender coding (random token samples), exact 95% Clopper-Pearson intervals
from scipy.stats import beta
def cp(k, n):
    return (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1), 1.0 if k == n else beta.ppf(0.975, k + 1, n - k))
PREC_NOTE = ("Precision = share of tokens coded F or M whose gender is correct; non-characters coded F or M count as errors; "
             "tokens excluded in the final coding leave the denominator; unclear or blank annotations are not judged. "
             "Disagreements between the annotation and the evidence-based review were adjudicated by re-reading the context.")
prec = []
# language, tokens judged, original correct, final denominator, final correct, note
for L, n, k0, n1, k1, note in [
        ("chinese", 189, 180, 186, 186, "雷诺 was a real error, fixed in v3. " + PREC_NOTE),
        ("english", 182, 171, 175, 175, "Speaker (m_ringworld, Speaker-to-Animals) was a real error, fixed in v4. " + PREC_NOTE),
        ("french", 200, 193, 200, 200, "Original errors were Rudy ×4 and Paul ×2 (F, truly M) and Fred ×1 (M, truly F in ch12–15); all fixed. " + PREC_NOTE)]:
    (a0, b0), (a1, b1) = cp(k0, n), cp(k1, n1)
    prec.append(dict(language=L, tokens_judged=n, original_correct=k0, original_precision=k0 / n, original_ci_lo=a0, original_ci_hi=b0,
                     final_denominator=n1, final_correct=k1, final_precision=k1 / n1, final_ci_lo=a1, final_ci_hi=b1, notes=note))
put(wb.create_sheet("Precision"), pd.DataFrame(prec),
    fmt={c: PCT for c in ["original_precision", "original_ci_lo", "original_ci_hi", "final_precision", "final_ci_lo", "final_ci_hi"]},
    widths={"notes": 90})
wb.save(f"{OUT}/rq2_preliminary_results.xlsx")
print("saved")
