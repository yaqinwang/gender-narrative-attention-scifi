"""
Entry point for results v5_r2 (analysis of record from 23 Oct 2026; data frozen at data-v5-final).
Usage: python code/06_analysis/run_v5_r2.py data/final/gendered_all_corrected_v5.zip data/gazetteer/gazetteer_validation_v7.xlsx \
       data/final/corrections_log_v5.csv OUTDIR

Runs, in order:
  1. the existing analysis, unchanged: rq2_analysis.py (results.pkl, rq2_analysis_stdout.txt);
  2. the episode measure against random order (episodes_baseline.py): episode_novels.csv, episode_summary.csv;
  3. the enclave measure against random order: enclave_novels.csv, enclave_tests.csv;
  4. the robustness of the episode measure under variants B-G: episode_robustness.csv (+ variant_check.csv);
  5. the figures: figures_v5_r2.py;
  6. the workbook: build_results_xlsx.py, unchanged, then README and new sheets added -> rq2_preliminary_results.xlsx;
  7. v5_r2_log.md.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import episodes_baseline as eb

DATA, WB, CLOG, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
PY = sys.executable

# ------------------------------------------------------------- 1. existing analysis, unchanged
tmp = tempfile.mkdtemp()
with zipfile.ZipFile(DATA) as z:
    name = z.namelist()[0]; z.extract(name, tmp)
csv = os.path.join(tmp, name)
with open(f"{OUT}/rq2_analysis_stdout.txt", "w") as fh:
    subprocess.run([PY, f"{HERE}/rq2_analysis.py", csv, WB, OUT], stdout=fh, check=True)
shutil.copyfile(CLOG, f"{OUT}/corrections_log.csv")
print("1. rq2_analysis.py done", file=sys.stderr)

raw = pd.read_csv(csv, low_memory=False)
after = eb.add_flags(raw[raw.gender_final.isin(["F", "M"])], load_workbook(WB, data_only=True))

# ------------------------------------------------------------- 2. episode measure
s = eb.sequence(after)
ep = eb.episode_novels(s)
ep.to_csv(f"{OUT}/episode_novels.csv", index=False)
es = eb.episode_summary(ep)
es.to_csv(f"{OUT}/episode_summary.csv", index=False)
print("2. episode measure done", file=sys.stderr)

# ------------------------------------------------------------- 3. enclave measure with baseline
en = eb.enclave_novels(s)
en.to_csv(f"{OUT}/enclave_novels.csv", index=False)
et = eb.enclave_tests(en)
et.to_csv(f"{OUT}/enclave_tests.csv", index=False)
print("3. enclave baseline done", file=sys.stderr)

# ------------------------------------------------------------- 4. robustness of the episode measure
import pickle
res = pickle.load(open(f"{OUT}/results.pkl", "rb"))
rob = eb.episode_robustness(after)
rob.to_csv(f"{OUT}/episode_robustness.csv", index=False)
# the variant definitions must give the pipeline's own sequences: compare transition counts with results.pkl
vc = []
for v in ["AFTER validation (baseline)"] + eb.VARIANTS:
    d, fo = eb.variant_rows(after, v)
    q = eb.sequence(d, fo)
    mine = (q.groupby(["language", "author_gender"]).size() - q.groupby(["language", "author_gender"]).chapter_file.nunique())
    pipe = res["robustness"][res["robustness"].variant == v].set_index(["language", "author_gender"]).n_transitions
    for k in pipe.index:
        vc.append(dict(variant=v, language=k[0], author_gender=k[1], transitions_here=int(mine[k]),
                       transitions_pipeline=int(pipe[k]), match=int(mine[k]) == int(pipe[k])))
vc = pd.DataFrame(vc)
vc.to_csv(f"{OUT}/variant_check.csv", index=False)
if not vc.match.all():
    sys.exit("STOP: a variant definition does not reproduce the pipeline's sequence (see variant_check.csv)")
print("4. robustness done", file=sys.stderr)

# ------------------------------------------------------------- 5. figures
subprocess.run([PY, f"{HERE}/figures_v5_r2.py", DATA, OUT], check=True)

# ------------------------------------------------------------- 6. workbook
subprocess.run([PY, f"{HERE}/build_results_xlsx.py", OUT], check=True, stdout=subprocess.DEVNULL)
wb = load_workbook(f"{OUT}/rq2_preliminary_results.xlsx")
Fn = "Arial"; H = Font(name=Fn, bold=True, color="FFFFFF"); HF = PatternFill("solid", fgColor="2F4F6F")
B = Font(name=Fn, size=10); BB = Font(name=Fn, bold=True, size=10)


def put(ws, df, fmt=None, widths=None):
    for j, c in enumerate(df.columns, 1):
        x = ws.cell(row=1, column=j, value=c); x.font = H; x.fill = HF
        x.alignment = Alignment(wrap_text=True, vertical="center")
    for i, rec in enumerate(df.itertuples(index=False), 2):
        for j, v in enumerate(rec, 1):
            c = ws.cell(row=i, column=j, value=None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)); c.font = B
            if fmt and df.columns[j - 1] in fmt:
                c.number_format = fmt[df.columns[j - 1]]
    ws.row_dimensions[1].height = 42
    for j in range(1, len(df.columns) + 1):
        ws.column_dimensions[get_column_letter(j)].width = (widths or {}).get(df.columns[j - 1], 13)
    ws.freeze_panes = ws.cell(row=2, column=1)


P3, PCT = "0.000", "0.0%"
cols = ["language", "author_gender", "gender", "measure", "n", "observed", "expected", "wilcoxon_p", "above", "below"]
put(wb.create_sheet("Episodes_vs_random"), es[cols], fmt={"observed": PCT, "expected": PCT, "wilcoxon_p": "0.0000"},
    widths={"measure": 18})
put(wb.create_sheet("Episodes_novels"), ep, fmt={c: P3 for c in ep.columns if c.startswith(("mentions", "episodes"))})
put(wb.create_sheet("Episodes_robustness"), rob[["variant"] + cols], fmt={"observed": PCT, "expected": PCT, "wilcoxon_p": "0.0000"},
    widths={"variant": 34, "measure": 18})
put(wb.create_sheet("Enclave_baseline_novels"), en, fmt={c: P3 for c in ["female_share", "observed", "null_lr", "null_lo", "null_hi", "excess"]})
put(wb.create_sheet("Enclave_baseline_tests"), et, fmt={c: "0.0000" for c in et.columns if c != "set"}, widths={"set": 22})

ws = wb["README"]
for row in ws.iter_rows():
    for c in row:
        if isinstance(c.value, str) and c.value.startswith("Run 22 Oct 2026 on gendered_all_corrected_v5.csv"):
            c.value = ("Results v5_r2 (analysis of record from 23 Oct 2026), output in results/v5_r2. Data: gendered_all_corrected_v5.csv "
                       "(frozen at tag data-v5-final, unchanged; 140,867 subject mentions; 49 novels). All values are script output "
                       "(run_v5_r2.py), not formulas.")
ws.insert_rows(3, amount=6)
lines = [("WHAT CHANGED IN v5_r2 (no data change)", BB),
         ("RQ1, RQ2, inertia, entry/persistence and all robustness variants are identical to results/v5_final (same unchanged code).", B),
         ("RQ3 is reframed. The enclave ratio clust_F / clust_M equals, within a chapter, the number of male episodes ÷ the number of female "
          "episodes, so it mostly reflects the female share; it is now reported against a random-order baseline (sheets Enclave_baseline_*).", B),
         ("New RQ3 measure: share of female-subject sentences in one-sentence and in 5+ episodes, observed vs 1,000 within-chapter shuffles "
          "(seed 20261023), Wilcoxon per language × author group (sheets Episodes_vs_random, Episodes_novels, Episodes_robustness).", B),
         ("The clust_* columns and the Robustness_pooled sheet are kept for the record; they are superseded by the baseline sheets. "
          "See docs/analysis_changes.md.", B),
         ("", B)]
for k, (t, f) in enumerate(lines, 3):
    c = ws.cell(row=k, column=1, value=t); c.font = f
wb.save(f"{OUT}/rq2_preliminary_results.xlsx")
print("6. workbook done", file=sys.stderr)

# ------------------------------------------------------------- 7. log
notes = pd.read_csv(f"{OUT}/figures_v5_r2_notes.csv")


def p4(x):
    return "—" if pd.isna(x) else (f"{x:.4f}" if x >= 0.0001 else f"{x:.1e}")


L_ = ["# Results v5_r2: run log\n",
      "Generated by `code/06_analysis/run_v5_r2.py`. Data `data/final/gendered_all_corrected_v5.zip` (`data-v5-final`), workbook input "
      "`data/gazetteer/gazetteer_validation_v7.xlsx`. What changed and why: `docs/analysis_changes.md`.\n",
      "## Episode measure: female mentions vs random order\n",
      "| Language | Authors | n | Single: observed / random | p | 5+: observed / random | p | 5+: novels above / below null |",
      "|---|---|---:|---|---:|---|---:|---|"]
for L in eb.LANGS:
    for ag in ("male", "female"):
        g = es[(es.language == L) & (es.author_gender == ag) & (es.gender == "F")].set_index("measure")
        a, b = g.loc["mentions_single"], g.loc["mentions_5plus"]
        L_.append(f"| {L} | {ag} | {a.n} | {a.observed:.1%} / {a.expected:.1%} | {p4(a.wilcoxon_p)} | {b.observed:.1%} / {b.expected:.1%} | "
                  f"{p4(b.wilcoxon_p)} | {b.above} / {b.below} |")
L_ += ["\nFull tables (both genders, all five measures): `episode_summary.csv`, `episode_novels.csv`, workbook sheets `Episodes_*`.\n",
       "## Robustness of the episode measure (female mentions, variants B–G)\n",
       "| Variant | Language | Authors | Single: observed / random | p | 5+: observed / random | p |", "|---|---|---|---|---:|---|---:|"]
weak = []
for v in eb.VARIANTS:
    for L in eb.LANGS:
        for ag in ("male", "female"):
            g = rob[(rob.variant == v) & (rob.language == L) & (rob.author_gender == ag)].set_index("measure")
            a, b = g.loc["mentions_single"], g.loc["mentions_5plus"]
            for mname, r in (("single", a), ("5+", b)):
                if not (r.wilcoxon_p < .05):
                    weak.append(f"{v} · {L} · {ag}-authored · {mname}: p = {p4(r.wilcoxon_p)} (observed {r.observed:.1%}, random {r.expected:.1%}, n = {r.n})")
            L_.append(f"| {v} | {L} | {ag} | {a.observed:.1%} / {a.expected:.1%} | {p4(a.wilcoxon_p)} | {b.observed:.1%} / {b.expected:.1%} | {p4(b.wilcoxon_p)} |")
L_ += ["", "**Groups with p ≥ .05:** " + ("none." if not weak else ""), *[f"- {w_}" for w_ in weak], "",
       "Variant definitions are the pipeline's own; their sequences reproduce the transition counts in `results.pkl` "
       f"for all {len(vc)} variant × language × author cells (`variant_check.csv`).\n",
       "## Enclave measure against random order\n",
       "| Set | Author contrast p: observed → excess | Median contrast: observed → excess | Share accounted for by random order |",
       "|---|---|---|---|"]
for r in et.itertuples():
    sh = "n/a (no observed contrast)" if pd.isna(r.share_accounted_for) else f"{r.share_accounted_for:.0%}"
    L_.append(f"| {r.set} | {p4(r.MW_author_p_observed)} → {p4(r.MW_author_p_excess)} | {r.contrast_median_observed:+.3f} → "
              f"{r.contrast_median_excess:+.3f} | {sh} |")
pr = et[et.set == "pooled"].iloc[0]
L_ += [f"\nPooled clustering against equality (Wilcoxon vs 0): observed p = {p4(pr.wilcoxon0_all_p_observed)}, excess p = {p4(pr.wilcoxon0_all_p_excess)}.\n",
       "## Figures\n",
       "- `fig1_female_share` (RQ1), `fig2_entry_persistence` (RQ2), `fig3_chapter_vs_random` (RQ3), `fig4_episodes_vs_random` (RQ3); PNG 300 dpi and PDF.",
       "- Figure 2 drops novels whose entry or persistence is 0 or 1: "
       + (", ".join(f"`{r.item}` ({r.value.replace('dropped: ', '')})" for r in notes[notes.figure == "fig2"].itertuples()) or "none") + ".",
       "- Figure 3 (`m_le_territoire_ch13`), mean episode lengths: "
       + "; ".join(f"{r.item}: {r.value}" for r in notes[notes.figure == "fig3"].itertuples()) + ".", ""]
open(f"{OUT}/v5_r2_log.md", "w").write("\n".join(L_) + "\n")
shutil.rmtree(tmp)
print("done", file=sys.stderr)
