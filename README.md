# Data and code: *Was she a phantom of delight?*

Data and code for the article *Was she a phantom of delight? A quantitative study of gender and narrative attention
in Chinese, English and French science fiction* (Wang, submitted to *Digital Scholarship in the Humanities*).
Every table, figure and number in the article's Results (Section 3) and Supplementary Tables S1–S6 can be
regenerated from the files here.

## Contents

| Path | What it is |
|---|---|
| `data/public/gendered_subjects_v6_public.zip` | One row per grammatical-subject mention extracted from the 49 works (144,931 rows); see the data dictionary below |
| `data/public/gazetteer_v7_public.xlsx` | The character-name gazetteer with the gender coding decisions (sheets `Review_queue`, `Review_round2`, `Name_inventory`), the hand-annotated precision sample (`Token_sample`) and token-level overrides |
| `data/public/corrections_log_v6_public.csv` | Every mention whose code changed during validation (3,649), with the source of the change |
| `data/public/checksums.txt` | SHA-256 of the three files |
| `data/metadata/novels_v6.csv` | Author, title, award, word tokens, chapters analysed and gendered subjects for each work (Supplementary Table S6) |
| `supplementary/DSH_supplementary_tables_v6_r5.xlsx` | Supplementary Tables S1–S6 as submitted with the article |
| `code/submission/reproduce_all.sh` | Runs the whole analysis in order |
| `code/06_analysis/`, `code/v6/` | The analysis and figure scripts it calls |

## What is not included, and why

The 49 works are in copyright. The release therefore contains no text from them: no chapter texts, no parses, and no
sentences, except the sentences shown in Figure 1 of the article (column `sentence`, empty in every other row). Verb
and object columns were also removed. The steps from the texts to the data file (parsing with UDPipe 2, subject
extraction, name coding; Sections 2.2–2.3 of the article) cannot be rerun without the texts and are not included.
The word-token counts in `data/metadata/novels_v6.csv` were counted from the texts.

## Reproducing the results

```
pip install pandas==3.0.5 numpy==2.5.3 scipy==1.18.1 statsmodels==0.15.0 matplotlib==3.11.2 openpyxl==3.1.5 playwright
playwright install chromium       # Figures 1 and 2 only; they also need the fonts Liberation Sans/Serif and Noto Sans/Serif CJK SC
bash code/submission/reproduce_all.sh
```

Run from the repository root with Python 3.13. This takes about four minutes and writes every result into
`results/`. All random-order baselines use fixed seeds (20261023), so the numbers are exact. A run from these files
was checked against the results of record, computed from the full data file: every number is identical (differences
below 1e-14 in some mention-level models); only the input file name and checksum recorded in some logs differ.

## Where each result comes from

| Article | Script | Output |
|---|---|---|
| Table 1 (chapters), Table 2, counts in Sections 2.2 and 2.4 | `code/v6/corpus_tables.py` | `results/v6_corpus/` |
| Table 1 (word tokens), Table S6 | `data/metadata/novels_v6.csv` | `results/paper_v6/supplementary/`, sheet S6 |
| Figures 1 and 2 | `code/v6/fig_methods_split.py` | `results/v6_fig1_fig2_r2/` |
| Table 3, regression across languages (Section 3.1) | `code/v6/familiar_stats.py` | `results/v6_familiar/` |
| Figure 3 | `code/v6/fig3_female_share_labelled.py` | `results/v6_fig3_labelled/` |
| Table 4: transitions, entry, persistence | `code/06_analysis/run_v5_r2.py` | `results/v6/results.pkl` |
| Table 4: persistence under random order; Table 6 | `code/v6/single_shuffle.py` | `results/v6_single_shuffle/` |
| Entry between novels; inertia across languages (Section 3.2) | `code/v6/entry_inertia_tests.py` | `results/v6_entry_inertia/` |
| Figure 4 | `code/v6/fig4_entry_persistence_no_inertia.py` | `results/v6_fig4_no_inertia/` |
| Table 5 (the Chinese row excludes 未亡日) | `code/v6/familiar_stats.py` | `results/v6_familiar/rq2_or_table.csv` |
| Example chapter against 1,000 shuffles (Section 3.3) | `code/v6/chapter_example_shuffles.py` | `results/v6_chapter_example/` |
| Figure 5 | `code/v6/fig5_episode_survival.py` | `results/v6_fig5/` |
| Supplementary Tables S1–S6 | `code/v6/build_supplement_r4.py` | `results/paper_v6/supplementary/` |

The regenerated workbook carries the same values as `supplementary/DSH_supplementary_tables_v6_r5.xlsx`; the
submitted copy differs only in its sheet notes (title, file references and wording).

Some scripts carry internal version names (`v5_r2`, `r4`) from the development of the analysis; the data analysed
here are version 6 throughout.

## Data dictionary: `gendered_subjects_v6_public.csv`

| Column | Meaning |
|---|---|
| `novel` | Work ID (see `data/metadata/novels_v6.csv`) |
| `chapter_file` | Chapter ID; sequences never cross chapter boundaries |
| `language`, `author_gender` | `chinese` / `english` / `french`; `female` / `male` |
| `sent_id`, `token_id` | Sentence number within the chapter and token number within the sentence (UDPipe tokenisation) |
| `subject_form`, `subject_lemma`, `subject_upos`, `subject_deprel` | The subject token as parsed (UD 2.15) |
| `subject_span` | The subject with its name parts rejoined (e.g. 沈天心), used to look names up in the gazetteer |
| `subject_type` | `PRON_3SG_F`, `PRON_3SG_M` or `PROPN` |
| `pronoun_gender` | Gender of the pronoun form; empty for names |
| `sentence` | Empty, except for the three sentences of Figure 1 |
| `expletive_reason` | Empty (impersonal French *il* was removed at extraction) |
| `gender`, `gender_orig` | Code before validation |
| `gender_source` | `pronoun` or `name` |
| `dialogue_status`, `in_dialogue` | Whether the mention is in quoted dialogue (used by a robustness check in the supplement) |
| `name_conflict` | The name had conflicting codes in the first pass |
| `gender_final` | **Final code used in the article**: `F`, `M`, `EXCLUDE` (not a character) or `NB` (non-binary) |
| `correction_source`, `changed` | Why and whether `gender_final` differs from `gender_orig` |
| `gender_prev_pass`, `v6_origin` | Code in the previous data version; whether the row comes from the v5 parse or the v6 re-parse |

The analysis uses the mentions with `gender_final` F or M (143,144). For the sentence sequences, the first such
mention of each sentence is used, in `chapter_file` and `sent_id` order.

## Licence and citation

A licence will be added. If you use these data or code, please cite the article above.
