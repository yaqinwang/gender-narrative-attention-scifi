#!/usr/bin/env bash
# Regenerate every result of the DSH paper from the frozen v6 data, in order. Run from the repository root.
#   bash code/submission/reproduce_all.sh
# Writes every result into the results folders named below.
# Environment of record: Python 3.13.18, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1, statsmodels 0.15.0,
# matplotlib 3.11.2, openpyxl 3.1.5; Figures 1-2 also need playwright with Chromium and the fonts Liberation
# Sans/Serif and Noto Sans/Serif CJK SC.
set -euo pipefail
# Inputs: the public data files in data/public (defaults below).
DATA=${DATA:-data/public/gendered_subjects_v6_public.zip}
GAZ=${GAZ:-data/public/gazetteer_v7_public.xlsx}
CLOG=${CLOG:-data/public/corrections_log_v6_public.csv}
step() { echo; echo "== $*"; }

step "1. Analysis of record: RQ1-RQ3, mention-level models, episodes (results/v6)"
python code/06_analysis/run_v5_r2.py "$DATA" "$GAZ" "$CLOG" results/v6
step "2. RQ1 across languages (Table 3 note, S1.B)"
python code/v6/rq1_pooled.py "$DATA" results/v6/results.pkl results/v6_rq1_pooled
step "3. Main-text RQ1 and RQ2 with novels as units (Tables 3 and 5)"
python code/v6/familiar_stats.py "$DATA" results/v6/results.pkl results/v6_familiar
step "4. Entry at novel level and inertia across languages (Section 3.2)"
python code/v6/entry_inertia_tests.py results/v6_familiar results/v6_entry_inertia
step "5. Episode survival curves (Figure 5 inputs)"
python code/v6/fig5_episode_survival.py "$DATA" results/v6/episode_novels.csv results/v6_fig5
step "6. One random-order simulation for persistence and episodes (Tables 4 and 6, Figure 5)"
python code/v6/single_shuffle.py "$DATA" results/v6 results/v6_fig5 results/v6_single_shuffle
step "6b. Figures 4 and 5 drawn from the single simulation (check copies; the paper's Figure 4 is step 8)"
python code/v6/single_shuffle_figures.py results/v6/results.pkl results/v6_single_shuffle
step "7. Figure 3"
python code/v6/fig3_female_share_labelled.py "$DATA" results/v6/results.pkl results/v6_fig3_labelled
step "8. Figure 4"
python code/v6/fig4_entry_persistence_no_inertia.py results/v6/results.pkl results/v6_fig4_no_inertia
step "9. Figures 1 and 2"
python code/v6/fig_methods_split.py "$DATA" results/v6_fig1_fig2_r2
step "9b. Example chapter against 1,000 shuffles (Section 3.3, first paragraph)"
python code/v6/chapter_example_shuffles.py results/v6_fig1_fig2_r2/fig_methods_values.json results/v6_chapter_example
step "10. Corpus tables (Table 2; per-novel counts of Supplementary Table S6)"
python code/v6/corpus_tables.py "$DATA" results/v6_corpus
step "11. Supplementary tables S1-S6"
python code/v6/build_supplement_r4.py "$DATA" results/paper_v6/supplementary
echo; echo "Done."
