# data/tables_figures

Table and figure source files of manuscript v19 (the manuscript v18 values come from `../evaluation/master_qa_pairs_reported_metrics.csv`).

**Retrieval (Table 3, S4, S5):** written here by `stage3_retrieval_eval/01_recall_ci_from_hits.py` from measured hits: `table_3_measured.csv`, `table_s4_alpha_grid_measured.csv`, `table_s5_paired_contrasts.csv`, `retrieval_recall_ci.csv`. Run it to create them. The v18 Table 3 could not be reproduced and its files were removed (`../../PROVENANCE.md`).

**Second judge (`table_s6_second_judge_*.csv`):** recomputed from `stage5_evaluation/second_judge_scores_r28_variantA.csv` (unparsed ratings dropped, not scored 1.0). The first-judge name in these files is Qwen2.5-7B-Instruct.

**Scores (Tables 4, S3, S6, S7, `overall_composite_final.csv`):** written here by `stage6_analysis/05_build_final_tables.py` from the final score sheet (NF4 judge, NLP rule H, Faithfulness/Relevance on the stored contexts; `../../PROVENANCE.md`). The manuscript v18 values come from `../evaluation/master_qa_pairs_reported_metrics.csv`.

Other files: `table_1_model_overview.csv`, `table_2_corpus_composition.csv`, `table_4_model_leaderboard.csv`, `table_s2_settings_per_set.csv` (the `settings` text inside the answer CSVs is unreliable; see `../generation/settings_audit_45_answer_files.csv`), `table_s3_auxiliary_metrics.csv`, `table_s7_auxiliary_context_metrics.csv`, `attribution_analysis_summary.csv`, `latency_benchmark_*.csv`.
