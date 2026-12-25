# Auxiliary & Context-Based Evaluation Metrics

This folder archives evaluation metrics that were computed during benchmarking but excluded from primary publication reporting in accordance with editorial guidance:

## Metrics Included
1. **Faithfulness (0.0 – 1.0):** Measures the degree to which generated claims are directly entailed by retrieved context passages. Strictly undefined / NA for closed-book baselines (which omit retrieved context).
2. **Relevance (0.0 – 1.0):** Measures the semantic relevance of retrieved context passages to the question.
3. **Alignment (1.0 – 10.0):** Measures structural and stylistic alignment with institutional reporting conventions.

## Primary Publication Metrics
The 7 definitive metrics reported in the manuscript are:
- Classical Lexical & Semantic NLP Metrics: **BERTScore (roberta-large)**, **ROUGE-L**, **BLEU**, and **METEOR**.
- Clinical Reasoning Dimensions: **Correctness (1–10)**, **Completeness (1–10)**, and **Freedom from Hallucination (1–10)**.

The primary sheets containing only the 7 reported metrics are located in `data/evaluation/`.

## Files added in the final release
- `master_qa_pairs_all_metrics_r28.csv`: the full score sheet with, for the 230 answers whose BERTScore, ROUGE-L, BLEU and METEOR are exactly 0 in the reported sheet (mostly refusals, applied by a post-hoc patch to the original sets only), the recomputed raw metrics in `*_raw` columns and the flag `nlp_zeroed_in_r27`. The reported columns are unchanged.
- `nlp_zero_scored_230_audit.csv`: the 230 rows with an answer excerpt, whether the text is empty, whether a refusal phrase matched, and the identified cause (refusal-pattern patch 222, gibberish/error patch 6, empty answer 2).
- `nlp_rules_side_by_side.csv`: per-set means of the four NLP metrics as reported, on raw text (rule R) and on normalised text (rule N, generated answer only; sensitivity analysis).
- `nlp_metrics_normalised_vs_reported_means.csv`: round-29 comparison of reported, raw and normalised means.
- `overall_composite_three_ways.csv`: overall scores as scored, with raw values substituted, and with the 230 answers excluded (see `stage6_analysis/03_overall_score_bootstrap.py --nlp_variant`).

## Superseded files (manuscript v18 / round-28 basis; do not use as the final scores)
`master_qa_pairs_all_10_metrics.csv` and `master_scores_summary_all_10_metrics.csv` (the v18 sheet), `context_metrics_means.csv` and `figure_5_six_panel_data.csv` (v18 Faithfulness/Relevance means) and `master_qa_pairs_all_metrics_r28.csv` (v18 judge scores with recomputed raw NLP metrics; still used as the source of the raw NLP columns by the `--nlp_variant` sensitivity options) are kept for provenance. The final scores are in `../final/master_qa_pairs_final_6615.csv`.
