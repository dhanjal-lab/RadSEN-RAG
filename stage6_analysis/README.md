# Stage 6: Analysis (Level 1, CPU)

Run from the repository root. Everything reads shipped files.

| Script | Purpose | Output |
|---|---|---|
| `05_build_final_tables.py` | Builds the final score sheet (NF4 judge on the shipped text, NLP rule H, Faithfulness/Relevance on the stored contexts; Llama-3.1-8B few-shot Faithfulness from the rebuilt contexts because no stored list exists) and Tables 4, S3, S6 (second judge against the final scores, Spearman and quadratic-weighted kappa on scores rounded to integers) and S7, the overall scores and the input of Figures 4 and 5. | `data/evaluation/final/`, `data/tables_figures/` |
| `check_manuscript_numbers.py` | Recomputes numbers of the manuscript (corpus and benchmark counts, overall scores and CIs, prompting effects, retrieval cells) and prints MATCH / MISMATCH; lists claims that cannot be checked from shipped files. Exit status 1 if any MISMATCH. | stdout |
| `01_tables.py` | Prints the shipped table files in `data/tables_figures/`. It does not recompute them. | stdout |
| `02_figures.py` | Figures 1, 3, 4, 5 and S1 (PNG at 300 dpi, Figure 5 at 250 dpi, and SVG) from `data/evaluation/final/master_qa_pairs_all_10_metrics_final.csv` and (Figure 3) `data/tables_figures/retrieval_recall_ci.csv`. Figure 2 is a hand-drawn vector graphic. | `figures/` |
| `03_overall_score_bootstrap.py` | Overall score (min-max across the 15 models within a condition over Correctness, Completeness, Hallucination, BERTScore, METEOR, ROUGE-L) and paired bootstrap CIs for Qwen − Gemma3 and Qwen − Llama4 (seed 2026, 1,000 resamples over the 147 `Question_Number`s). `--nlp_variant recomputed_all` uses NLP metrics recomputed from the shipped text for every answer; `raw_replaced` or `excluded` handle only the 230 zero-scored answers. | `data/tables_figures/overall_composite_<condition>_<variant>.csv` |
| `04_attribution.py` | Citation rates (any marker, "Source n", valid n) with the single Methods marker set, for the 12 instruction-tuned models; empty answers excluded from the denominators. Note that the RAG prompts instruct the model to cite "Source n" and the few-shot examples show it, so the closed-book comparison partly measures instruction compliance. "Valid" only means 1 ≤ n ≤ 10. | stdout, `data/tables_figures/attribution_analysis_summary.csv` |
| `04_attribution_condition_specific.py`, `04_attribution_alt_patterns.py` | Alternative marker sets, kept for comparison. | stdout |
| `06_portal_plots.py` | The five benchmark plots of the portal from the final score sheet: `python stage6_analysis/06_portal_plots.py . stage7_portal/backend/api/assets/plots` | `stage7_portal/backend/api/assets/plots/*.png` |

The retrieval statistics are computed by `../stage3_retrieval_eval/01_recall_ci_from_hits.py`.
