# Reproducing RadSEN-RAG

Three levels, from cheapest to full. Level 1 needs only Python and the files in this repository.

## Environment
```bash
conda env create -f environment.yml && conda activate radsen-rag     # or: pip install -r requirements.txt
```
Python 3.9 to 3.10 (the Level-1 and Level-2 runs on the authors' server used Python 3.9.21, PyTorch 2.5.1, transformers 4.46.1, bitsandbytes 0.48.2, accelerate 1.2.1, one NVIDIA L40S). Level 1 uses `pandas`, `numpy`, `pyyaml`, `scipy`, `matplotlib`, `tabulate`. Level 2 also needs `nltk` data (`wordnet`, `punkt`), downloaded at first use.

## Level 1: recompute the paper's results from the shipped data (CPU, minutes)
Run from the repository root.

| Result | Command | Reads | Writes |
|---|---|---|---|
| Final score sheet and Tables 4, S3, S6, S7 (from the shipped per-answer judge, NLP and Faithfulness/Relevance scores) | `python stage6_analysis/05_build_final_tables.py` | `data/evaluation/uniform/`, `data/evaluation/final/` | `data/evaluation/final/master_qa_pairs_final_6615.csv`, `data/tables_figures/table_4_model_leaderboard.csv`, `table_s3_*`, `table_s6_*`, `table_s7_*`, `overall_composite_final.csv` |
| Numbers of the paper recomputed from shipped files (claims are typed in the script beside their source sentence) | `python stage6_analysis/check_manuscript_numbers.py` | `data/` | prints claimed value, computed value, MATCH/MISMATCH; lists what cannot be checked. Exit status 1 if any MISMATCH |
| Tables 2–4, S2, S3, S7 (displays the shipped table files; it does not recompute them) | `python stage6_analysis/01_tables.py` | `data/tables_figures/` | stdout |
| Overall score, bootstrap CIs (seed 2026, 1,000 resamples) | `python stage6_analysis/03_overall_score_bootstrap.py --condition few_shot` (and `zero_shot`) | `data/evaluation/final/master_qa_pairs_final_6615.csv` (default; the v18 sheet `data/evaluation/master_qa_pairs_reported_metrics.csv` via `--input_qa`) | stdout, `data/tables_figures/overall_composite_<condition>_<variant>.csv`. `--nlp_variant recomputed_all` (NLP metrics recomputed from the shipped text for all 6,615 answers), `raw_replaced` or `excluded` (the 230 zero-scored answers) repeat the analysis (reads `data/evaluation/extras/master_qa_pairs_all_metrics_r28.csv`) |
| Citation rates | `python stage6_analysis/04_attribution.py` | `data/evaluation/master_qa_pairs_reported_metrics.csv` | `data/tables_figures/attribution_analysis_summary.csv` |
| Table 3, S4, S5: recall@k with CIs and paired contrasts from the measured per-question hits (seed 2026, 1,000 resamples) | `python stage3_retrieval_eval/01_recall_ci_from_hits.py` | `data/retrieval/measured_hits/*_hits_per_question.csv` | `data/tables_figures/table_3_measured.csv`, `table_s4_alpha_grid_measured.csv`, `table_s5_paired_contrasts.csv`, `retrieval_recall_ci.csv` |
| Figures 1, 3, 4, 5, S1 (run the retrieval script above first for Figure 3) | `python stage6_analysis/02_figures.py --out figures` | `data/tables_figures/retrieval_recall_ci.csv`, `data/evaluation/final/master_qa_pairs_all_10_metrics_final.csv` | `figures/` (PNG and SVG) |

Figure 2 (retrieval schematic) is a hand-drawn vector graphic (`figures/figure_2_retrieval_schematic.svg`); Figure 6 is a screenshot of the portal. Regenerated SVG files differ from the shipped ones only in the metadata line.

## Release check
The release candidate was extracted into a clean directory on the authors' server and all Level-1 commands were run: checksums verified, all numbers MATCH, composite scores and CIs identical, Figure PNGs regenerated; `stage5_evaluation/01_nlp_metrics.py` on `data/generation/few_shot/Qwen_Qwen2.5-7B-Instruct.csv` reproduces the raw-text metrics of `master_qa_pairs_all_metrics_r28.csv` (ROUGE-L and BERTScore exactly; BLEU and METEOR after a lower-casing fix made in the final commit).

## Level 2: re-score the shipped answers (GPU)
The 45 answer files in `data/generation/` are the answers that were evaluated. Scoring them again needs a GPU (16 GB is enough for the 7B judge in 4-bit) and the Hugging Face models:
```bash
python stage5_evaluation/01_nlp_metrics.py --candidate_csv data/generation/few_shot/Qwen_Qwen2.5-7B-Instruct.csv     # ROUGE-L, BLEU, METEOR, BERTScore
python stage5_evaluation/02_llm_judge.py   --candidate_csv data/generation/few_shot/Qwen_Qwen2.5-7B-Instruct.csv     # Correctness, Completeness, Alignment, Hallucination
python stage5_evaluation/06_evaluation_context_metrics_r24.py                                                         # Faithfulness, Relevance (reads data/generation/contexts_used_final.csv)
```
The judge uses Qwen2.5-7B-Instruct (4-bit NF4); the prompts are in `prompts/`. The scores in the shipped sheets were produced by `legacy/run_evaluation_closedbook_v2.py` (called by `provenance_scripts/evaluate_r19.py`); `02_llm_judge.py` is a cleaner re-implementation with the same prompts, system message, decoding (greedy, 20 new tokens) and number parser as the final scoring run; it was not re-run end to end after this harmonisation, so the last digit may differ. A second judge (Phi-4 via Ollama) is in `stage5_evaluation/second_judge_scores_r28_variantA.csv`. The Faithfulness and Relevance scripts use greedy decoding and a fixed seed. A 50-row repeat check (`stage5_evaluation/reproducibility_50_rows.csv`) agreed exactly in only 68% (Faithfulness) and 82% (Relevance) of rows, so expect differences in the second decimal; the original sheets were produced on one NVIDIA L40S with PyTorch 2.5.1.

## Level 3: rebuild the corpus, indices and answers (GPU, downloads, days)
1. **Corpus** (`stage1_corpus/`): downloads the records through NCBI E-utilities. The 5,432 indexed documents (`data/corpus/indexed_documents_5432.csv`) are not a subset of the 7,301 search records (`records_7301.csv`); about 28% of the indexed PMC articles are not in the open-access subset. The corpus text is not redistributed. The chunk IDs in the shipped data (`PMC..._0002`) come from the authors' chunker, not from `stage1_corpus/06_chunk_text.py`, so a rebuilt corpus will not carry the same IDs. Records may have changed or been withdrawn since 2025.
2. **Indices** (`stage2_indexing/`): BM25 (`k1 = 1.5`, `b = 0.75`) and a BGE-base FAISS `IndexFlatIP`. The indices are rebuilt, not shipped.
3. **Retrieval evaluation** (`stage3_retrieval_eval/10_run_retrieval_all_configs_LEVEL3.py`): Recall@k, the α grid and the chunk-size comparison, with the indices under `RADSENRAG_WORKSPACE`. Multi-query and cross-encoder: `provenance_scripts/run_multiquery_and_crossencoder_r29.py` (needs an Ollama server for the rewrites).
4. **Generation** (`stage4_generation/`): closed-book, zero-shot and few-shot answers. Models are listed in `configs/models.yaml` (Ollama for Gemma3-27B, GPT-OSS-120B, Llama4 and Llama-3.1-8B; Hugging Face for the others). The RAG scripts need `--context_file`; they do not retrieve. Sampling uses temperature 0.1–0.2, so regenerated answers will differ from the shipped ones; the shipped answers are the ones all results are based on. The settings of each answer set are in `data/tables_figures/table_s2_settings_per_set.csv` and `data/generation/settings_audit_45_answer_files.csv` (the `settings` text inside the answer CSVs is unreliable); `PROVENANCE.md` states which scripts and rounds produced which sets.

## What is not in this repository
Corpus text, FAISS and BM25 indices, model weights, and the per-run retrieval logs of the 20 answer sets that were not regenerated (their contexts were rebuilt from the retrieval code; see `data/generation/README.md`).

## Checksums
`md5sum -c checksums.md5` verifies every shipped file.
