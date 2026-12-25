# Provenance scripts (authors' workspace; not runnable as shipped)

These are the scripts that produced specific answer sets and score files in the paper, kept unchanged so that the origin of the data can be inspected. They read and write paths of the authors' server (`WORKSPACE_DIR`, `analysis/...`, `documentation/pull/...`), need the unshipped corpus-derived indices (`all_chunks.parquet`, BM25, FAISS) and, for most, a GPU or an Ollama server. Comments that mention "Section N of server_doubtsNN.md" refer to internal task lists that are not part of this release.

| Script | Produced |
|---|---|
| `regenerate_instruction_preserving_r19.py` | first regeneration of the 10 prompt-fitted answer sets (superseded by the r25 run) |
| `03_regenerate_production_retriever_r25.py` | the 10 regenerated answer sets in `data/generation/` (`source = regenerated_r25`) |
| `evaluate_r19.py`, `05_rescore_context_metrics.py`, `04_check_reproducibility_context_metrics.py` | rescoring of the regenerated sets and the 50-row repeat check (`stage5_evaluation/reproducibility_50_rows.csv`) |
| `run_second_judge.py` | the first Phi-4 run (20 new tokens; removed because most ratings did not parse) |
| `run_second_judge_r28_variantA.py` | `stage5_evaluation/second_judge_scores_r28_variantA.csv` (256 new tokens, seed 2026) |
| `analyze_zeroed_nlp_rows_r28.py` | `data/evaluation/extras/master_qa_pairs_all_metrics_r28.csv`, `data/evaluation/extras/nlp_zero_scored_230_audit.csv` (the first version of this table was superseded), `overall_composite_three_ways.csv`, chat-template census |
| `gold_chunk_id_mapping_r28.py` | `data/retrieval/measured_hits/gold_chunk_id_mapping.csv` |
| `faithfulness_relevance_audit_r28.py` | `data/generation/contexts_used_final.csv` and a second 50-row Faithfulness/Relevance repeat |

`historical/`: unmodified copies (paths scrubbed) of the authors' workspace scripts: production XML-to-text and chunker, `patch_nlp.py` (refusal and gibberish zeroing of NLP metrics), `results_plottnig.py` and `01_generate_boxplots.py` (historical scoring and plotting), `evaluate_r14.py`, `03_evaluate_10_sets_r25.py`, reference-answer drafting (`generate_answers_abomb.py`), multi-query, reranker, ensemble and traceability scripts, and the generation scripts of Table S2. `round33/`: the scripts of the GPU re-scoring (judge re-run on all 6,615 answers, hypothesis tests, Faithfulness and Relevance rescoring, chunker and index equivalence). The scripts that produced the other answer sets are in `legacy/`; the judge used for the reported scores is `legacy/run_evaluation_closedbook_v2.py`.

Note: the first line of `historical/generate_answers_abomb.py` had a stray character (`/`) in the server copy; it was removed so that the file parses. Nothing else was changed.
