# Stage 3: Retrieval evaluation

Paper-level hit: at least one retrieved chunk comes from a gold paper (`relevant_pmids`). Hybrid score: per-query min-max over the candidate pool of each retriever, `α · dense + (1 − α) · BM25`.

| File | What it is |
|---|---|
| `01_recall_ci_from_hits.py` | **Level 1 (CPU, seconds).** Table 3, S4 and S5: recall@k (k = 1, 5, 10, 20, 50, 100), 95% bootstrap CIs and paired contrasts (seed 2026, 1,000 resamples over the 147 questions, shared resamples) from the measured hit vectors. Writes `table_3_measured.csv`, `table_s4_alpha_grid_measured.csv`, `table_s5_paired_contrasts.csv` and `retrieval_recall_ci.csv` to `data/tables_figures/`. |
| `10_run_retrieval_all_configs_LEVEL3.py` | **Level 3 (provenance).** The script that produced the hit vectors from the real indices (500- and 2,000-character chunk tables, BM25 and BGE-base FAISS). Needs files that are not shipped; see its header. Its multi-query and cross-encoder sections only print historical numbers; those two methods were run by `../provenance_scripts/run_multiquery_and_crossencoder_r29.py`. |

The measured data are in `data/retrieval/measured_hits/` (`multiquery_*` and `crossencoder_*` files from round 29 sit next to the main file):
- `retrieval_hits_per_question.csv`: `config, question_number, k, hit, n_gold_papers_in_topk`; 25 configurations × 147 questions × 6 values of k: 500-character BM25, α = 0.6, α = 0.2 and dense; 2,000-character α = 0.0, 0.1, …, 1.0 with the Table 3 candidate pool `max(2k, 40)` (`2000c_single_alpha_*`); and the same α grid with the production candidate pool of 20 per retriever (`2000c_pool20_alpha_*`).
- `gold_chunk_id_mapping.csv`: maps the 585 gold chunk IDs of the benchmark (made with a 500-character chunker, 50-character overlap) to the chunks of the final 2,000-character index (152 identical ID and text; 433 text contained in a longer chunk).

Manuscript v18's Table 3 could not be reproduced; the measured Table 3 replaces it (`PROVENANCE.md`, "Table 3 (measured)"). The embedding model of the 500-character index in these runs has still to be confirmed on the server.

Earlier versions of this folder contained per-question hit vectors that had been generated to match published counts. They were removed because they were not measurements.
