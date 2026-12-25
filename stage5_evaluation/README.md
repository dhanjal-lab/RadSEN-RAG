# Stage 5: Evaluation

Level 2 (needs a GPU and the Hugging Face models). The reported scores are already shipped in `data/evaluation/`; these scripts re-score answers.

| File | Purpose |
|---|---|
| `01_nlp_metrics.py` | BERTScore (`lang="en"`, raw F1), ROUGE-L, BLEU, METEOR for one answer file in `data/generation/` (column `answer` or `Generated_Answer`). The shipped sheets were produced by `legacy/run_evaluation_closedbook_v2.py`; this script is a cleaner version and may differ in small details (tokenisation, lower-casing). |
| `02_llm_judge.py` | Qwen2.5-7B-Instruct judge (4-bit NF4): Correctness, Completeness, Hallucination (and Alignment) against the reference answer. The shipped scores come from `legacy/run_evaluation_closedbook_v2.py` (system prompt "Strict Evaluator.", 20 new tokens, first number in the output, fallback 1.0, empty answer = 1.0); this script uses a different system prompt, 32 new tokens and clamping, so values can differ. Raw judge outputs were not kept, so judge parse failures in the shipped sheets cannot be counted. |
| `06_evaluation_context_metrics_r24.py` | Faithfulness and Relevance (RAGAS-style prompts, greedy decoding, seed 2026, one evaluator for all 30 retrieval-augmented sets). Reads `data/generation/contexts_used_final.csv` and needs `all_chunks.parquet` (not shipped; set `CHUNKS_PARQUET`). Writes to `out_context_metrics/`. A 50-row repeat agreed exactly in 68% (Faithfulness) and 82% (Relevance) of rows (`reproducibility_50_rows.csv`). |
| `second_judge_scores_r28_variantA.csv` | Phi-4 second judge (Ollama, 256 new tokens, temperature 0.01, seed 2026) on 4 models × 3 conditions × 147 questions: Qwen2.5-7B-Instruct, Gemma3-27B, Llama4, GPT-OSS-120B. Parse rates 96.3% (Correctness), 99.9% (Completeness), 96.0% (Hallucination); unparsed ratings are empty. |
| `judge_reproducibility_585_summary.csv`, `judge_determinism_585_run1_vs_run2.csv` | re-judging of 585 answers (13 per set) through Ollama: agreement with the reported scores and run-to-run agreement; see `../PROVENANCE.md` |
| `table_s6_second_judge_*_r28.csv` | agreement (Spearman, quadratic-weighted κ), rankings and the self-preference check computed from that file |

Scripts that produced specific data sets in the authors' workspace are in `../provenance_scripts/`.
