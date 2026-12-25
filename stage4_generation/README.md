# Stage 4: Answer Generation Pipelines

This stage implements the closed-book, zero-shot RAG, and few-shot RAG generation pipelines across the benchmark models.

## Pipeline Architecture

1. **`01_closed_book.py`**:
   - Generates answers without retrieved context documents.
   - Evaluates internal parameterized biomedical knowledge.
   - Output directory: `data/generation/closed_book/`

2. **`02_rag_zero_shot.py`**:
   - Generates answers conditioned on retrieved context passages using the zero-shot RAG prompt template. **It does not retrieve**: `--context_file` (JSON `{question_number: [passages in rank order]}`) is required. Build it with the Stage-2 indices and the production retriever; the chunk IDs used for the paper are in `data/generation/contexts_used_final.csv`.
   - Output directory: `data/generation/zero_shot/`

3. **`03_rag_few_shot.py`**:
   - Same as above, with the two few-shot exemplars (benchmark questions 1 and 3, answers truncated). Requires `--context_file`. Note that these two questions are also scored (their results are reported with and without them).
   - Output directory: `data/generation/few_shot/`

4. **`provenance_scripts/regenerate_instruction_preserving_r19.py`** (Authoritative Prompt-Fitting Regeneration):
   - Implements the instruction-preserving context budget policy.
   - **Assembly Hierarchy**:
     1. System / Task Instructions (fixed skeleton)
     2. Few-shot exemplar pairs (few-shot condition only; fixed skeleton)
     3. Whole retrieved passages in rank order (`Source 1`, `Source 2`, ...)
     4. User Question (fixed skeleton)
     5. Answer Cue (`Answer:` / assistant token; fixed skeleton)
   - **Context Budget Rule**:
     $$\text{Token Budget} = \text{Context Window} - \text{max\_new\_tokens}$$
     - Instruct models: `max_new_tokens = 512`
     - Specialized biomedical models (retrieval runs): `max_new_tokens = 300`
     - Specialized biomedical models (closed-book runs): `max_tokens = 400`
   - **Whole Passage Dropping**:
     - System prompts, few-shot examples, questions, and cues are never cut.
     - When prompt tokens exceed the budget, complete passages are dropped starting from the lowest-ranked candidate ($m, m-1, \dots, 1$) until the prompt fits within budget.
   - **Phase 2 Fallback**:
     - If not even one whole passage fits, the policy includes the top $N$ tokens of the top-ranked passage (Source 1) to saturate the remaining budget.
   - **Enforcement**:
     - Guarantees `fits_context = 1` across 100% of rows without mid-passage cutting or head/tail window slicing.

5. **`provenance_scripts/03_regenerate_production_retriever_r25.py`** (Round 25 Production-Retrieved Regeneration):
   - Re-generates the 10 prompt-fitted sets using chunk IDs obtained directly from the production retriever (`retrieved_chunk_ids_r25.csv`).
   - Sourced with exact candidate depth $k \times 2 = 20$ per retriever and Table S2 $\alpha$ values ($\alpha=0.2$ for Bio-Medical-Llama-3-8B, BioGPT-PubMedQA, BioGPT-Large ZS; $\alpha=0.5$ for BioGPT-Large FS, BioMedLM, DeepSeek-LLM-7B).
   - 100% of rows have `fits_context = 1` under instruction-preserving prompt fitting.

> [!NOTE]
> **Context Document Lineage & Chunk Provenance**:
> - For the 10 regenerated sets (Bio-Medical-Llama-3-8B, BioGPT-Large, BioGPT-PubMedQA, DeepSeek-LLM-7B, BioMedLM), the chunk IDs are generated directly by calling the production hybrid retriever (`retrieved_chunk_ids_r25.csv`).
> - For the other 20 retrieval-augmented sets, per-run chunk logs were not kept in earlier rounds; their context chunk IDs are reconstructed directly from the retrieval code using the exact Table S2 settings (candidate pool depth $k \times 2 = 20$, 2,000-char chunks, 94,047 corpus index).

## Legacy Scripts

Historical exploratory scripts and round-specific benchmark generators are preserved in `legacy/`:
- `legacy/07_generate_fewshot_zeroshot.py`
- `legacy/08_generate_remaining_fewshot.py`
- `legacy/09_generate_remaining_specialized.py`
- `legacy/11_generate_ollama_hf_mixed.py`
- `legacy/run_generation_closedbook_round6.py`
- `legacy/run_generation_closedbook_v2.py`
- `legacy/run_generation_rerun_round4.py`

Quantisation: `02_rag_zero_shot.py` and `03_rag_few_shot.py` load the six models listed in `FP4_RAG_MODELS` with FP4, as in the runs that produced the shipped answers, and other Hugging Face models with NF4; `01_closed_book.py` uses NF4 (see `../PROVENANCE.md`).
