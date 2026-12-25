# RadSEN-RAG: Prompt & Generation Provenance Documentation

## 1. Overview & Purpose
This document provides complete provenance and reproducibility tracking for all 45 evaluated model-condition sets, prompt templates, and evaluation judge prompts in the **RadSEN-RAG** benchmark release.

---

## 2. Provenance of the 30 Retrieval-Augmented Generation Sets

The RadSEN-RAG benchmark evaluates 15 language models across 3 experimental conditions (Closed-Book, Zero-Shot RAG, Few-Shot RAG), yielding 45 total evaluation sets (6,615 question-answer pairs).

For the 30 retrieval-augmented sets (15 models $\times$ 2 conditions: `zero_shot` and `few_shot`), the provenance divides into two distinct subsets:

### 2.1. The 10 Regenerated Sets (Round 25)
To ensure strict context window compliance and prevent prompt truncation across smaller-context and HuggingFace models, 10 sets were regenerated in Round 25 with full chunk logging (`chunk_ids_included` preserved in generation CSVs):
- **Retriever Settings:** Sourced with exact candidate depth $k_{\text{cand}} = \max(2 \times k, 20) = 20$ per retriever from the 94,047 corpus chunk index (2,000-character chunks).
- **Exact Settings per Set:**
  1. `ContactDoctor_Bio-Medical-Llama-3-8B` (zero_shot): $\alpha = 0.2$, $k = 10$, Full Chunks (Mean chunks: 10.0, Paper Hit Rate: 0.4558). Prompt: `rag_zero_shot_round4.txt`.
  2. `ContactDoctor_Bio-Medical-Llama-3-8B` (few_shot): $\alpha = 0.2$, $k = 10$, Full Chunks (Mean chunks: 10.0, Paper Hit Rate: 0.4558). Prompt: `rag_few_shot.txt`.
  3. `deepseek-ai_deepseek-llm-7b-chat` (zero_shot): $\alpha = 0.5$, $k = 10$, Context budget cap 3,584 tokens (Mean chunks: 8.97, Paper Hit Rate: 0.4354). Prompt: `rag_zero_shot.txt`.
  4. `deepseek-ai_deepseek-llm-7b-chat` (few_shot): $\alpha = 0.5$, $k = 10$, Context budget cap 3,584 tokens (Mean chunks: 8.51, Paper Hit Rate: 0.4218). Prompt: `rag_few_shot.txt`.
  5. `microsoft_BioGPT-Large-PubMedQA` (zero_shot): $\alpha = 0.2$, $k = 10$, Context budget cap 1,800 tokens (Mean chunks: 4.85, Paper Hit Rate: 0.3673). Prompt: `rag_zero_shot_round4.txt`.
  6. `microsoft_BioGPT-Large-PubMedQA` (few_shot): $\alpha = 0.2$, $k = 10$, Context budget cap 1,800 tokens (Mean chunks: 4.63, Paper Hit Rate: 0.3673). Prompt: `rag_few_shot_round4.txt`.
  7. `microsoft_BioGPT-Large` (zero_shot): $\alpha = 0.2$, $k = 10$, Context budget cap 1,800 tokens (Mean chunks: 4.85, Paper Hit Rate: 0.3673). Prompt: `rag_zero_shot_round4.txt`.
  8. `microsoft_BioGPT-Large` (few_shot): $\alpha = 0.5$, $k = 3$, Context budget cap 1,800 tokens (Mean chunks: 3.00, Paper Hit Rate: 0.2313). Prompt: `rag_few_shot.txt`.
  9. `stanford-crfm_BioMedLM` (zero_shot): $\alpha = 0.5$, $k = 3$, Context budget cap 800 tokens (Mean chunks: 1.54, Paper Hit Rate: 0.1429). Prompt: `rag_zero_shot.txt`.
  10. `stanford-crfm_BioMedLM` (few_shot): $\alpha = 0.5$, $k = 3$, Context budget cap 800 tokens (Mean chunks: 1.31, Paper Hit Rate: 0.1293). Prompt: `rag_few_shot.txt`.

### 2.2. The 20 Original Runs (Untouched)
The remaining 20 retrieval-augmented sets are 100% byte-identical to the published benchmark runs:
- `Qwen_Qwen2.5-7B-Instruct` (zero_shot, few_shot): $\alpha = 0.5$, $k = 10$, Full Chunks (Mean chunks: 10.0).
- `llama3.1_8b` (zero_shot, few_shot): $\alpha = 0.2$, $k = 10$, Full Chunks (Mean chunks: 10.0).
- `meta-llama_Llama-3.2-3B-Instruct` (zero_shot, few_shot): $\alpha = 0.5$, $k = 10$, Full Chunks (Mean chunks: 10.0).
- `mistralai_Mistral-7B-Instruct-v0.3` (zero_shot, few_shot): $\alpha = 0.5$, $k = 10$, Full Chunks (Mean chunks: 10.0).
- `deepseek-ai_deepseek-coder-6.7b-instruct` (zero_shot, few_shot): $\alpha = 0.5$, $k = 10$, Full Chunks (Mean chunks: 10.0).
- `openbuddy_openbuddy-llama3-8b-v21.1-8k` (zero_shot, few_shot): $\alpha = 0.5$, $k = 10$, Full Chunks (Mean chunks: 10.0).
- `BioMistral_BioMistral-7B-DARE` (zero_shot, few_shot): $\alpha = 0.5$, $k = 10$, Full Chunks (Mean chunks: 10.0).
- `gemma3_27b` (zero_shot, few_shot): $\alpha = 0.2$, $k = 10$, Full Chunks (Mean chunks: 10.0).
- `gpt-oss_120b` (zero_shot, few_shot): $\alpha = 0.2$, $k = 10$, Full Chunks (Mean chunks: 10.0).
- `llama4_latest` (zero_shot, few_shot): $\alpha = 0.2$, $k = 10$, Full Chunks (Mean chunks: 10.0).

For these 20 sets, per-run chunk logs were not retained during generation; their context chunk IDs were reconstructed deterministically from the retrieval pipeline code under Table S2 settings and are archived in `data/generation/contexts_used_final.csv`.

---

## 3. Evaluator Provenance for Faithfulness and Relevance

To guarantee complete consistency across the benchmark:
- **Single Evaluator Architecture:** Both Faithfulness and Relevance were evaluated by **one unified evaluator** (`Qwen2.5-7B-Instruct`) for **all 30 retrieval-augmented sets** (4,410 evaluation pairs).
- **Context Reconstruction:** Evaluated using the exact context chunks supplied to each model at runtime, utilizing `data/generation/contexts_used_final.csv` and `data/generation/included_chunks_hit_rates_r25.csv`.
- **Degenerate generations.** Some answers are degenerate model output and were scored like any other answer: BioGPT-Large closed-book gives the identical string "< / FREETEXT > < / TITLE > ▃" for 145 of 147 questions; BioMedLM closed-book has two empty answers (questions 52 and 70; scored at the minimum) and several BioMedLM answers contain numeric loops; Bio-Medical-Llama-3-8B closed-book gives a bare "Yes" or "No" for about half of the questions; DeepSeek-Coder-6.7B answers "I'm sorry …" to all closed-book questions and to 109 (zero-shot) and 114 (few-shot) of 147 questions. All 6,615 answers have judge and NLP scores and all 4,410 retrieval-augmented answers have Faithfulness and Relevance scores (`data/evaluation/final/`).
- **Few-shot exemplars.** The two few-shot exemplars are benchmark questions 1 and 3 and their exemplar answers are shortened copies of the reference answers; several models copy exemplar text into their few-shot answers (most often DeepSeek-Coder-6.7B, DeepSeek-LLM-7B and BioMistral-7B). The manuscript reports the rankings with and without these two questions.

---

## 4. Prompt Template Manifest & Checksums

| Prompt File | Category | Target Models / Scope | MD5 Checksum | Source Script Citation |
|:---|:---|:---|:---|:---|
| `closed_book.txt` | Generation | All 15 models (Closed-Book condition) | `4462ac6176025a5bf994b7fcc5c4ff78` | `legacy/run_generation_closedbook_v2.py` |
| `rag_zero_shot.txt` | Generation | Instruction-tuned models (Zero-Shot RAG) | `b0fa605ec14af3bf38797f3b88d2c887` | `legacy/07_generate_fewshot_zeroshot.py` |
| `rag_few_shot.txt` | Generation | Instruction-tuned models (Few-Shot RAG) | `189cc4b014131441f87189a4ceb3ab51` | `legacy/07_generate_fewshot_zeroshot.py` |
| `rag_zero_shot_round4.txt` | Generation | Specialized & HF 4-bit models (Zero-Shot RAG) | `1c014e92ae719290966130299f5b6e85` | `legacy/run_generation_rerun_round4.py` |
| `rag_few_shot_round4.txt` | Generation | Specialized & HF 4-bit models (Few-Shot RAG) | `c8745fe5f080dfb6bf1cd41e96a8ee6c` | `legacy/19_refill_llama_fewshot.py` |
| `judge_correctness.txt` | Evaluation | Primary LLM Judge (Qwen2.5-7B-Instruct) | `f9941b423e0c0af9de233fdd0a7679f7` | `legacy/run_evaluation_closedbook_v2.py` |
| `judge_completeness.txt` | Evaluation | Primary LLM Judge (Qwen2.5-7B-Instruct) | `66215c25608616544674e10043e7244e` | `legacy/run_evaluation_closedbook_v2.py` |
| `judge_alignment.txt` | Evaluation | Primary LLM Judge (Qwen2.5-7B-Instruct) | `8427771afeb23161adfedf53e6499269` | `legacy/run_evaluation_closedbook_v2.py` |
| `judge_hallucination.txt` | Evaluation | Primary LLM Judge (Qwen2.5-7B-Instruct) | `c7a31bf0fa680236ce5052fc252cd054` | `legacy/run_evaluation_closedbook_v2.py` |
| `judge_faithfulness.txt` | Evaluation | Context Evaluator (Qwen2.5-7B-Instruct) | `ea5f8b927f1ebd6e320157f0ec252a3a` | `stage5_evaluation/06_evaluation_context_metrics_r24.py` |
| `judge_relevance.txt` | Evaluation | Context Evaluator (Qwen2.5-7B-Instruct) | `66ea7767bdbf7167b439ded8457a0cc4` | `stage5_evaluation/06_evaluation_context_metrics_r24.py` |
| `engine_wrappers.txt` | System | Ollama, vLLM, and HuggingFace wrappers | `46ce6ef3abbe9867bb6c0f398af659cc` | Benchmark engine specifications |
| `judge_system_and_decoding.txt` | System | NF4, greedy, 20 new tokens, ChatML system "Strict Evaluator." | `42217abbafcee50b278ede32eb0ae191` | Judge model, quantisation and decoding configuration |
| `multi_query_expansion.txt` | Retrieval | GPT-OSS-120B 3-query reformulation prompt | `9404a3e976054ce09ca4c4dbee4039c9` | `(not shipped; multi-query was run with analysis/07_scripts/03_retrieve/12_multi_query_retrieval.py on the authors' server)` |
| `reference_answer_drafting.txt` | Benchmark | Golden QA drafting prompt (GPT-OSS-120B) | `e4f0ca79f8cf0b162d9076e697a33750` | `generate_answers_abomb.py (authors' server, not shipped)` |
