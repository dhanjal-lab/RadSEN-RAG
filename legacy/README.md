# Historical / Legacy Generation & Evaluation Scripts

This directory preserves the original generation and evaluation scripts that produced the historical benchmark answer sets in the RadSEN-RAG project.

## Provenance & Overview

During the experimental campaign across 2024–2026, inference was carried out in successive phases across local Hugging Face Transformers and Ollama server deployments:
1. **Initial Exploration (01–05):** `01_generate_answers.py`, `02_benchmark_hf_models.py`, `04_benchmark_comprehensive.py`, `05_benchmark_ollama.py`.
2. **Few-Shot and Zero-Shot Expansion (07–11):** `07_generate_fewshot_zeroshot.py`, `08_generate_remaining_fewshot.py`, `09_generate_remaining_specialized.py`, `10_generate_diverse_sizes.py`, `11_generate_ollama_hf_mixed.py`.
3. **Round 4 Rerun & Refill (`run_generation_rerun_round4.py`, `19_refill_llama_fewshot.py`):** Unified rerun and refill of models requiring context completion and decoding standardization.
4. **Round 6 Closed-Book Preservation (`run_generation_closedbook_round6.py`):** Causal completion baselines (BioGPT-Large, BioGPT-PubMedQA, BioMedLM) generated with temperature 0.20 and max 400 tokens.
5. **Round 7 Closed-Book Baseline Uniformity (`run_generation_closedbook_v2.py`):** Complete zero-context closed-book evaluation ensuring exact chat template and decoding parameter parity with RAG conditions for the 12 instruct models, preserving the 3 completion baselines.
6. **Master Evaluator (`run_evaluation_closedbook_v2.py`):** End-to-end judge and classical NLP evaluator producing the authoritative Round 7 v2 scores.

---

## Published Answer Set Mapping to Scripts (Table S2)

| Condition | Model Name | Original Producing Script | Prompt File | Alpha ($\alpha$) | Top-$k$ | Context Truncation | Sampling Parameters |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `closed_book` | Qwen_Qwen2.5-7B-Instruct | `run_generation_closedbook_v2.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.10 / 512 |
| `closed_book` | llama3.1_8b | `run_generation_closedbook_v2.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.20 / 512 |
| `closed_book` | meta-llama_Llama-3.2-3B-Instruct | `run_generation_closedbook_v2.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.10 / 512 |
| `closed_book` | mistralai_Mistral-7B-Instruct-v0.3 | `run_generation_closedbook_v2.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.10 / 512 |
| `closed_book` | deepseek-ai_deepseek-llm-7b-chat | `run_generation_closedbook_v2.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.10 / 512 |
| `closed_book` | deepseek-ai_deepseek-coder-6.7b-instruct | `run_generation_closedbook_v2.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.10 / 512 |
| `closed_book` | openbuddy_openbuddy-llama3-8b-v21.1-8k | `run_generation_closedbook_v2.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.10 / 512 |
| `closed_book` | microsoft_BioGPT-Large | `run_generation_closedbook_round6.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.20 / 400 |
| `closed_book` | microsoft_BioGPT-Large-PubMedQA | `run_generation_closedbook_round6.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.20 / 400 |
| `closed_book` | stanford-crfm_BioMedLM | `run_generation_closedbook_round6.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.20 / 400 |
| `closed_book` | BioMistral_BioMistral-7B-DARE | `run_generation_closedbook_v2.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.10 / 512 |
| `closed_book` | ContactDoctor_Bio-Medical-Llama-3-8B | `run_generation_closedbook_v2.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.10 / 512 |
| `closed_book` | gemma3_27b | `run_generation_closedbook_v2.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.10 / 512 |
| `closed_book` | gpt-oss_120b | `run_generation_closedbook_v2.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.10 / 512 |
| `closed_book` | llama4_latest | `run_generation_closedbook_v2.py` | `closed_book.txt` | None | 0 | None (No Retrieval) | 0.10 / 512 |
| `zero_shot` | Qwen_Qwen2.5-7B-Instruct | `07_generate_fewshot_zeroshot.py` | `rag_zero_shot.txt` | 0.5 | 10 | None (Full Chunks) | 0.1 / 512 |
| `zero_shot` | llama3.1_8b | `run_generation_rerun_round4.py` | `rag_zero_shot_round4.txt` | 0.2 | 10 | None (Full Chunks) | 0.1 / 512 |
| `zero_shot` | meta-llama_Llama-3.2-3B-Instruct | `07_generate_fewshot_zeroshot.py` | `rag_zero_shot.txt` | 0.5 | 10 | None (Full Chunks) | 0.1 / 512 |
| `zero_shot` | mistralai_Mistral-7B-Instruct-v0.3 | `08_generate_remaining_fewshot.py` | `rag_zero_shot.txt` | 0.5 | 10 | None (Full Chunks) | 0.1 / 512 |
| `zero_shot` | deepseek-ai_deepseek-llm-7b-chat | `07_generate_fewshot_zeroshot.py` | `rag_zero_shot.txt` | 0.5 | 10 | None (Full Chunks) | 0.1 / 512 |
| `zero_shot` | deepseek-ai_deepseek-coder-6.7b-instruct | `08_generate_remaining_fewshot.py` | `rag_zero_shot.txt` | 0.5 | 10 | None (Full Chunks) | 0.1 / 512 |
| `zero_shot` | openbuddy_openbuddy-llama3-8b-v21.1-8k | `08_generate_remaining_fewshot.py` | `rag_zero_shot.txt` | 0.5 | 10 | None (Full Chunks) | 0.1 / 512 |
| `zero_shot` | microsoft_BioGPT-Large | `run_generation_rerun_round4.py` / `regenerate_instruction_preserving_r19.py` | `rag_zero_shot_round4.txt` | 0.2 | 10 | Prompt-Fitted Budget (1748 tok) | 0.2 / 300 |
| `zero_shot` | microsoft_BioGPT-Large-PubMedQA | `run_generation_rerun_round4.py` / `regenerate_instruction_preserving_r19.py` | `rag_zero_shot_round4.txt` | 0.2 | 10 | Prompt-Fitted Budget (1748 tok) | 0.2 / 300 |
| `zero_shot` | stanford-crfm_BioMedLM | `09_generate_remaining_specialized.py` / `regenerate_instruction_preserving_r19.py` | `rag_zero_shot.txt` | 0.5 | 3 | Prompt-Fitted Budget (724 tok) | 0.2 / 300 |
| `zero_shot` | BioMistral_BioMistral-7B-DARE | `07_generate_fewshot_zeroshot.py` | `rag_zero_shot.txt` | 0.5 | 10 | None (Full Chunks) | 0.1 / 512 |
| `zero_shot` | ContactDoctor_Bio-Medical-Llama-3-8B | `run_generation_rerun_round4.py` | `rag_zero_shot_round4.txt` | 0.2 | 10 | None (Full Chunks) | 0.1 / 512 |
| `zero_shot` | gemma3_27b | `10_generate_diverse_sizes.py` | `rag_zero_shot.txt` | 0.2 | 10 | None (Full Chunks) | 0.1 / 512 |
| `zero_shot` | gpt-oss_120b | `10_generate_diverse_sizes.py` | `rag_zero_shot.txt` | 0.2 | 10 | None (Full Chunks) | 0.1 / 512 |
| `zero_shot` | llama4_latest | `10_generate_diverse_sizes.py` | `rag_zero_shot.txt` | 0.2 | 10 | None (Full Chunks) | 0.1 / 512 |
| `few_shot` | Qwen_Qwen2.5-7B-Instruct | `07_generate_fewshot_zeroshot.py` | `rag_few_shot.txt` | 0.5 | 10 | None (Full Chunks) | 0.1 / 512 |
| `few_shot` | llama3.1_8b | `19_refill_llama_fewshot.py` | `rag_few_shot_round4.txt` | 0.2 | 10 | None (Full Chunks) | 0.1 / 512 |
| `few_shot` | meta-llama_Llama-3.2-3B-Instruct | `07_generate_fewshot_zeroshot.py` | `rag_few_shot.txt` | 0.5 | 10 | None (Full Chunks) | 0.1 / 512 |
| `few_shot` | mistralai_Mistral-7B-Instruct-v0.3 | `08_generate_remaining_fewshot.py` | `rag_few_shot.txt` | 0.5 | 10 | None (Full Chunks) | 0.1 / 512 |
| `few_shot` | deepseek-ai_deepseek-llm-7b-chat | `07_generate_fewshot_zeroshot.py` | `rag_few_shot.txt` | 0.5 | 10 | None (Full Chunks) | 0.1 / 512 |
| `few_shot` | deepseek-ai_deepseek-coder-6.7b-instruct | `08_generate_remaining_fewshot.py` | `rag_few_shot.txt` | 0.5 | 10 | None (Full Chunks) | 0.1 / 512 |
| `few_shot` | openbuddy_openbuddy-llama3-8b-v21.1-8k | `08_generate_remaining_fewshot.py` | `rag_few_shot.txt` | 0.5 | 10 | None (Full Chunks) | 0.1 / 512 |
| `few_shot` | microsoft_BioGPT-Large | `09_generate_remaining_specialized.py` / `regenerate_instruction_preserving_r19.py` | `rag_few_shot.txt` | 0.5 | 3 | Prompt-Fitted Budget (1748 tok) | 0.1 / 300 |
| `few_shot` | microsoft_BioGPT-Large-PubMedQA | `run_generation_rerun_round4.py` / `regenerate_instruction_preserving_r19.py` | `rag_few_shot_round4.txt` | 0.2 | 10 | Prompt-Fitted Budget (1748 tok) | 0.1 / 300 |
| `few_shot` | stanford-crfm_BioMedLM | `09_generate_remaining_specialized.py` / `regenerate_instruction_preserving_r19.py` | `rag_few_shot.txt` | 0.5 | 3 | Prompt-Fitted Budget (724 tok) | 0.1 / 300 |
| `few_shot` | BioMistral_BioMistral-7B-DARE | `07_generate_fewshot_zeroshot.py` | `rag_few_shot.txt` | 0.5 | 10 | None (Full Chunks) | 0.1 / 512 |
| `few_shot` | ContactDoctor_Bio-Medical-Llama-3-8B | `11_generate_ollama_hf_mixed.py` | `rag_few_shot.txt` | 0.2 | 10 | None (Full Chunks) | 0.1 / 512 |
| `few_shot` | gemma3_27b | `10_generate_diverse_sizes.py` | `rag_few_shot.txt` | 0.2 | 10 | None (Full Chunks) | 0.1 / 512 |
| `few_shot` | gpt-oss_120b | `10_generate_diverse_sizes.py` | `rag_few_shot.txt` | 0.2 | 10 | None (Full Chunks) | 0.1 / 512 |
| `few_shot` | llama4_latest | `10_generate_diverse_sizes.py` | `rag_few_shot.txt` | 0.2 | 10 | None (Full Chunks) | 0.1 / 512 |

---

## Sanitization Applied
In accordance with public release security policies:
- Internal server cluster IPs were replaced with standard configurable local defaults (`localhost:11434`).
- All local absolute filesystem paths were converted to relative paths or environment-driven lookups.
- Hugging Face tokens: the original scripts read a token from a local file (`rerf_rag/06_configs/hf_token.md`) that is not part of this repository. Set the environment variable `HF_TOKEN` (or run `huggingface-cli login`) and edit those lines before running any script that downloads gated models. Several scripts also contain paths of the authors' workspace (`rerf_rag/...`, `analysis/...`).
