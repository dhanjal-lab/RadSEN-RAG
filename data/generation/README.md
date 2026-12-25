# Generation Outputs & Context Chunk Provenance

This directory contains the 45 published model answer CSV files across 15 models and 3 conditions (`closed_book`, `zero_shot`, `few_shot`), comprising 6,615 question-answer records (147 questions per file).

## Two Generation File Layouts (Documentation)

The 45 answer files use two distinct column schemas reflecting their execution lineage. Rather than rewriting original files, **both layouts are documented in full detail below**, preserving byte-level reproducibility and pipeline integrity.

---

### Schema A: 35 Files (5 Columns; 29 rows in 5 of them were regenerated: gpt-oss_120b closed-book and zero-shot, llama4_latest closed-book, zero-shot and few-shot, see the `source` column of the score sheets)

These 35 files originate from the initial benchmark pipeline. They contain standard evaluation outputs with retrieved chunk IDs and runtime settings:

```
Columns: question_id, question, answer, retrieved_ids, settings
```

* **`question_id`**: Integer 1 to 147 corresponding to the golden benchmark question number.
* **`question`**: Verbatim radiation biology benchmark question text.
* **`answer`**: Generated model response.
* **`retrieved_ids`**: Semicolon-separated retrieved chunk identifiers (`N/A (Closed-Book)` for closed-book; the retrieval-augmented files of the 20 original sets carry no chunk IDs, only the label of the retrieval setting; their chunk IDs were reconstructed, see `contexts_used_final.csv`).
* **`settings`**: Free-text label written by the generating script, for example `alpha=0.5, top_k=10, sampling=0.1 / 512`. **It is unreliable**: for Gemma3, GPT-OSS and Llama4 it prints α = 0.5 although the generating script used α = 0.2, closed-book files carry retrieval-style strings, and some token limits are mislabelled. The settings that were actually used are in `settings_audit_45_answer_files.csv` (from the scripts and run logs) and in Table S2.

#### Complete File List (35 Files):

**Closed-Book Condition (15 files):**
1. `closed_book/BioMistral_BioMistral-7B-DARE.csv` (147 rows)
2. `closed_book/ContactDoctor_Bio-Medical-Llama-3-8B.csv` (147 rows)
3. `closed_book/Qwen_Qwen2.5-7B-Instruct.csv` (147 rows)
4. `closed_book/deepseek-ai_deepseek-coder-6.7b-instruct.csv` (147 rows)
5. `closed_book/deepseek-ai_deepseek-llm-7b-chat.csv` (147 rows)
6. `closed_book/gemma3_27b.csv` (147 rows)
7. `closed_book/gpt-oss_120b.csv` (147 rows)
8. `closed_book/llama3.1_8b.csv` (147 rows)
9. `closed_book/llama4_latest.csv` (147 rows)
10. `closed_book/meta-llama_Llama-3.2-3B-Instruct.csv` (147 rows)
11. `closed_book/microsoft_BioGPT-Large-PubMedQA.csv` (147 rows)
12. `closed_book/microsoft_BioGPT-Large.csv` (147 rows)
13. `closed_book/mistralai_Mistral-7B-Instruct-v0.3.csv` (147 rows)
14. `closed_book/openbuddy_openbuddy-llama3-8b-v21.1-8k.csv` (147 rows)
15. `closed_book/stanford-crfm_BioMedLM.csv` (147 rows)

**Few-Shot Condition (10 files):**
16. `few_shot/BioMistral_BioMistral-7B-DARE.csv` (147 rows)
17. `few_shot/Qwen_Qwen2.5-7B-Instruct.csv` (147 rows)
18. `few_shot/deepseek-ai_deepseek-coder-6.7b-instruct.csv` (147 rows)
19. `few_shot/gemma3_27b.csv` (147 rows)
20. `few_shot/gpt-oss_120b.csv` (147 rows)
21. `few_shot/llama3.1_8b.csv` (147 rows)
22. `few_shot/llama4_latest.csv` (147 rows)
23. `few_shot/meta-llama_Llama-3.2-3B-Instruct.csv` (147 rows)
24. `few_shot/mistralai_Mistral-7B-Instruct-v0.3.csv` (147 rows)
25. `few_shot/openbuddy_openbuddy-llama3-8b-v21.1-8k.csv` (147 rows)

**Zero-Shot Condition (10 files):**
26. `zero_shot/BioMistral_BioMistral-7B-DARE.csv` (147 rows)
27. `zero_shot/Qwen_Qwen2.5-7B-Instruct.csv` (147 rows)
28. `zero_shot/deepseek-ai_deepseek-coder-6.7b-instruct.csv` (147 rows)
29. `zero_shot/gemma3_27b.csv` (147 rows)
30. `zero_shot/gpt-oss_120b.csv` (147 rows)
31. `zero_shot/llama3.1_8b.csv` (147 rows)
32. `zero_shot/llama4_latest.csv` (147 rows)
33. `zero_shot/meta-llama_Llama-3.2-3B-Instruct.csv` (147 rows)
34. `zero_shot/mistralai_Mistral-7B-Instruct-v0.3.csv` (147 rows)
35. `zero_shot/openbuddy_openbuddy-llama3-8b-v21.1-8k.csv` (147 rows)

---

### Schema B: 10 Regenerated Prompt-Fitted Files (12 Columns)

These 10 files were generated in Round 25 for the five constrained-context models across Zero-Shot and Few-Shot (`5 models × 2 conditions = 10 sets = 1,470 rows`). They incorporate strict context budgeting, dynamic chunk inclusion, token accounting, and fallback gating:

```
Columns: Model, Condition, Question_Number, Question, Golden_Answer, Generated_Answer, chunk_ids_included, num_passages, prompt_tokens, fits_context, fallback_used, source
```

* **`Model`**: Model identifier string (e.g., `stanford-crfm_BioMedLM`).
* **`Condition`**: Prompting condition (`zero_shot` or `few_shot`).
* **`Question_Number`**: Question index (1 to 147).
* **`Question`**: Verbatim benchmark question.
* **`Golden_Answer`**: Expert-curated reference answer text.
* **`Generated_Answer`**: Model output generated under prompt-fitted context.
* **`chunk_ids_included`**: Semicolon-separated chunk IDs that fit within the model's token context budget.
* **`num_passages`**: Integer count of passages included in prompt.
* **`prompt_tokens`**: Measured token count of the prompt presented to the model.
* **`fits_context`**: Binary flag (`1` = 100% fit within model window without truncating instructions).
* **`fallback_used`**: Binary flag (`0` = standard budgeting succeeded without emergency fallback; `1` for three BioMedLM few-shot rows, questions 26, 29 and 108, where not even one whole passage fitted and the first tokens of the top-ranked passage were used).
* **`source`**: Provenance tag (`regenerated_r25`).

#### Complete File List (10 Files):

**Few-Shot Condition (5 files):**
1. `few_shot/ContactDoctor_Bio-Medical-Llama-3-8B.csv` (147 rows)
2. `few_shot/deepseek-ai_deepseek-llm-7b-chat.csv` (147 rows)
3. `few_shot/microsoft_BioGPT-Large.csv` (147 rows)
4. `few_shot/microsoft_BioGPT-Large-PubMedQA.csv` (147 rows)
5. `few_shot/stanford-crfm_BioMedLM.csv` (147 rows)

**Zero-Shot Condition (5 files):**
6. `zero_shot/ContactDoctor_Bio-Medical-Llama-3-8B.csv` (147 rows)
7. `zero_shot/deepseek-ai_deepseek-llm-7b-chat.csv` (147 rows)
8. `zero_shot/microsoft_BioGPT-Large.csv` (147 rows)
9. `zero_shot/microsoft_BioGPT-Large-PubMedQA.csv` (147 rows)
10. `zero_shot/stanford-crfm_BioMedLM.csv` (147 rows)

---

## Chunk Lineage and Context Logging Files

1. **`retrieved_chunk_ids_r25.csv`**:
   The full candidate pool retrieved from the index (`top_k=10`, `candidate_depth=20`) for all 10 prompt-fitted sets.

2. **`included_chunks_hit_rates_r25.csv`**:
   Per-set statistics on mean chunks supplied and paper-level retrieval hit rates of chunks that were accommodated in the prompt.

3. **`contexts_used_final.csv`** (one row per set, question and rank; 37,875 rows):
   The chunk IDs evaluated for Faithfulness and Relevance in all 30 retrieval-augmented sets. For the 20 original sets (`source = reconstructed_from_retrieval_code`) the lists were rebuilt by calling the retrieval function of the producing script with the α of the set, because the runtime chunk buffers were not kept. For the 10 regenerated sets (`source = generation_chunk_ids_included`) they are the IDs actually included in the prompt (`chunk_ids_included` in the answer files; 1,470 of 1,470 set-question pairs agree).

4. **`settings_audit_45_answer_files.csv`**: producing script, α, top-k, temperature, token limit and prompt file of each answer file, from the scripts and run logs.

5. **`chat_template_tokens_census.csv`**: number of answers per model and condition that contain chat-template tokens or invented extra turns (the raw text was scored).

6. **`contexts_original_run_stored.csv`** (round 38): the chunk IDs stored by the original scoring run for 19 of the 20 original zero-/few-shot sets (all except Llama-3.1-8B few-shot), one row per set, question and rank. These are the contexts of the original run (paper-level hit rate 70 of 147 for 18 sets); `contexts_used_final.csv` holds reconstructed lists for the same sets (67 or 68 of 147: 68 for the α = 0.5 sets, 67 for the α = 0.2 sets; mean Jaccard overlap 0.49 with the stored lists).

## Quantisation of the answer-generating runs

Hugging Face models were loaded in 4-bit with float16 compute, but the data type differed by run. `../../legacy/07_generate_fewshot_zeroshot.py` (Qwen2.5-7B-Instruct, Llama-3.2-3B-Instruct, BioMistral-7B-DARE) and `../../legacy/08_generate_remaining_fewshot.py` (Mistral-7B-Instruct-v0.3, DeepSeek-Coder-6.7B, OpenBuddy-Llama3-8B) set `load_in_4bit=True` without `bnb_4bit_quant_type`, so the bitsandbytes default **FP4** applied to the shipped zero- and few-shot answers of these six models (12 sets). Their closed-book answers (`run_generation_closedbook_v2.py`) and all answers of DeepSeek-LLM-7B-Chat and Bio-Medical-Llama-3-8B (closed-book script and `regenerate_instruction_preserving_r19.py`) used **NF4**; BioGPT-Large, BioGPT-PubMedQA and BioMedLM were run in FP16. This was established from the scripts named in `settings_audit_45_answer_files.csv`, not from run logs. For the six models, the closed-book versus retrieval comparison therefore also differs in quantisation. Earlier versions of this repository stated NF4 for all of these sets.
