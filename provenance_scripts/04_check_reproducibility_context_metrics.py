#!/usr/bin/env python3
"""
Round 23: Reproducibility Check on 50 Untouched Rows
Seed: 2026, 50 rows randomly chosen from the 20 untouched retrieval-augmented sets.
Original evaluator: Qwen/Qwen2.5-7B-Instruct 4-bit with RAGAS_PROMPTS (14_ragas_metrics_local.py).
"""

import os
import re
import csv
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# Set offline environment variables
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BASE_DIR = os.environ.get("RADSENRAG_ROOT", os.getcwd())   # repository / working-directory root
JUDGE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

UNTOUCHED_10_MODELS = [
    "BioMistral_BioMistral-7B-DARE",
    "deepseek-ai_deepseek-coder-6.7b-instruct",
    "gemma3_27b",
    "gpt-oss_120b",
    "llama3.1_8b",
    "llama4_latest",
    "meta-llama_Llama-3.2-3B-Instruct",
    "mistralai_Mistral-7B-Instruct-v0.3",
    "openbuddy_openbuddy-llama3-8b-v21.1-8k",
    "Qwen_Qwen2.5-7B-Instruct"
]

CONDITIONS = ["Fewshot", "Zeroshot"]

RAGAS_PROMPTS = {
    "faithfulness": """Task: Faithfulness Evaluation
Analyze the given Answer and the Context.
1. Break down the Answer into individual factual claims.
2. For each claim, check if it can be directly inferred from the Context.
3. Calculate the score as (Number of supported claims) / (Total number of claims).

Context: {context}
Answer: {answer}

Return ONLY the final score as a decimal between 0 and 1.
Score: """,

    "relevance": """Task: Answer Relevance Evaluation
Evaluate how relevant the Answer is to the Question.
The score should be high if the answer directly addresses the core of the question, and low if it provides irrelevant or redundant information.

Question: {question}
Answer: {answer}

Return ONLY the final score as a decimal between 0 and 1.
Score: """
}

def main():
    print("=" * 80)
    print("ROUND 23: REPRODUCIBILITY CHECK ON 50 UNTOUCHED ROWS")
    print("=" * 80)

    # 1. Load chunk index
    chunks_path = os.path.join(BASE_DIR, "analysis/01_data/processed/chunks/all_chunks.parquet")
    print(f"Loading chunk index from {chunks_path}...")
    chunks_df = pd.read_parquet(chunks_path)
    chunk_dict = dict(zip(chunks_df["chunk_id"], chunks_df["text"]))
    print(f"Loaded {len(chunk_dict)} chunks.")

    # 2. Build population of 20 untouched retrieval sets
    sheets_dir = os.path.join(BASE_DIR, "release/RISK-RAG/stage7_portal/backend/api/assets/sheets")
    population = []

    for model in sorted(UNTOUCHED_10_MODELS):
        for cond in CONDITIONS:
            filename = f"{cond}_answers_{model}.csv"
            fpath = os.path.join(sheets_dir, filename)
            if not os.path.exists(fpath):
                raise FileNotFoundError(f"Missing sheet: {fpath}")
            df = pd.read_csv(fpath)
            for idx, row in df.iterrows():
                population.append({
                    "model": model,
                    "condition": cond,
                    "question_idx": idx + 1,
                    "question": str(row.get("question", "")),
                    "generated_answer": str(row.get("generated_answer", "")),
                    "stored_faithfulness": float(row.get("Faithfulness")) if pd.notna(row.get("Faithfulness")) else np.nan,
                    "stored_relevance": float(row.get("Relevance")) if pd.notna(row.get("Relevance")) else np.nan,
                    "chunk_ids": str(row.get("Retrieved_Chunk_IDs", ""))
                })

    print(f"Total untouched candidate population: {len(population)} rows (expected 2,940).")

    # 3. Sample 50 rows using seed 2026
    rng = np.random.RandomState(2026)
    sample_indices = rng.choice(len(population), size=50, replace=False)
    # Sort sample indices for stable reporting
    sample_indices = sorted(sample_indices)
    sample = [population[i] for i in sample_indices]
    print(f"Sampled {len(sample)} rows with seed 2026.")

    # 4. Load Judge Model
    print(f"\nLoading Judge Model {JUDGE_MODEL} on CUDA/CPU...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL)
    
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            JUDGE_MODEL,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True),
            device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            JUDGE_MODEL,
            torch_dtype=torch.float32,
            device_map="cpu"
        )
    model.eval()
    print("Judge Model loaded successfully.")

    def get_ragas_score(prompt):
        full_prompt = f"""<|im_start|>system
You are a strict evaluator. Return only a number.<|im_end|>
<|im_start|>user
{prompt}<|im_end|>
<|im_start|>assistant
"""
        inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=20, temperature=0.1)
        res = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        match = re.search(r"(\d+\.?\d*)", res)
        return float(match.group(1)) if match else 0.5, res

    # 5. Evaluate sampled rows
    results = []
    faith_exact = 0
    faith_diffs = []
    rel_exact = 0
    rel_diffs = []

    print("\nEvaluating 50 sampled rows:")
    for i, item in enumerate(sample):
        q = item["question"]
        a = item["generated_answer"]
        cids = [c.strip() for c in item["chunk_ids"].split("|") if c.strip()]
        ctx_text = "\n\n".join([chunk_dict.get(c, "") for c in cids if c in chunk_dict])

        # Faithfulness
        if not a.strip() or a.lower() == "nan":
            comp_faith = 0.0
            raw_faith = "EMPTY_ANSWER"
            comp_rel = 0.0
            raw_rel = "EMPTY_ANSWER"
        else:
            f_score, raw_faith = get_ragas_score(RAGAS_PROMPTS["faithfulness"].format(context=ctx_text, answer=a))
            comp_faith = min(1.0, f_score)
            r_score, raw_rel = get_ragas_score(RAGAS_PROMPTS["relevance"].format(question=q, answer=a))
            comp_rel = min(1.0, r_score)

        stored_f = item["stored_faithfulness"]
        stored_r = item["stored_relevance"]

        # Exact match check with tolerance 1e-4
        f_match = abs(comp_faith - stored_f) < 1e-4
        r_match = abs(comp_rel - stored_r) < 1e-4

        if f_match:
            faith_exact += 1
        faith_diffs.append(abs(comp_faith - stored_f))

        if r_match:
            rel_exact += 1
        rel_diffs.append(abs(comp_rel - stored_r))

        results.append({
            "sample_num": i + 1,
            "population_idx": sample_indices[i],
            "model": item["model"],
            "condition": item["condition"],
            "question_idx": item["question_idx"],
            "stored_faithfulness": stored_f,
            "computed_faithfulness": comp_faith,
            "faithfulness_diff": round(abs(comp_faith - stored_f), 4),
            "faithfulness_exact_match": f_match,
            "stored_relevance": stored_r,
            "computed_relevance": comp_rel,
            "relevance_diff": round(abs(comp_rel - stored_r), 4),
            "relevance_exact_match": r_match
        })

        if (i + 1) % 10 == 0 or (i + 1) == len(sample):
            print(f"  Processed {i+1}/50 rows... (Faith exact: {faith_exact}/{i+1}, Rel exact: {rel_exact}/{i+1})")

    # 6. Save results to CSV
    out_csv = os.path.join(BASE_DIR, "documentation/pull/round23/tables/reproducibility_50_rows.csv")
    res_df = pd.DataFrame(results)
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved detailed sample results -> {out_csv}")

    # 7. Compute statistics
    faith_share = faith_exact / len(sample) * 100
    faith_mad = float(np.mean(faith_diffs))
    rel_share = rel_exact / len(sample) * 100
    rel_mad = float(np.mean(rel_diffs))

    print("\n" + "=" * 80)
    print("REPRODUCIBILITY CHECK SUMMARY (50 UNTOUCHED ROWS)")
    print("=" * 80)
    print(f"Faithfulness Exact Match Share: {faith_exact}/50 ({faith_share:.1f}%) | MAD: {faith_mad:.6f}")
    print(f"Relevance Exact Match Share:    {rel_exact}/50 ({rel_share:.1f}%) | MAD: {rel_mad:.6f}")

    threshold = 90.0
    faith_pass = faith_share >= threshold
    rel_pass = rel_share >= threshold

    print(f"Threshold Requirement: >= {threshold}% exact match")
    print(f"Faithfulness Status:   {'PASS' if faith_pass else 'FAIL'}")
    print(f"Relevance Status:      {'PASS' if rel_pass else 'FAIL'}")
    print("=" * 80)

    if faith_pass and rel_pass:
        print("\n>>> ALL CHECKS PASSED: PROCEEDING TO RESCORING <<<")
    else:
        print("\n>>> CRITICAL: AGREEMENT BELOW 90% - STOPPING AS DIRECTED <<<")

if __name__ == "__main__":
    main()
