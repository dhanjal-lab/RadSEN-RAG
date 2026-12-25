#!/usr/bin/env python3
"""
Round 23: Rescoring Faithfulness and Relevance for the 10 Regenerated Sets
Implements Section 3, 4, and 5 of Server Doubts 23.
Scores Faithfulness and Relevance against the exact chunks included in that row's prompt
(stored in documentation/pull/round19/generation/answers_<model>_<cond>.csv under chunk_ids_included).
"""

import os
import re
import csv
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BASE_DIR = os.environ.get("RADSENRAG_ROOT", os.getcwd())   # repository / working-directory root
JUDGE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# 10 Regenerated Sets mapping: (file_model, file_cond, master_model, master_shot)
REGEN_SETS = [
    ("ContactDoctor_Bio-Medical-Llama-3-8B", "few_shot", "ContactDoctor_Bio-Medical-Llama-3-8B", "Fewshot"),
    ("ContactDoctor_Bio-Medical-Llama-3-8B", "zero_shot", "ContactDoctor_Bio-Medical-Llama-3-8B", "Zeroshot"),
    ("deepseek-ai_deepseek-llm-7b-chat", "few_shot", "deepseek-ai_deepseek-llm-7b-chat", "Fewshot"),
    ("deepseek-ai_deepseek-llm-7b-chat", "zero_shot", "deepseek-ai_deepseek-llm-7b-chat", "Zeroshot"),
    ("microsoft_BioGPT-Large", "few_shot", "microsoft_BioGPT-Large", "Fewshot"),
    ("microsoft_BioGPT-Large", "zero_shot", "microsoft_BioGPT-Large", "Zeroshot"),
    ("microsoft_BioGPT-Large-PubMedQA", "few_shot", "microsoft_BioGPT-Large-PubMedQA", "Fewshot"),
    ("microsoft_BioGPT-Large-PubMedQA", "zero_shot", "microsoft_BioGPT-Large-PubMedQA", "Zeroshot"),
    ("stanford-crfm_BioMedLM", "few_shot", "stanford-crfm_BioMedLM", "Fewshot"),
    ("stanford-crfm_BioMedLM", "zero_shot", "stanford-crfm_BioMedLM", "Zeroshot"),
]

FIGURE_5_MODEL_ORDER = [
    "BioMistral_BioMistral-7B-DARE",
    "ContactDoctor_Bio-Medical-Llama-3-8B",
    "deepseek-ai_deepseek-coder-6.7b-instruct",
    "deepseek-ai_deepseek-llm-7b-chat",
    "llama3.1_8b",
    "gemma3_27b",
    "gpt-oss_120b",
    "llama4_latest",
    "meta-llama_Llama-3.2-3B-Instruct",
    "microsoft_BioGPT-Large",
    "microsoft_BioGPT-Large-PubMedQA",
    "mistralai_Mistral-7B-Instruct-v0.3",
    "openbuddy_openbuddy-llama3-8b-v21.1-8k",
    "Qwen_Qwen2.5-7B-Instruct",
    "stanford-crfm_BioMedLM"
]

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
    print("ROUND 23: RESCORING 10 REGENERATED RETRIEVAL SETS")
    print("=" * 80)

    # 1. Load chunk dictionary
    chunks_path = os.path.join(BASE_DIR, "analysis/01_data/processed/chunks/all_chunks.parquet")
    print(f"Loading chunk index from {chunks_path}...")
    chunks_df = pd.read_parquet(chunks_path)
    chunk_dict = dict(zip(chunks_df["chunk_id"], chunks_df["text"]))
    print(f"Loaded {len(chunk_dict)} chunks.")

    # 2. Load judge model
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
        return float(match.group(1)) if match else 0.5

    # 3. Rescore each of the 10 regenerated sets
    rescored_dict = {} # Key: (model, shot, question_str) -> (new_faith, new_rel)

    for f_model, f_cond, m_model, m_shot in REGEN_SETS:
        gen_file = os.path.join(BASE_DIR, f"documentation/pull/round19/generation/answers_{f_model}_{f_cond}.csv")
        print(f"\nProcessing {gen_file} ({m_model} | {m_shot})...")
        gen_df = pd.read_csv(gen_file)

        for idx, row in gen_df.iterrows():
            q = str(row.get("Question", ""))
            a = str(row.get("Generated_Answer", ""))
            raw_cids = str(row.get("chunk_ids_included", ""))
            cids = [c.strip() for c in raw_cids.split("|") if c.strip()]
            ctx_text = "\n\n".join([chunk_dict.get(c, "") for c in cids if c in chunk_dict])

            if not a.strip() or a.lower() == "nan":
                comp_faith = 0.0
                comp_rel = 0.0
            else:
                f_s = get_ragas_score(RAGAS_PROMPTS["faithfulness"].format(context=ctx_text, answer=a))
                comp_faith = min(1.0, f_s)
                r_s = get_ragas_score(RAGAS_PROMPTS["relevance"].format(question=q, answer=a))
                comp_rel = min(1.0, r_s)

            rescored_dict[(m_model, m_shot, q.strip())] = (comp_faith, comp_rel)

            if (idx + 1) % 50 == 0 or (idx + 1) == len(gen_df):
                print(f"  Scored {idx+1}/{len(gen_df)} rows for {m_model} {m_shot}...")

    print(f"\nTotal rescored entries: {len(rescored_dict)} (expected 1,470).")

    # 4. Build master_qa_pairs_all_metrics_r23.csv
    master_in = os.path.join(BASE_DIR, "release/RISK-RAG/data/evaluation/extras/master_qa_pairs_all_10_metrics.csv")
    master_df = pd.read_csv(master_in)
    print(f"Loaded master sheet from {master_in} ({len(master_df)} rows).")

    r23_df = master_df.copy()
    context_sources = []
    changed_cells_count = 0
    diff_records = []

    for idx, row in r23_df.iterrows():
        m = row["Model"]
        s = row["Shot_Type"]
        q = str(row["Question"]).strip()
        key = (m, s, q)

        if key in rescored_dict:
            new_f, new_r = rescored_dict[key]
            old_f = row["Faithfulness"]
            old_r = row["Relevance"]

            r23_df.at[idx, "Faithfulness"] = new_f
            r23_df.at[idx, "Relevance"] = new_r
            context_sources.append("regenerated_r19_context_rescored")

            diff_records.append({
                "Model": m,
                "Shot_Type": s,
                "Question_Index": idx + 1,
                "Old_Faithfulness": old_f,
                "New_Faithfulness": new_f,
                "Old_Relevance": old_r,
                "New_Relevance": new_r
            })
            changed_cells_count += 2
        else:
            context_sources.append("original")

    r23_df["context_metrics_source"] = context_sources

    # Save r23 master sheet
    out_master = os.path.join(BASE_DIR, "documentation/pull/round23/tables/master_qa_pairs_all_metrics_r23.csv")
    r23_df.to_csv(out_master, index=False)
    print(f"Saved R23 master sheet -> {out_master}")

    # Save diff table
    diff_df = pd.DataFrame(diff_records)
    diff_path = os.path.join(BASE_DIR, "documentation/pull/round23/tables/changed_cells_per_column_and_set.csv")
    diff_df.to_csv(diff_path, index=False)
    print(f"Saved diff records ({len(diff_df)} rows) -> {diff_path}")

    # 5. Sanity comparison table
    sanity_records = []
    for f_model, f_cond, m_model, m_shot in REGEN_SETS:
        sub_old = master_df[(master_df["Model"] == m_model) & (master_df["Shot_Type"] == m_shot)]
        sub_new = r23_df[(r23_df["Model"] == m_model) & (r23_df["Shot_Type"] == m_shot)]
        sanity_records.append({
            "Model": m_model,
            "Shot_Type": m_shot,
            "Type": "Regenerated Set",
            "Old_Faith_Min": sub_old["Faithfulness"].min(),
            "Old_Faith_Max": sub_old["Faithfulness"].max(),
            "Old_Faith_Mean": sub_old["Faithfulness"].mean(),
            "New_Faith_Min": sub_new["Faithfulness"].min(),
            "New_Faith_Max": sub_new["Faithfulness"].max(),
            "New_Faith_Mean": sub_new["Faithfulness"].mean(),
            "Old_Rel_Min": sub_old["Relevance"].min(),
            "Old_Rel_Max": sub_old["Relevance"].max(),
            "Old_Rel_Mean": sub_old["Relevance"].mean(),
            "New_Rel_Min": sub_new["Relevance"].min(),
            "New_Rel_Max": sub_new["Relevance"].max(),
            "New_Rel_Mean": sub_new["Relevance"].mean(),
        })

    sanity_df = pd.DataFrame(sanity_records)
    sanity_path = os.path.join(BASE_DIR, "documentation/pull/round23/tables/sanity_score_comparison.csv")
    sanity_df.to_csv(sanity_path, index=False)
    print(f"Saved sanity comparison -> {sanity_path}")

    # 6. Means table (Item 4)
    means_records = []
    for m in FIGURE_5_MODEL_ORDER:
        for cond in ["Baseline", "Fewshot", "Zeroshot"]:
            sub = r23_df[(r23_df["Model"] == m) & (r23_df["Shot_Type"] == cond)]
            align_vals = sub["Alignment"].dropna()
            faith_vals = sub["Faithfulness"].dropna()
            rel_vals = sub["Relevance"].dropna()

            means_records.append({
                "Model": m,
                "Condition": cond,
                "Non_NA_Alignment": len(align_vals),
                "Mean_Alignment": align_vals.mean() if len(align_vals) > 0 else np.nan,
                "Non_NA_Faithfulness": len(faith_vals),
                "Mean_Faithfulness": faith_vals.mean() if len(faith_vals) > 0 else np.nan,
                "Non_NA_Relevance": len(rel_vals),
                "Mean_Relevance": rel_vals.mean() if len(rel_vals) > 0 else np.nan,
            })
    means_df = pd.DataFrame(means_records)
    means_path = os.path.join(BASE_DIR, "documentation/pull/round23/tables/context_metrics_means_r23.csv")
    means_df.to_csv(means_path, index=False)
    print(f"Saved context metrics means -> {means_path}")

    # 7. Figure 5 Data (Item 5)
    # Order: BioMistral-7B-DARE, Bio-Medical-Llama-3-8B, DeepSeek-Coder-6.7B, DeepSeek-LLM-7B,
    # Llama-3.1-8B, Gemma3-27B, GPT-OSS-120B, Llama4, Llama-3.2-3B, BioGPT-Large, BioGPT-PubMedQA,
    # Mistral-7B, OpenBuddy-Llama3-8B, Qwen2.5-7B, BioMedLM
    fig5_records = []
    for m in FIGURE_5_MODEL_ORDER:
        for cond in ["Baseline", "Fewshot", "Zeroshot"]:
            sub = r23_df[(r23_df["Model"] == m) & (r23_df["Shot_Type"] == cond)]
            for q_idx, (_, row) in enumerate(sub.iterrows(), 1):
                fig5_records.append({
                    "Model": m,
                    "Condition": cond,
                    "Question_Index": q_idx,
                    "Question": row["Question"],
                    "Correctness": row["Correctness"],
                    "Completeness": row["Completeness"],
                    "Alignment": row["Alignment"],
                    "Hallucination": row["Hallucination"],
                    "Faithfulness": row["Faithfulness"],
                    "Relevance": row["Relevance"]
                })
    fig5_df = pd.DataFrame(fig5_records)
    fig5_path = os.path.join(BASE_DIR, "documentation/pull/round23/tables/figure_5_six_panel_data.csv")
    fig5_df.to_csv(fig5_path, index=False)
    print(f"Saved Figure 5 six-panel data -> {fig5_path}")

    print("\n" + "=" * 80)
    print("ALL ROUND 23 RESCORING AND DATA GENERATION COMPLETED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    main()
