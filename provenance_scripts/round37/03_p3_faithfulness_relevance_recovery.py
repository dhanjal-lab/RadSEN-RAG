#!/usr/bin/env python3
"""
Round 37 - Part 3: Faithfulness and Relevance Recovery on Remote GPU
===================================================================
1. Audit per-answer files holding stored Faithfulness & Relevance for original sets.
2. Compare stored chunk IDs vs contexts_used_final.csv across the 300 rows of round 33
   (identical lists, mean overlap).
3. Re-score the 300 rows of round 33 with the STORED context using:
   - Config A: Shipped evaluator (06_evaluation_context_metrics_r24.py, NF4 greedy)
   - Config B: FP4 settings of 99_unified_evaluator_context_based.py (FP4 greedy, float32 compute)
4. Compare exact agreement with stored values.
5. Save comparison tables and output 20 rows of stored raw output and stored chunk IDs.
"""

import os
import re
import sys
import time
import json
import csv
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HOME"] = "<WORKSPACE>"

BASE_DIR = "<WORKSPACE>"
OUT_TABLES_DIR = os.path.join(BASE_DIR, "documentation/pull/round37/tables")
os.makedirs(OUT_TABLES_DIR, exist_ok=True)

MODEL_PATH = "<WORKSPACE>"
JUDGE_MODEL = MODEL_PATH if os.path.exists(MODEL_PATH) else "Qwen/Qwen2.5-7B-Instruct"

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

def parse_score(text):
    if not text:
        return np.nan
    text = str(text).strip()
    match = re.search(r"(\d+(\.\d+)?)", text)
    if match:
        val = float(match.group(1))
        return min(1.0, max(0.0, val))
    return np.nan

def main():
    print("=" * 80)
    print("RadSEN-RAG Round 37: Part 3 Faithfulness & Relevance Stored Context Re-scoring")
    print("=" * 80)

    # 1. Load 300 rows specification from Round 33 determinism table
    det_300_path = os.path.join(BASE_DIR, "documentation/pull/round33/tables/faithfulness_relevance_determinism_300rows.csv")
    det_df = pd.read_csv(det_300_path)
    print(f"Loaded 300 rows from {det_300_path}: {len(det_df)} rows")

    # 2. Load chunk dictionary from all_chunks.parquet
    chunks_path = os.path.join(BASE_DIR, "analysis/01_data/processed/chunks/all_chunks.parquet")
    print(f"Loading chunks from {chunks_path}...")
    chunks_df = pd.read_parquet(chunks_path, columns=["chunk_id", "text"])
    chunk_dict = dict(zip(chunks_df["chunk_id"], chunks_df["text"]))
    print(f"Loaded {len(chunk_dict)} unique chunks.")

    # 3. Load stored individual metrics to get STORED chunk IDs and STORED Faith/Rel
    # Targets in 300 rows:
    # - BioMistral_BioMistral-7B-DARE Fewshot (147)
    # - ContactDoctor_Bio-Medical-Llama-3-8B Fewshot (147)
    # - Qwen_Qwen2.5-7B-Instruct Fewshot (6)
    target_sets = [
        ("BioMistral_BioMistral-7B-DARE", "Fewshot", "BioMistral_BioMistral-7B-DARE_fewshot_individual_metrics.csv"),
        ("ContactDoctor_Bio-Medical-Llama-3-8B", "Fewshot", "ContactDoctor_Bio-Medical-Llama-3-8B_fewshot_individual_metrics.csv"),
        ("Qwen_Qwen2.5-7B-Instruct", "Fewshot", "Qwen_Qwen2.5-7B-Instruct_fewshot_individual_metrics.csv")
    ]

    stored_data = {}
    for model_name, cond, fname in target_sets:
        # Check context-based individual metrics
        fpath = os.path.join(BASE_DIR, "analysis/08_results_context_based/individual_metrics", fname)
        if not os.path.exists(fpath):
            fpath = os.path.join(BASE_DIR, "release/RISK-RAG/stage7_portal/backend/api/assets/sheets/individual_metrics", fname)
        df = pd.read_csv(fpath)
        for idx, row in df.iterrows():
            qid = idx + 1
            key = (model_name, cond, qid)
            cids_raw = str(row.get("Retrieved_Chunk_IDs", ""))
            cids = [c.strip() for c in cids_raw.split("|") if c.strip()]
            stored_data[key] = {
                "question": row["question"],
                "generated_answer": row["generated_answer"],
                "golden_answer": row.get("golden_answer", ""),
                "stored_chunk_ids": cids,
                "stored_chunk_ids_str": cids_raw,
                "stored_faithfulness": float(row.get("Faithfulness", np.nan)),
                "stored_relevance": float(row.get("Relevance", np.nan))
            }

    # 4. Load contexts_used_final.csv for comparison
    cuf_path = os.path.join(BASE_DIR, "documentation/RISK-RAG/data/generation/contexts_used_final.csv")
    cuf_df = pd.read_csv(cuf_path)
    cuf_grouped = {}
    for (m, c, q), grp in cuf_df.groupby(["model", "condition", "question_id"]):
        cuf_grouped[(m, c, int(q))] = grp.sort_values("rank")["chunk_id"].tolist()

    # Compare chunk IDs for the 300 rows
    overlap_records = []
    identical_count = 0
    overlaps = []

    for idx, row in det_df.iterrows():
        m = row["model"]
        c = row["condition"]
        qid = int(row["question_id"])
        key = (m, c, qid)
        stored_cids = stored_data[key]["stored_chunk_ids"]
        cuf_cids = cuf_grouped.get(key, [])

        is_identical = (stored_cids == cuf_cids)
        if is_identical:
            identical_count += 1

        s_set = set(stored_cids)
        c_set = set(cuf_cids)
        jaccard = len(s_set & c_set) / max(len(s_set | c_set), 1)
        overlaps.append(jaccard)

        overlap_records.append({
            "model": m,
            "condition": c,
            "question_id": qid,
            "stored_chunk_count": len(stored_cids),
            "contexts_used_count": len(cuf_cids),
            "identical_list": is_identical,
            "jaccard_overlap": jaccard,
            "stored_chunks": "|".join(stored_cids),
            "contexts_used_chunks": "|".join(cuf_cids)
        })

    overlap_df = pd.DataFrame(overlap_records)
    mean_overlap = np.mean(overlaps)
    print(f"\n--- Chunk Comparison (300 Rows) ---")
    print(f"Identical chunk lists: {identical_count}/300 ({identical_count/300*100:.2f}%)")
    print(f"Mean Jaccard overlap:  {mean_overlap:.4f}")

    overlap_summary_path = os.path.join(OUT_TABLES_DIR, "faithfulness_stored_vs_contexts_used_overlap.csv")
    summary_df = pd.DataFrame([{
        "total_rows_evaluated": 300,
        "identical_chunk_lists": identical_count,
        "identical_percentage": identical_count / 300 * 100,
        "mean_jaccard_overlap": mean_overlap
    }])
    summary_df.to_csv(overlap_summary_path, index=False)
    print(f"Saved chunk overlap summary to {overlap_summary_path}")

    # Output 20 rows of stored raw output and stored chunk IDs
    examples_20 = []
    for idx, row in det_df.iloc[:20].iterrows():
        m = row["model"]
        c = row["condition"]
        qid = int(row["question_id"])
        key = (m, c, qid)
        s_info = stored_data[key]
        ctx_text = "\n\n".join([chunk_dict.get(cid, "") for cid in s_info["stored_chunk_ids"]])
        examples_20.append({
            "row_index": idx + 1,
            "model": m,
            "condition": c,
            "question_id": qid,
            "question": s_info["question"][:100],
            "stored_faithfulness": s_info["stored_faithfulness"],
            "stored_relevance": s_info["stored_relevance"],
            "stored_chunk_ids": s_info["stored_chunk_ids_str"],
            "stored_context_preview": ctx_text[:200].replace("\n", " "),
            "round33_raw_faithfulness": row.get("raw_faithfulness_run1", ""),
            "round33_raw_relevance": row.get("raw_relevance_run1", "")
        })
    examples_20_df = pd.DataFrame(examples_20)
    examples_20_path = os.path.join(OUT_TABLES_DIR, "faithfulness_stored_chunk_ids_20examples.csv")
    examples_20_df.to_csv(examples_20_path, index=False)
    print(f"Saved 20 examples of stored chunks and raw outputs to {examples_20_path}")

    # 5. Re-scoring the 300 rows under Config A (NF4, 06_evaluation_context_metrics_r24.py)
    #    and Config B (FP4, 99_unified_evaluator_context_based.py) with STORED context
    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL)

    UNIFIED_PROMPTS = {
        "Faithfulness": "Rate the FAITHFULNESS (grounding) of the Answer on Context (0-1). Context: {context}\nAnswer: {answer}\nReturn: Score: <0.0-1.0>",
        "Relevance": "Rate the RELEVANCE of the Answer to the Question (0-1). Question: {question}\nAnswer: {answer}\nReturn: Score: <0.0-1.0>"
    }

    def evaluate_model_on_300(config_name, quant_config, prompt_style="r24"):
        print(f"\n==========================================")
        print(f"Running Re-scoring on 300 rows: {config_name} (prompt_style={prompt_style})")
        print(f"==========================================")
        torch.cuda.empty_cache()
        model = AutoModelForCausalLM.from_pretrained(
            JUDGE_MODEL,
            quantization_config=quant_config,
            torch_dtype=torch.float16,
            device_map={"": 0}
        )
        model.eval()

        results = []
        for idx, row in tqdm(det_df.iterrows(), total=len(det_df), desc=config_name):
            m = row["model"]
            c = row["condition"]
            qid = int(row["question_id"])
            key = (m, c, qid)
            s_info = stored_data[key]

            q = s_info["question"]
            a = str(s_info["generated_answer"])
            cids = s_info["stored_chunk_ids"]
            ctx_str = "\n\n".join([chunk_dict.get(cid, "") for cid in cids if cid in chunk_dict])

            is_empty = (not a.strip()) or (a.strip().lower() == "nan")
            if is_empty:
                f_score, raw_f = np.nan, "EMPTY"
                r_score, raw_r = np.nan, "EMPTY"
            else:
                if prompt_style == "r24":
                    prompt_f = f"<|im_start|>system\nYou are a strict evaluator. Return only a number.<|im_end|>\n<|im_start|>user\n{RAGAS_PROMPTS['faithfulness'].format(context=ctx_str, answer=a)}<|im_end|>\n<|im_start|>assistant\n"
                    prompt_r = f"<|im_start|>system\nYou are a strict evaluator. Return only a number.<|im_end|>\n<|im_start|>user\n{RAGAS_PROMPTS['relevance'].format(question=q, answer=a)}<|im_end|>\n<|im_start|>assistant\n"
                else:  # unified
                    prompt_f = f"<|im_start|>system\nStrict Evaluator.<|im_end|>\n<|im_start|>user\n{UNIFIED_PROMPTS['Faithfulness'].format(context=ctx_str, answer=a)}<|im_end|>\n<|im_start|>assistant\n"
                    prompt_r = f"<|im_start|>system\nStrict Evaluator.<|im_end|>\n<|im_start|>user\n{UNIFIED_PROMPTS['Relevance'].format(question=q, answer=a)}<|im_end|>\n<|im_start|>assistant\n"

                # Faithfulness call
                inp_f = tokenizer(prompt_f, return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    out_f = model.generate(**inp_f, max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.eos_token_id)
                prefix_len_f = inp_f["input_ids"].shape[1]
                raw_f = tokenizer.decode(out_f[0][prefix_len_f:], skip_special_tokens=True).strip()
                f_score = parse_score(raw_f)
                if prompt_style == "unified" and not pd.isna(f_score):
                    f_score = min(1.0, f_score)

                # Relevance call
                inp_r = tokenizer(prompt_r, return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    out_r = model.generate(**inp_r, max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.eos_token_id)
                prefix_len_r = inp_r["input_ids"].shape[1]
                raw_r = tokenizer.decode(out_r[0][prefix_len_r:], skip_special_tokens=True).strip()
                r_score = parse_score(raw_r)
                if prompt_style == "unified" and not pd.isna(r_score):
                    r_score = min(1.0, r_score)

            results.append({
                "model": m,
                "condition": c,
                "question_id": qid,
                f"faithfulness_{config_name}": f_score,
                f"raw_faithfulness_{config_name}": raw_f,
                f"relevance_{config_name}": r_score,
                f"raw_relevance_{config_name}": raw_r
            })

        del model
        torch.cuda.empty_cache()
        return pd.DataFrame(results)

    # Config A: NF4 (06_evaluation_context_metrics_r24.py)
    quant_nf4 = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    df_nf4 = evaluate_model_on_300("NF4_stored_context", quant_nf4, prompt_style="r24")

    # Config B: FP4 (99_unified_evaluator_context_based.py)
    quant_fp4 = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="fp4",
        bnb_4bit_compute_dtype=torch.float16
    )
    df_fp4 = evaluate_model_on_300("FP4_stored_context", quant_fp4, prompt_style="unified")
    df_fp4 = evaluate_model_on_300("FP4_stored_context", quant_fp4)

    # Merge comparisons
    res_df = det_df[["model", "condition", "question_id"]].copy()
    res_df["stored_faithfulness"] = [stored_data[(r["model"], r["condition"], int(r["question_id"]))]["stored_faithfulness"] for _, r in det_df.iterrows()]
    res_df["stored_relevance"] = [stored_data[(r["model"], r["condition"], int(r["question_id"]))]["stored_relevance"] for _, r in det_df.iterrows()]
    res_df["round33_reconstructed_faithfulness"] = det_df["faithfulness_run1"]
    res_df["round33_reconstructed_relevance"] = det_df["relevance_run1"]

    res_df = res_df.merge(df_nf4, on=["model", "condition", "question_id"])
    res_df = res_df.merge(df_fp4, on=["model", "condition", "question_id"])

    # Agreement checks
    def calc_match(col1, col2):
        s1 = res_df[col1]
        s2 = res_df[col2]
        return ((abs(s1 - s2) <= 1e-6) | (s1.isna() & s2.isna())).sum()

    f_match_nf4 = calc_match("stored_faithfulness", "faithfulness_NF4_stored_context")
    r_match_nf4 = calc_match("stored_relevance", "relevance_NF4_stored_context")
    f_match_fp4 = calc_match("stored_faithfulness", "faithfulness_FP4_stored_context")
    r_match_fp4 = calc_match("stored_relevance", "relevance_FP4_stored_context")
    f_match_r33 = calc_match("stored_faithfulness", "round33_reconstructed_faithfulness")
    r_match_r33 = calc_match("stored_relevance", "round33_reconstructed_relevance")

    print(f"\n==========================================")
    print(f"Agreement with STORED Values on 300 Rows:")
    print(f"==========================================")
    print(f"Round 33 (Reconstructed Context, NF4): Faithfulness = {f_match_r33}/300 ({f_match_r33/300*100:.2f}%), Relevance = {r_match_r33}/300 ({r_match_r33/300*100:.2f}%)")
    print(f"Config A (Stored Context, NF4):         Faithfulness = {f_match_nf4}/300 ({f_match_nf4/300*100:.2f}%), Relevance = {r_match_nf4}/300 ({r_match_nf4/300*100:.2f}%)")
    print(f"Config B (Stored Context, FP4):         Faithfulness = {f_match_fp4}/300 ({f_match_fp4/300*100:.2f}%), Relevance = {r_match_fp4}/300 ({r_match_fp4/300*100:.2f}%)")

    comp_summary_path = os.path.join(OUT_TABLES_DIR, "faithfulness_relevance_stored_context_rescore_300rows.csv")
    res_df.to_csv(comp_summary_path, index=False)
    print(f"\nSaved full re-scoring table to {comp_summary_path}")

    # Summary table of agreement
    agreement_summary = [
        {"configuration": "Round 33 Reconstructed Context (NF4)", "faithfulness_exact_matches": f_match_r33, "faithfulness_match_pct": f_match_r33/300*100, "relevance_exact_matches": r_match_r33, "relevance_match_pct": r_match_r33/300*100},
        {"configuration": "Stored Context (NF4, Config A)", "faithfulness_exact_matches": f_match_nf4, "faithfulness_match_pct": f_match_nf4/300*100, "relevance_exact_matches": r_match_nf4, "relevance_match_pct": r_match_nf4/300*100},
        {"configuration": "Stored Context (FP4, Config B)", "faithfulness_exact_matches": f_match_fp4, "faithfulness_match_pct": f_match_fp4/300*100, "relevance_exact_matches": r_match_fp4, "relevance_match_pct": r_match_fp4/300*100}
    ]
    pd.DataFrame(agreement_summary).to_csv(os.path.join(OUT_TABLES_DIR, "faithfulness_relevance_rescore_agreement_summary.csv"), index=False)
    print("Done Part 3 execution!")

if __name__ == "__main__":
    main()
