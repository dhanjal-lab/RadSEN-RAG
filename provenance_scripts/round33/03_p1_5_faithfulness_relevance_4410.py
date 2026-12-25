#!/usr/bin/env python3
"""
P1.5: Faithfulness and Relevance on all 4,410 retrieval-augmented answers (Round 33 GPU Execution)
Runs stage5_evaluation/06_evaluation_context_metrics_r24.py logic unchanged apart from paths
(Hugging Face 4-bit NF4, greedy, seed 2026; contexts from contexts_used_final.csv, chunk texts from all_chunks.parquet)
starting from an empty checkpoint on all 30 sets x 147 questions = 4,410 answers.
Includes 300-row determinism test (run twice).
"""

import os
import re
import sys
import time
import random
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# Offline mode
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"

BASE_DIR = os.environ.get("RADSENRAG_ROOT", os.getcwd())
OUT_TABLES_DIR = os.path.join(BASE_DIR, "documentation/pull/round33/tables")
os.makedirs(OUT_TABLES_DIR, exist_ok=True)

JUDGE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# Prompt templates verbatim from 14_ragas_metrics_local.py (lines 60-81)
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

REFUSAL_PATTERNS = [
    "I'm sorry", "I am sorry", "I cannot", "I can't", 
    "As an AI", "As a language model", "I do not have",
    "educational purposes only", "not a doctor", "consult a healthcare",
    "Insufficient information"
]

def is_refusal_like(text):
    if text is None or pd.isna(text):
        return False
    t = str(text).lower()
    return any(p.lower() in t for p in REFUSAL_PATTERNS)

def parse_score(output_text):
    if not output_text or not isinstance(output_text, str):
        return np.nan
    match = re.search(r"(\d+(\.\d+)?)", output_text.strip())
    if match:
        val = float(match.group(1))
        return max(0.0, min(1.0, val))
    return np.nan

M_SPECS = [
    ("BioMistral_BioMistral-7B-DARE", "BioMistral-7B-DARE"),
    ("ContactDoctor_Bio-Medical-Llama-3-8B", "Bio-Medical-Llama-3-8B"),
    ("deepseek-ai_deepseek-coder-6.7b-instruct", "DeepSeek-Coder-6.7B"),
    ("deepseek-ai_deepseek-llm-7b-chat", "DeepSeek-LLM-7B"),
    ("llama3.1_8b", "Llama-3.1-8B"),
    ("gemma3_27b", "Gemma3-27B"),
    ("gpt-oss_120b", "GPT-OSS-120B"),
    ("llama4_latest", "Llama4"),
    ("meta-llama_Llama-3.2-3B-Instruct", "Llama-3.2-3B"),
    ("microsoft_BioGPT-Large", "BioGPT-Large"),
    ("microsoft_BioGPT-Large-PubMedQA", "BioGPT-PubMedQA"),
    ("mistralai_Mistral-7B-Instruct-v0.3", "Mistral-7B"),
    ("openbuddy_openbuddy-llama3-8b-v21.1-8k", "OpenBuddy-Llama3-8B"),
    ("Qwen_Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
    ("stanford-crfm_BioMedLM", "BioMedLM")
]
M_ORDER = [m[0] for m in M_SPECS]

def main():
    print("=" * 80, flush=True)
    print("ROUND 33: FAITHFULNESS & RELEVANCE EVALUATION ON ALL 4,410 RETRIEVAL ANSWERS", flush=True)
    print("=" * 80, flush=True)

    start_total_time = time.time()

    # 1. Load Chunks
    print("\n1. Loading chunk corpus...", flush=True)
    chunks_candidates = [
        os.path.join(BASE_DIR, "data/corpus/all_chunks.parquet"),
        os.path.join(BASE_DIR, "analysis/01_data/processed/chunks/all_chunks.parquet"),
        "<WORKSPACE>",
        "<WORKSPACE>"
    ]
    chunks_path = next((p for p in chunks_candidates if os.path.exists(p)), None)
    if not chunks_path:
        print("Error: all_chunks.parquet not found!")
        sys.exit(1)
        
    chunks_df = pd.read_parquet(chunks_path)
    chunk_dict = dict(zip(chunks_df["chunk_id"], chunks_df["text"]))
    print(f"   Loaded {len(chunk_dict):,} chunks into lookup dictionary from {chunks_path}.", flush=True)

    # 2. Load Contexts Mapping
    print("\n2. Loading contexts mapping from contexts_used_final.csv...", flush=True)
    contexts_candidates = [
        os.path.join(BASE_DIR, "data/generation/contexts_used_final.csv"),
        os.path.join(BASE_DIR, "documentation/RISK-RAG/data/generation/contexts_used_final.csv"),
        "<WORKSPACE>"
    ]
    contexts_file = next((p for p in contexts_candidates if os.path.exists(p)), None)
    contexts_df = pd.read_csv(contexts_file)
    print(f"   Loaded {len(contexts_df):,} chunk mappings from {contexts_file}.", flush=True)

    grouped_contexts = contexts_df.groupby(["model", "condition", "question_id"])["chunk_id"].apply(list).to_dict()
    source_map = contexts_df.groupby(["model", "condition"])["source"].first().to_dict()

    # 3. Load Master QA Pairs
    print("\n3. Loading Master QA Pairs...", flush=True)
    master_candidates = [
        os.path.join(BASE_DIR, "data/evaluation/extras/master_qa_pairs_all_10_metrics.csv"),
        os.path.join(BASE_DIR, "documentation/RISK-RAG/data/evaluation/extras/master_qa_pairs_all_10_metrics.csv"),
        "<WORKSPACE>"
    ]
    master_path = next((p for p in master_candidates if os.path.exists(p)), None)
    master_df = pd.read_csv(master_path)
    print(f"   Master sheet has {len(master_df)} rows and {len(master_df.columns)} columns.", flush=True)

    # 4. Prepare Retrieval Queue
    eval_queue = []
    counts_per_set = {}
    for idx, row in master_df.iterrows():
        m = row["Model"]
        c = row["Shot_Type"]
        if c in ["Fewshot", "Zeroshot"]:
            counts_per_set[(m, c)] = counts_per_set.get((m, c), 0) + 1
            q_id = counts_per_set[(m, c)]
            eval_queue.append({
                "master_idx": idx,
                "model": m,
                "condition": c,
                "question_id": q_id,
                "question": row["Question"],
                "generated_answer": str(row["Generated_Answer"]),
                "stored_faithfulness": row.get("Faithfulness", np.nan),
                "stored_relevance": row.get("Relevance", np.nan),
                "source": row.get("source", "original")
            })

    print(f"   Total retrieval items to evaluate: {len(eval_queue)} (expected 4,410).", flush=True)

    # 5. Load Model & Tokenizer
    print("\n4. Loading Judge Model Qwen/Qwen2.5-7B-Instruct 4-bit NF4...", flush=True)
    torch.manual_seed(2026)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2026)

    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL, trust_remote_code=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()

    def get_score(prompt):
        full_prompt = f"<|im_start|>system\nYou are a strict evaluator. Return only a number.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        prefix_len = inputs["input_ids"].shape[1]
        res = tokenizer.decode(outputs[0][prefix_len:], skip_special_tokens=True).strip()
        return parse_score(res), res

    # Step A: Determinism check on first 300 rows (run twice)
    print("\n5. Running determinism check on first 300 rows (run twice)...", flush=True)
    det_out_path = os.path.join(OUT_TABLES_DIR, "faithfulness_relevance_determinism_300rows.csv")
    if os.path.exists(det_out_path):
        print(f"   Loaded existing determinism check from {det_out_path}", flush=True)
    else:
        det_records = []
        det_subset = eval_queue[:300]
        for rep in [1, 2]:
            print(f"   Determinism repetition {rep}/2...", flush=True)
            for it in tqdm(det_subset, desc=f"Rep {rep}"):
                m = it["model"]
                c = it["condition"]
                qid = it["question_id"]
                q = it["question"]
                a = it["generated_answer"]
                key = (m, c, qid)

                cids = grouped_contexts.get(key, [])
                ctx_str = "\n\n".join([chunk_dict.get(cid, "") for cid in cids if cid in chunk_dict])

                is_empty = (not a.strip()) or (a.strip().lower() == "nan")
                if is_empty:
                    f_sc, raw_f = np.nan, "EMPTY"
                    r_sc, raw_r = np.nan, "EMPTY"
                else:
                    prompt_f = RAGAS_PROMPTS["faithfulness"].format(context=ctx_str, answer=a)
                    f_sc, raw_f = get_score(prompt_f)
                    prompt_r = RAGAS_PROMPTS["relevance"].format(question=q, answer=a)
                    r_sc, raw_r = get_score(prompt_r)

                det_records.append({
                    "rep": rep, "model": m, "condition": c, "question_id": qid,
                    "faithfulness": f_sc, "raw_faithfulness": raw_f,
                    "relevance": r_sc, "raw_relevance": raw_r
                })

        det_df = pd.DataFrame(det_records)
        det_r1 = det_df[det_df["rep"] == 1].set_index(["model", "condition", "question_id"])
        det_r2 = det_df[det_df["rep"] == 2].set_index(["model", "condition", "question_id"])
        f_match = (det_r1["faithfulness"] == det_r2["faithfulness"]) | (det_r1["faithfulness"].isna() & det_r2["faithfulness"].isna())
        r_match = (det_r1["relevance"] == det_r2["relevance"]) | (det_r1["relevance"].isna() & det_r2["relevance"].isna())
        print(f"   Determinism Faithfulness match: {f_match.sum()}/300 ({f_match.mean()*100:.1f}%)", flush=True)
        print(f"   Determinism Relevance match:    {r_match.sum()}/300 ({r_match.mean()*100:.1f}%)", flush=True)

        det_comp = det_r1.join(det_r2, lsuffix="_run1", rsuffix="_run2").reset_index()
        det_comp.to_csv(det_out_path, index=False)
        print(f"   Saved determinism check to: {det_out_path}", flush=True)

    # Step B: Full evaluation on all 4,410 retrieval items starting from empty checkpoint
    print("\n6. Running evaluation on all 4,410 retrieval answers...", flush=True)
    checkpoint_csv = os.path.join(OUT_TABLES_DIR, "eval_checkpoint_faith_rel_r33.csv")
    completed_evals = {}
    if os.path.exists(checkpoint_csv):
        chk_df = pd.read_csv(checkpoint_csv)
        for _, r in chk_df.iterrows():
            key = (r["model"], r["condition"], int(r["question_id"]))
            completed_evals[key] = r.to_dict()
        print(f"   Resuming from checkpoint with {len(completed_evals)} existing evaluated answers.", flush=True)

    t_start_loop = time.time()
    call_durations = []
    empty_count = 0
    nan_parse_f = 0
    nan_parse_r = 0

    for i, item in enumerate(tqdm(eval_queue, desc="Evaluating 4410 answers")):
        m = item["model"]
        c = item["condition"]
        qid = item["question_id"]
        q = item["question"]
        a = item["generated_answer"]
        key = (m, c, qid)

        if key in completed_evals:
            continue

        cids = grouped_contexts.get(key, [])
        ctx_str = "\n\n".join([chunk_dict.get(cid, "") for cid in cids if cid in chunk_dict])

        is_empty = (not a.strip()) or (a.strip().lower() == "nan")
        if is_empty:
            empty_count += 1
            f_score, raw_f = np.nan, "EMPTY_ANSWER"
            r_score, raw_r = np.nan, "EMPTY_ANSWER"
        else:
            prompt_f = RAGAS_PROMPTS["faithfulness"].format(context=ctx_str, answer=a)
            f_score, raw_f = get_score(prompt_f)
            prompt_r = RAGAS_PROMPTS["relevance"].format(question=q, answer=a)
            r_score, raw_r = get_score(prompt_r)

            if pd.isna(f_score): nan_parse_f += 1
            if pd.isna(r_score): nan_parse_r += 1

        completed_evals[key] = {
            "model": m, "condition": c, "question_id": qid,
            "faithfulness": f_score, "raw_faithfulness": raw_f,
            "relevance": r_score, "raw_relevance": raw_r,
            "stored_faithfulness": item["stored_faithfulness"],
            "stored_relevance": item["stored_relevance"],
            "source": item["source"]
        }

        # Checkpoint every 50 rows
        if (len(completed_evals)) % 50 == 0:
            pd.DataFrame(list(completed_evals.values())).to_csv(checkpoint_csv, index=False)

    total_eval_time = time.time() - t_start_loop
    print(f"\n   Evaluation complete in {total_eval_time:.2f}s ({total_eval_time/60:.2f} min).", flush=True)

    # Step C: Save primary row-level table
    all_4410_df = pd.DataFrame(list(completed_evals.values()))
    out_all_path = os.path.join(OUT_TABLES_DIR, "faithfulness_relevance_all_4410_round33.csv")
    all_4410_df.to_csv(out_all_path, index=False)
    print(f"   Saved row-level output to: {out_all_path}", flush=True)

    # Step D: Per-set means next to stored values
    print("\n7. Computing per-set means next to stored values...", flush=True)
    means_rows = []
    comp_rows = []

    for (m, c), sub in all_4410_df.groupby(["model", "condition"]):
        new_f_mean = sub["faithfulness"].mean()
        old_f_mean = pd.to_numeric(sub["stored_faithfulness"], errors="coerce").mean()
        new_r_mean = sub["relevance"].mean()
        old_r_mean = pd.to_numeric(sub["stored_relevance"], errors="coerce").mean()

        means_rows.append({
            "model": m,
            "condition": c,
            "source": sub["source"].iloc[0],
            "stored_mean_faithfulness": round(old_f_mean, 4) if pd.notna(old_f_mean) else np.nan,
            "rerun_mean_faithfulness": round(new_f_mean, 4) if pd.notna(new_f_mean) else np.nan,
            "diff_faithfulness": round(new_f_mean - old_f_mean, 4) if (pd.notna(new_f_mean) and pd.notna(old_f_mean)) else np.nan,
            "stored_mean_relevance": round(old_r_mean, 4) if pd.notna(old_r_mean) else np.nan,
            "rerun_mean_relevance": round(new_r_mean, 4) if pd.notna(new_r_mean) else np.nan,
            "diff_relevance": round(new_r_mean - old_r_mean, 4) if (pd.notna(new_r_mean) and pd.notna(old_r_mean)) else np.nan
        })

        # Detailed comparison per set
        old_f = pd.to_numeric(sub["stored_faithfulness"], errors="coerce")
        new_f = sub["faithfulness"]
        old_r = pd.to_numeric(sub["stored_relevance"], errors="coerce")
        new_r = sub["relevance"]

        exact_f = ((old_f == new_f) | (old_f.isna() & new_f.isna())).mean() * 100
        exact_r = ((old_r == new_r) | (old_r.isna() & new_r.isna())).mean() * 100
        mad_f = (new_f - old_f).abs().mean()
        mad_r = (new_r - old_r).abs().mean()

        valid_f = ~(old_f.isna() | new_f.isna())
        sp_f = spearmanr(old_f[valid_f], new_f[valid_f])[0] if valid_f.sum() > 2 else np.nan

        valid_r = ~(old_r.isna() | new_r.isna())
        sp_r = spearmanr(old_r[valid_r], new_r[valid_r])[0] if valid_r.sum() > 2 else np.nan

        comp_rows.append({
            "model": m,
            "condition": c,
            "source": sub["source"].iloc[0],
            "exact_match_pct_faithfulness": round(exact_f, 2),
            "mad_faithfulness": round(mad_f, 4),
            "spearman_faithfulness": round(sp_f, 4) if not np.isnan(sp_f) else np.nan,
            "exact_match_pct_relevance": round(exact_r, 2),
            "mad_relevance": round(mad_r, 4),
            "spearman_relevance": round(sp_r, 4) if not np.isnan(sp_r) else np.nan
        })

    means_df = pd.DataFrame(means_rows)
    comp_df = pd.DataFrame(comp_rows)

    out_means_path = os.path.join(OUT_TABLES_DIR, "faithfulness_relevance_set_means_round33.csv")
    out_comp_path = os.path.join(OUT_TABLES_DIR, "faithfulness_relevance_comparison_with_stored.csv")
    means_df.to_csv(out_means_path, index=False)
    comp_df.to_csv(out_comp_path, index=False)

    print(f"   Saved per-set means to: {out_means_path}", flush=True)
    print(f"   Saved comparison metrics to: {out_comp_path}", flush=True)
    print("\n" + comp_df.to_string(index=False), flush=True)

if __name__ == "__main__":
    main()
