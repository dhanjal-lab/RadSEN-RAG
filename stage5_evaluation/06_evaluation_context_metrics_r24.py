#!/usr/bin/env python3
"""
Round 24: One Consistent Re-evaluation of Faithfulness and Relevance for All 30 Retrieval Sets.
Implements the full specification from documentation/server_doubts24.md:
1. Evaluator specification: Qwen/Qwen2.5-7B-Instruct 4-bit NF4, greedy decoding (do_sample=False,
   max_new_tokens=20, seed 2026), RAGAS prompts verbatim from 14_ragas_metrics_local.py.
2. Context: Prompt-fitted chunk IDs for the 10 sets (Round 19), reconstructed chunk IDs for the 20 sets.
3. Empty answers (BioMedLM blanks) scored NaN, closed-book scored NA.
4. Outputs: master_qa_pairs_all_metrics_r24.csv, context_metrics_means_r24.csv,
   figure_5_six_panel_data_r24.csv, judge_samples.csv, sanity_checks_r24.csv, comparison_with_old_scores.csv.
"""

import os
import re
import sys
import time
import json
import random
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# Set offline mode
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"

BASE_DIR = os.environ.get("RADSENRAG_ROOT", os.getcwd())   # repository / working-directory root
os.makedirs(os.path.join(BASE_DIR, "out_context_metrics"), exist_ok=True)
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

# Canonical M1-M15 model order (verbatim from server_doubts24.md Line 39)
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
    print("ROUND 24: EVALUATING FAITHFULNESS & RELEVANCE FOR ALL 30 RETRIEVAL SETS", flush=True)
    print("=" * 80, flush=True)

    start_total_time = time.time()

    # 1. Load Chunks
    print("\n1. Loading chunk corpus...", flush=True)
    chunks_path = os.environ.get("CHUNKS_PARQUET", os.path.join(BASE_DIR, "data/corpus/all_chunks.parquet"))  # not shipped; see REPRODUCE.md, Level 3
    chunks_df = pd.read_parquet(chunks_path)
    chunk_dict = dict(zip(chunks_df["chunk_id"], chunks_df["text"]))
    print(f"   Loaded {len(chunk_dict):,} chunks into lookup dictionary.", flush=True)

    # 2. Load Contexts Mapping
    print("\n2. Loading contexts mapping from contexts_used_final.csv...", flush=True)
    contexts_file = os.path.join(BASE_DIR, "data/generation/contexts_used_final.csv")
    contexts_df = pd.read_csv(contexts_file)
    print(f"   Loaded {len(contexts_df):,} chunk mappings.", flush=True)
    
    # Map (model, condition, question_id) -> list of chunk_ids
    grouped_contexts = contexts_df.groupby(["model", "condition", "question_id"])["chunk_id"].apply(list).to_dict()
    # Also map context_source: (model, condition) -> source
    source_map = contexts_df.groupby(["model", "condition"])["source"].first().to_dict()

    # 3. Load Round 19 Master QA Pairs
    print("\n3. Loading Round 19 Master QA Pairs...", flush=True)
    master_path = os.path.join(BASE_DIR, "data/evaluation/extras/master_qa_pairs_all_10_metrics.csv")
    master_df = pd.read_csv(master_path)
    print(f"   Master sheet has {len(master_df)} rows and {len(master_df.columns)} columns.", flush=True)

    # 4. Prepare Retrieval Rows
    # In master_df, questions are 1-147 in sequential order for each (Model, Shot_Type)
    retrieval_mask = master_df["Shot_Type"].isin(["Fewshot", "Zeroshot"])
    print(f"   Retrieval rows to evaluate: {retrieval_mask.sum()} (expected 4,410).", flush=True)
    print(f"   Closed-book rows (NA):      {(~retrieval_mask).sum()} (expected 2,205).", flush=True)

    # Checkpoint file for intermediate progress
    checkpoint_csv = os.path.join(BASE_DIR, "out_context_metrics/eval_checkpoint_r24.csv")
    completed_evals = {}
    if os.path.exists(checkpoint_csv):
        print(f"   Found existing checkpoint: {checkpoint_csv}", flush=True)
        ckpt_df = pd.read_csv(checkpoint_csv)
        for _, r in ckpt_df.iterrows():
            key = (r["model"], r["condition"], int(r["question_id"]))
            completed_evals[key] = {
                "faithfulness": r["faithfulness"],
                "raw_faithfulness": str(r.get("raw_faithfulness", "")),
                "relevance": r["relevance"],
                "raw_relevance": str(r.get("raw_relevance", ""))
            }
        print(f"   Loaded {len(completed_evals)} previously evaluated rows from checkpoint.", flush=True)

    # 5. Load Model & Tokenizer
    print("\n4. Loading Judge Model Qwen/Qwen2.5-7B-Instruct 4-bit NF4...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   Target Device: {device}", flush=True)
    torch.manual_seed(2026)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2026)

    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL, local_files_only=True)
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            JUDGE_MODEL,
            local_files_only=True,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True),
            device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            JUDGE_MODEL,
            local_files_only=True,
            torch_dtype=torch.float32,
            device_map="cpu"
        )
    model.eval()
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    def get_score(prompt):
        full_prompt = f"""<|im_start|>system
You are a strict evaluator. Return only a number.<|im_end|>
<|im_start|>user
{prompt}<|im_end|>
<|im_start|>assistant
"""
        inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        res = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return parse_score(res), res

    # 6. Evaluation Loop over All Retrieval Rows
    print("\n5. Running Evaluation on All 30 Retrieval Sets...", flush=True)
    eval_records = []
    call_durations = []
    empty_answers_count = 0
    nan_parse_count_f = 0
    nan_parse_count_r = 0

    # Build sequence of evaluation tasks
    eval_queue = []
    # Count rows per set to determine question_id 1..147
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
                "generated_answer": str(row["Generated_Answer"])
            })

    print(f"   Total items in evaluation queue: {len(eval_queue)}", flush=True)
    t_start_loop = time.time()

    for i, item in enumerate(eval_queue):
        m = item["model"]
        c = item["condition"]
        qid = item["question_id"]
        q = item["question"]
        a = item["generated_answer"]
        key = (m, c, qid)

        # Check if already in completed_evals
        if key in completed_evals:
            res = completed_evals[key]
            f_score = res["faithfulness"]
            raw_f = res["raw_faithfulness"]
            r_score = res["relevance"]
            raw_r = res["raw_relevance"]
        else:
            cids = grouped_contexts.get(key, [])
            ctx_str = "\n\n".join([chunk_dict.get(cid, "") for cid in cids if cid in chunk_dict])

            # Check empty answer
            is_empty = (not a.strip()) or (a.strip().lower() == "nan")
            if is_empty:
                empty_answers_count += 1
                f_score, raw_f = np.nan, "EMPTY_ANSWER"
                r_score, raw_r = np.nan, "EMPTY_ANSWER"
            else:
                # Faithfulness
                t0 = time.time()
                prompt_f = RAGAS_PROMPTS["faithfulness"].format(context=ctx_str, answer=a)
                f_score, raw_f = get_score(prompt_f)
                t1 = time.time()

                # Relevance
                prompt_r = RAGAS_PROMPTS["relevance"].format(question=q, answer=a)
                r_score, raw_r = get_score(prompt_r)
                t2 = time.time()

                call_durations.extend([t1 - t0, t2 - t1])
                if pd.isna(f_score): nan_parse_count_f += 1
                if pd.isna(r_score): nan_parse_count_r += 1

            completed_evals[key] = {
                "faithfulness": f_score,
                "raw_faithfulness": raw_f,
                "relevance": r_score,
                "raw_relevance": raw_r
            }

            # Periodic checkpoint save every 100 rows
            if len(completed_evals) % 100 == 0:
                ckpt_rows = []
                for (km, kc, kq), kv in completed_evals.items():
                    ckpt_rows.append({
                        "model": km,
                        "condition": kc,
                        "question_id": kq,
                        "faithfulness": kv["faithfulness"],
                        "raw_faithfulness": kv["raw_faithfulness"],
                        "relevance": kv["relevance"],
                        "raw_relevance": kv["raw_relevance"]
                    })
                pd.DataFrame(ckpt_rows).to_csv(checkpoint_csv, index=False)

        # Logging progress
        if (i + 1) % 100 == 0 or (i + 1) == len(eval_queue):
            elapsed = time.time() - t_start_loop
            avg_per_item = elapsed / (i + 1)
            rem_items = len(eval_queue) - (i + 1)
            eta_mins = (rem_items * avg_per_item) / 60
            print(f"   [{i+1}/{len(eval_queue)}] Evaluated ({m}, {c}, Q{qid}) | Elapsed: {elapsed:.1f}s | ETA: {eta_mins:.1f} min", flush=True)

    total_eval_time = time.time() - t_start_loop
    avg_call_time = np.mean(call_durations) if call_durations else 0.0
    print(f"\n   Evaluation complete in {total_eval_time:.2f}s ({total_eval_time/60:.2f} min).", flush=True)
    print(f"   Average call time: {avg_call_time:.3f}s per call.", flush=True)
    print(f"   Empty answers encountered: {empty_answers_count}", flush=True)
    print(f"   NaN parsing failures: Faithfulness={nan_parse_count_f}, Relevance={nan_parse_count_r}", flush=True)

    # Final checkpoint save
    ckpt_rows = []
    for (km, kc, kq), kv in completed_evals.items():
        ckpt_rows.append({
            "model": km,
            "condition": kc,
            "question_id": kq,
            "faithfulness": kv["faithfulness"],
            "raw_faithfulness": kv["raw_faithfulness"],
            "relevance": kv["relevance"],
            "raw_relevance": kv["raw_relevance"]
        })
    pd.DataFrame(ckpt_rows).to_csv(checkpoint_csv, index=False)

    # 7. Build New Columns for Master Sheet
    print("\n6. Constructing Master Sheet with New Columns...", flush=True)
    faith_col = []
    rel_col = []
    source_col = []
    refusal_col = []

    set_counters = {}
    for idx, row in master_df.iterrows():
        m = row["Model"]
        c = row["Shot_Type"]
        a = str(row["Generated_Answer"])
        is_ref = is_refusal_like(a)
        refusal_col.append(is_ref)

        if c in ["Fewshot", "Zeroshot"]:
            set_counters[(m, c)] = set_counters.get((m, c), 0) + 1
            qid = set_counters[(m, c)]
            res = completed_evals.get((m, c, qid), {"faithfulness": np.nan, "relevance": np.nan})
            faith_col.append(res["faithfulness"])
            rel_col.append(res["relevance"])
            source_col.append(source_map.get((m, c), "reconstructed_from_retrieval_code"))
        else:
            # Closed-book rows stay NA
            faith_col.append(np.nan)
            rel_col.append(np.nan)
            source_col.append("NA")

    # Output Sheet 1: master_qa_pairs_all_metrics_r24.csv
    master_r24 = master_df.copy()
    master_r24["Faithfulness_r24"] = faith_col
    master_r24["Relevance_r24"] = rel_col
    master_r24["context_source"] = source_col
    master_r24["refusal_like"] = refusal_col

    # Verify existing columns byte-identity
    existing_cols = master_df.columns.tolist()
    diff_count = 0
    for col in existing_cols:
        orig = master_df[col]
        new = master_r24[col]
        # Compare elementwise handling NaN
        diff = (orig != new) & ~(orig.isna() & new.isna())
        diff_count += diff.sum()

    print(f"   Diff count on existing master columns: {diff_count} changed cells (Expected: 0).", flush=True)
    out_master_path = os.path.join(BASE_DIR, "out_context_metrics/master_qa_pairs_all_metrics_r24.csv")
    master_r24.to_csv(out_master_path, index=False)
    print(f"   Saved Output Sheet 1 -> {out_master_path}", flush=True)

    # Output Sheet 2: context_metrics_means_r24.csv
    print("\n7. Computing context_metrics_means_r24.csv...", flush=True)
    means_records = []
    for m in M_ORDER:
        for c in ["Zeroshot", "Fewshot"]:
            sub = master_r24[(master_r24["Model"] == m) & (master_r24["Shot_Type"] == c)]
            if len(sub) == 0:
                continue
            mean_f = sub["Faithfulness_r24"].mean()
            mean_r = sub["Relevance_r24"].mean()
            mean_align = sub["Alignment"].mean()
            n_non_nan_f = sub["Faithfulness_r24"].notna().sum()
            n_non_nan_r = sub["Relevance_r24"].notna().sum()
            means_records.append({
                "model": m,
                "condition": c,
                "mean_faithfulness_r24": round(mean_f, 4),
                "mean_relevance_r24": round(mean_r, 4),
                "mean_alignment": round(mean_align, 4),
                "n_non_nan_faithfulness": int(n_non_nan_f),
                "n_non_nan_relevance": int(n_non_nan_r),
                "total_rows": len(sub)
            })
    means_df = pd.DataFrame(means_records)
    out_means_path = os.path.join(BASE_DIR, "out_context_metrics/context_metrics_means_r24.csv")
    means_df.to_csv(out_means_path, index=False)
    print(f"   Saved Output Sheet 2 ({len(means_df)} sets) -> {out_means_path}", flush=True)

    # Output Sheet 3: figure_5_six_panel_data_r24.csv
    print("\n8. Generating figure_5_six_panel_data_r24.csv...", flush=True)
    # Filter and sort rows by canonical M1-M15 order
    fig5_rows = []
    for m in M_ORDER:
        for c in ["Zeroshot", "Fewshot"]:
            sub = master_r24[(master_r24["Model"] == m) & (master_r24["Shot_Type"] == c)]
            for q_idx, (_, r) in enumerate(sub.iterrows(), 1):
                fig5_rows.append({
                    "model": m,
                    "condition": c,
                    "question_id": q_idx,
                    "question": r["Question"],
                    "Correctness": r["Correctness"],
                    "Completeness": r["Completeness"],
                    "Alignment": r["Alignment"],
                    "Hallucination": r["Hallucination"],
                    "Faithfulness_r24": r["Faithfulness_r24"],
                    "Relevance_r24": r["Relevance_r24"]
                })
    fig5_df = pd.DataFrame(fig5_rows)
    out_fig5_path = os.path.join(BASE_DIR, "out_context_metrics/figure_5_six_panel_data_r24.csv")
    fig5_df.to_csv(out_fig5_path, index=False)
    print(f"   Saved Output Sheet 3 ({len(fig5_df)} rows) -> {out_fig5_path}", flush=True)

    # Output Sheet 4: judge_samples.csv (Seed 2027, 30 sample rows)
    print("\n9. Sampling 30 rows for judge_samples.csv (seed 2027)...", flush=True)
    random.seed(2027)
    np.random.seed(2027)

    # Must cover 15 ZS, 15 FS, at least 10 different models, including 3 BioMedLM/BioGPT rows
    # Filter retrieval items
    zs_items = [it for it in eval_queue if it["condition"] == "Zeroshot"]
    fs_items = [it for it in eval_queue if it["condition"] == "Fewshot"]

    # Stratified selection
    target_special = ["stanford-crfm_BioMedLM", "microsoft_BioGPT-Large", "microsoft_BioGPT-Large-PubMedQA"]
    special_zs = [it for it in zs_items if it["model"] in target_special]
    special_fs = [it for it in fs_items if it["model"] in target_special]

    chosen_special = random.sample(special_zs, 2) + random.sample(special_fs, 1) # 3 special rows
    chosen_zs = [x for x in chosen_special if x["condition"] == "Zeroshot"]
    chosen_fs = [x for x in chosen_special if x["condition"] == "Fewshot"]

    remaining_zs = [x for x in zs_items if x not in chosen_zs]
    remaining_fs = [x for x in fs_items if x not in chosen_fs]

    # Sample remaining to reach 15 ZS and 15 FS
    # Ensure wide model coverage
    def select_diverse(candidates, n_needed, already_selected_models):
        selected = []
        models_available = list(set(x["model"] for x in candidates))
        random.shuffle(models_available)
        for mod in models_available:
            if len(selected) >= n_needed: break
            pool = [x for x in candidates if x["model"] == mod and x not in selected]
            if pool:
                selected.append(random.choice(pool))
        while len(selected) < n_needed:
            rem = [x for x in candidates if x not in selected]
            selected.append(random.choice(rem))
        return selected

    chosen_zs += select_diverse(remaining_zs, 15 - len(chosen_zs), [x["model"] for x in chosen_zs])
    chosen_fs += select_diverse(remaining_fs, 15 - len(chosen_fs), [x["model"] for x in chosen_fs])

    sample_30 = chosen_zs + chosen_fs
    unique_models = len(set(x["model"] for x in sample_30))
    special_count = sum(1 for x in sample_30 if x["model"] in target_special)
    print(f"   Sampled {len(sample_30)} rows: {len(chosen_zs)} ZS, {len(chosen_fs)} FS, {unique_models} models, {special_count} BioMedLM/BioGPT rows.", flush=True)

    judge_samples_rows = []
    for it in sample_30:
        km, kc, kq = it["model"], it["condition"], it["question_id"]
        cids = grouped_contexts.get((km, kc, kq), [])
        ctx_str = "\n\n".join([chunk_dict.get(cid, "") for cid in cids if cid in chunk_dict])
        a = it["generated_answer"]
        q = it["question"]
        res = completed_evals.get((km, kc, kq), {})

        prompt_f = RAGAS_PROMPTS["faithfulness"].format(context=ctx_str, answer=a)
        prompt_r = RAGAS_PROMPTS["relevance"].format(question=q, answer=a)

        judge_samples_rows.append({
            "model": km,
            "condition": kc,
            "question_id": kq,
            "context": ctx_str,
            "answer": a,
            "prompt_faithfulness": prompt_f,
            "prompt_relevance": prompt_r,
            "raw_output_faithfulness": res.get("raw_faithfulness", ""),
            "raw_output_relevance": res.get("raw_relevance", ""),
            "score_faithfulness": res.get("faithfulness", np.nan),
            "score_relevance": res.get("relevance", np.nan)
        })

    samples_df = pd.DataFrame(judge_samples_rows)
    out_samples_path = os.path.join(BASE_DIR, "out_context_metrics/judge_samples.csv")
    samples_df.to_csv(out_samples_path, index=False)
    print(f"   Saved Verification Output 2 -> {out_samples_path}", flush=True)

    # Output Sheet 5: sanity_checks_r24.csv
    print("\n10. Generating sanity_checks_r24.csv...", flush=True)
    sanity_rows = []
    for m in M_ORDER:
        for c in ["Zeroshot", "Fewshot"]:
            sub = master_r24[(master_r24["Model"] == m) & (master_r24["Shot_Type"] == c)]
            if len(sub) == 0: continue
            f_vals = sub["Faithfulness_r24"].dropna()
            r_vals = sub["Relevance_r24"].dropna()

            sanity_rows.append({
                "model": m,
                "condition": c,
                "faithfulness_min": round(f_vals.min(), 4) if len(f_vals) > 0 else np.nan,
                "faithfulness_max": round(f_vals.max(), 4) if len(f_vals) > 0 else np.nan,
                "faithfulness_mean": round(f_vals.mean(), 4) if len(f_vals) > 0 else np.nan,
                "faithfulness_n_nan": int(sub["Faithfulness_r24"].isna().sum()),
                "relevance_min": round(r_vals.min(), 4) if len(r_vals) > 0 else np.nan,
                "relevance_max": round(r_vals.max(), 4) if len(r_vals) > 0 else np.nan,
                "relevance_mean": round(r_vals.mean(), 4) if len(r_vals) > 0 else np.nan,
                "relevance_n_nan": int(sub["Relevance_r24"].isna().sum()),
                "all_faith_in_0_1": bool((f_vals >= 0.0).all() and (f_vals <= 1.0).all()),
                "all_rel_in_0_1": bool((r_vals >= 0.0).all() and (r_vals <= 1.0).all())
            })
    sanity_df = pd.DataFrame(sanity_rows)
    out_sanity_path = os.path.join(BASE_DIR, "out_context_metrics/sanity_checks_r24.csv")
    sanity_df.to_csv(out_sanity_path, index=False)
    print(f"   Saved Verification Output 3 -> {out_sanity_path}", flush=True)

    # Output Sheet 6: comparison_with_old_scores.csv
    print("\n11. Generating comparison_with_old_scores.csv...", flush=True)
    comp_rows = []
    for m in M_ORDER:
        for c in ["Zeroshot", "Fewshot"]:
            sub = master_r24[(master_r24["Model"] == m) & (master_r24["Shot_Type"] == c)]
            if len(sub) == 0: continue

            # Old vs New
            old_f = sub["Faithfulness"]
            new_f = sub["Faithfulness_r24"]
            old_r = sub["Relevance"]
            new_r = sub["Relevance_r24"]

            # Overridden refusals in old data: answer was refusal and old score was 0.0
            refusal_mask = sub["refusal_like"]
            f_overrides = (refusal_mask & (old_f == 0.0)).sum()
            r_overrides = (refusal_mask & (old_r == 0.0)).sum()

            # Pairwise complete rows for Spearman
            valid_f = ~(old_f.isna() | new_f.isna())
            if valid_f.sum() > 2:
                sp_f, _ = spearmanr(old_f[valid_f], new_f[valid_f])
            else:
                sp_f = np.nan

            valid_r = ~(old_r.isna() | new_r.isna())
            if valid_r.sum() > 2:
                sp_r, _ = spearmanr(old_r[valid_r], new_r[valid_r])
            else:
                sp_r = np.nan

            mean_diff_f = (new_f - old_f).mean()
            mean_diff_r = (new_r - old_r).mean()

            comp_rows.append({
                "model": m,
                "condition": c,
                "faithfulness_spearman": round(sp_f, 4) if not np.isnan(sp_f) else np.nan,
                "faithfulness_mean_diff (new - old)": round(mean_diff_f, 4),
                "relevance_spearman": round(sp_r, 4) if not np.isnan(sp_r) else np.nan,
                "relevance_mean_diff (new - old)": round(mean_diff_r, 4),
                "refusal_override_rows_f": int(f_overrides),
                "refusal_override_rows_r": int(r_overrides)
            })
    comp_df = pd.DataFrame(comp_rows)
    out_comp_path = os.path.join(BASE_DIR, "out_context_metrics/comparison_with_old_scores.csv")
    comp_df.to_csv(out_comp_path, index=False)
    print(f"   Saved Verification Output 4 -> {out_comp_path}", flush=True)

    total_wall_time = time.time() - start_total_time
    print("\n" + "=" * 80, flush=True)
    print(f"ROUND 24 EVALUATION COMPLETE IN {total_wall_time:.2f}s ({total_wall_time/60:.2f} min)", flush=True)
    print("=" * 80, flush=True)

if __name__ == "__main__":
    main()
