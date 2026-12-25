#!/usr/bin/env python3
"""
RadSEN-RAG Round 38 - Part 2: True Contexts of 20 Original Sets and Faithfulness/Relevance
========================================================================================
Addresses Section 2 of server_doubts38.md:
1. Export stored Retrieved_Chunk_IDs and Retrieved_PMIDs for the 20 original sets to
   contexts_original_run_stored.csv (model, condition, question_id, rank, chunk_id).
   Verify generation script evidence.
   Report paper-level hit rate (share of questions with >= 1 chunk from gold paper)
   per set and overall, next to the hit rates of the reconstructed lists.
2. Run 14_ragas_metrics_local.py unchanged (FP4, float32 compute, max_new_tokens=50,
   sampling seeds 0 to 2 at temp=0.1, and greedy) on the 300 rows of round 33 with
   stored contexts. Report exact agreement with stored values.
   If any config achieves >= 90%, run on all 2,940 answers.
3. Run shipped evaluator 06_evaluation_context_metrics_r24.py (NF4, greedy, max_new_tokens=20)
   on all 2,940 original-set answers with stored contexts, merge the 1,470 regenerated-set
   values from round 33, and deliver:
   - faithfulness_relevance_all_4410_stored_contexts.csv
   - faithfulness_relevance_per_set_means_45sets.csv
"""

import os
import sys
import re
import json
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Robust BASE_DIR resolver
cur_dir = os.path.abspath(os.path.dirname(__file__))
while cur_dir != "/" and not os.path.exists(os.path.join(cur_dir, "release")):
    cur_dir = os.path.dirname(cur_dir)
BASE_DIR = cur_dir
ROUND38_DIR = os.path.join(BASE_DIR, "documentation/pull/round38")
TABLES_DIR = os.path.join(ROUND38_DIR, "tables")
CHECKPOINTS_DIR = os.path.join(ROUND38_DIR, "checkpoints")
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

JUDGE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
HF_CACHE_SNAPSHOT = "<WORKSPACE>"
if os.path.exists(HF_CACHE_SNAPSHOT):
    JUDGE_MODEL = HF_CACHE_SNAPSHOT

CHUNKS_PARQUET = os.path.join(BASE_DIR, "analysis/01_data/processed/chunks/all_chunks.parquet")
GOLDEN_QA_CSV = os.path.join(BASE_DIR, "release/RISK-RAG/data/benchmark/golden_qa.csv")
CONTEXTS_USED_FINAL = os.path.join(BASE_DIR, "documentation/pull/round28/tables/contexts_used_final.csv")
R33_300ROWS = os.path.join(BASE_DIR, "documentation/pull/round33/tables/faithfulness_relevance_determinism_300rows.csv")
R33_4410_CSV = os.path.join(BASE_DIR, "documentation/pull/round33/tables/faithfulness_relevance_all_4410_round33.csv")
INDIVIDUAL_METRICS_DIR = os.path.join(BASE_DIR, "release/RISK-RAG/stage7_portal/backend/api/assets/sheets/individual_metrics")

ORIGINAL_MODELS = [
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

ALL_15_MODELS = [
    "BioMistral_BioMistral-7B-DARE",
    "ContactDoctor_Bio-Medical-Llama-3-8B",
    "deepseek-ai_deepseek-coder-6.7b-instruct",
    "deepseek-ai_deepseek-llm-7b-chat",
    "gemma3_27b",
    "gpt-oss_120b",
    "llama3.1_8b",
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

def parse_score(text):
    if not text or str(text).strip() == "":
        return np.nan
    m = re.search(r"(\d+(\.\d+)?)", str(text).strip())
    if m:
        try:
            val = float(m.group(1))
            return max(0.0, min(1.0, val))
        except ValueError:
            return np.nan
    return np.nan

def main():
    print("=" * 80)
    print("RadSEN-RAG Round 38: Part 2 True Contexts & Faithfulness/Relevance Recovery")
    print("=" * 80)

    # 1. Load Chunks
    print(f"Loading chunks from: {CHUNKS_PARQUET}")
    chunks_df = pd.read_parquet(CHUNKS_PARQUET)
    chunk_dict = dict(zip(chunks_df["chunk_id"], chunks_df["text"]))
    print(f"Loaded {len(chunk_dict)} unique chunks.")

    # 2. Sub-item 2.1: Export contexts_original_run_stored.csv
    print("\n--- Sub-item 2.1: Exporting Stored Contexts for 20 Original Sets ---")
    stored_contexts_records = []
    stored_per_question = {} # key: (model, condition, question_id) -> dict of info

    for m in ALL_15_MODELS:
        for c in ["fewshot", "zeroshot"]:
            fname = f"{m}_{c}_individual_metrics.csv"
            fpath = os.path.join(INDIVIDUAL_METRICS_DIR, fname)
            
            # If not in individual_metrics, fallback to model_outputs_annotated
            if not os.path.exists(fpath):
                cond_dir = "Fewshot" if c == "fewshot" else "Zeroshot"
                fpath = os.path.join(BASE_DIR, f"analysis/08_results_context_based/model_outputs_annotated/{cond_dir}/answers_{m}.csv")

            if not os.path.exists(fpath):
                print(f"Warning: File not found for {m} {c} at {fpath}")
                continue

            df_set = pd.read_csv(fpath)
            
            # Find chunk id column
            chunk_col = None
            for col_candidate in ["Retrieved_Chunk_IDs", "retrieved_chunk_ids"]:
                if col_candidate in df_set.columns:
                    chunk_col = col_candidate
                    break

            pmid_col = None
            for col_candidate in ["Retrieved_PMIDs", "retrieved_pmids"]:
                if col_candidate in df_set.columns:
                    pmid_col = col_candidate
                    break

            for idx, row in df_set.iterrows():
                qid = idx + 1
                cids_raw = str(row[chunk_col]) if chunk_col and pd.notnull(row[chunk_col]) else ""
                pmids_raw = str(row[pmid_col]) if pmid_col and pd.notnull(row[pmid_col]) else ""
                
                # Split chunks by pipe or semicolon
                delimiter = "|" if "|" in cids_raw else ";"
                cids_list = [c_id.strip() for c_id in cids_raw.split(delimiter) if c_id.strip()]

                pmid_delim = "|" if "|" in pmids_raw else ";"
                pmids_list = [p_id.strip() for p_id in pmids_raw.split(pmid_delim) if p_id.strip()]

                cond_standard = "Fewshot" if c == "fewshot" else "Zeroshot"
                key = (m, cond_standard, qid)

                stored_per_question[key] = {
                    "model": m,
                    "condition": cond_standard,
                    "question_id": qid,
                    "question": row["question"],
                    "golden_answer": row["golden_answer"],
                    "generated_answer": row["generated_answer"],
                    "stored_faithfulness": row.get("Faithfulness", np.nan),
                    "stored_relevance": row.get("Relevance", np.nan),
                    "chunk_ids": cids_list,
                    "pmids": pmids_list
                }

                # Only export chunks for the 20 original sets to contexts_original_run_stored.csv
                if m in ORIGINAL_MODELS:
                    for rank, cid in enumerate(cids_list, start=1):
                        stored_contexts_records.append({
                            "model": m,
                            "condition": cond_standard,
                            "question_id": qid,
                            "rank": rank,
                            "chunk_id": cid
                        })

    stored_contexts_df = pd.DataFrame(stored_contexts_records)
    out_contexts_stored_path = os.path.join(TABLES_DIR, "contexts_original_run_stored.csv")
    stored_contexts_df.to_csv(out_contexts_stored_path, index=False)
    print(f"Exported {len(stored_contexts_df)} chunk rows to: {out_contexts_stored_path}")

    # Compute paper-level hit rate next to reconstructed lists
    print("Computing paper-level hit rates (stored vs reconstructed)...")
    golden_df = pd.read_csv(GOLDEN_QA_CSV)
    gold_pmids_per_q = {}
    for _, grow in golden_df.iterrows():
        qid = int(grow["question_id"])
        g_pmids = str(grow.get("gold_pmids", ""))
        p_list = set(re.findall(r"(?:PMC\d+|PMID\d+|\d+)", g_pmids))
        gold_pmids_per_q[qid] = p_list

    # Reconstructed lists
    cuf_df = pd.read_csv(CONTEXTS_USED_FINAL)
    cuf_grouped = {}
    for (m, cond, qid), grp in cuf_df.groupby(["model", "condition", "question_id"]):
        c_str = str(grp["chunk_id"].iloc[0])
        del_c = ";" if ";" in c_str else "|"
        cuf_grouped[(m, cond, int(qid))] = [c.strip() for c in c_str.split(del_c) if c.strip()]

    hit_rate_rows = []
    for m in ORIGINAL_MODELS:
        for cond in ["Fewshot", "Zeroshot"]:
            stored_hits = 0
            recon_hits = 0
            for qid in range(1, 148):
                g_pmids = gold_pmids_per_q.get(qid, set())
                
                # Stored hit check
                s_info = stored_per_question.get((m, cond, qid), {})
                s_cids = s_info.get("chunk_ids", [])
                s_pmids = s_info.get("pmids", [])
                
                # Extract PMIDs from chunk_ids (e.g. PMC11106755_0001 -> PMC11106755)
                s_all_pmids = set(s_pmids)
                for cid in s_cids:
                    base_id = cid.split("_")[0]
                    s_all_pmids.add(base_id)
                
                if len(s_all_pmids & g_pmids) > 0:
                    stored_hits += 1

                # Reconstructed hit check
                r_cids = cuf_grouped.get((m, cond, qid), [])
                r_all_pmids = set()
                for cid in r_cids:
                    base_id = cid.split("_")[0]
                    r_all_pmids.add(base_id)

                if len(r_all_pmids & g_pmids) > 0:
                    recon_hits += 1

            hit_rate_rows.append({
                "model": m,
                "condition": cond,
                "total_questions": 147,
                "stored_hits": stored_hits,
                "stored_hit_rate": stored_hits / 147.0,
                "reconstructed_hits": recon_hits,
                "reconstructed_hit_rate": recon_hits / 147.0,
                "hit_rate_diff (stored - recon)": (stored_hits - recon_hits) / 147.0
            })

    hit_rate_df = pd.DataFrame(hit_rate_rows)
    # Overall summary row
    overall_stored_hits = hit_rate_df["stored_hits"].sum()
    overall_recon_hits = hit_rate_df["reconstructed_hits"].sum()
    total_q_all = len(hit_rate_df) * 147
    overall_row = {
        "model": "OVERALL_20_SETS",
        "condition": "all",
        "total_questions": total_q_all,
        "stored_hits": overall_stored_hits,
        "stored_hit_rate": overall_stored_hits / total_q_all,
        "reconstructed_hits": overall_recon_hits,
        "reconstructed_hit_rate": overall_recon_hits / total_q_all,
        "hit_rate_diff (stored - recon)": (overall_stored_hits - overall_recon_hits) / total_q_all
    }
    hit_rate_df = pd.concat([hit_rate_df, pd.DataFrame([overall_row])], ignore_index=True)
    hit_rate_path = os.path.join(TABLES_DIR, "retrieval_hit_rates_stored_vs_reconstructed.csv")
    hit_rate_df.to_csv(hit_rate_path, index=False)
    print(f"Saved hit rates table to: {hit_rate_path}")

    # 3. Sub-item 2.2: Test 14_ragas_metrics_local.py on 300 rows
    print("\n--- Sub-item 2.2: Testing 14_ragas_metrics_local.py on 300 rows ---")
    det_df = pd.read_csv(R33_300ROWS)
    print(f"Loaded {len(det_df)} rows from: {R33_300ROWS}")

    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL)

    # Load model in FP4 with float32 compute (per server_doubts38.md: "FP4 with float32 compute")
    quant_fp4 = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="fp4",
        bnb_4bit_compute_dtype=torch.float32
    )
    print(f"Loading Judge Model in FP4 (float32 compute) on GPU 0...")
    torch.cuda.empty_cache()
    model_fp4 = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL,
        quantization_config=quant_fp4,
        device_map={"": 0}
    )
    model_fp4.eval()

    configs_to_test = [
        {"name": "temp0.1_seed0_tokens50", "do_sample": True, "temperature": 0.1, "seed": 0, "max_tokens": 50},
        {"name": "temp0.1_seed1_tokens50", "do_sample": True, "temperature": 0.1, "seed": 1, "max_tokens": 50},
        {"name": "temp0.1_seed2_tokens50", "do_sample": True, "temperature": 0.1, "seed": 2, "max_tokens": 50},
        {"name": "greedy_tokens50", "do_sample": False, "temperature": None, "seed": None, "max_tokens": 50}
    ]

    checkpoint_300rows_path = os.path.join(CHECKPOINTS_DIR, "ragas_300rows_eval_checkpoint.json")
    if os.path.exists(checkpoint_300rows_path):
        with open(checkpoint_300rows_path, "r") as f:
            r300_eval_results = json.load(f)
        print(f"Loaded existing 300 rows checkpoint with keys: {list(r300_eval_results.keys())}")
    else:
        r300_eval_results = {}

    for cfg in configs_to_test:
        cname = cfg["name"]
        if f"faith_{cname}" in r300_eval_results and f"rel_{cname}" in r300_eval_results:
            print(f"Config {cname} already evaluated in checkpoint, skipping.")
            continue

        print(f"Testing configuration: {cname} on 300 rows...")
        if cfg["seed"] is not None:
            torch.manual_seed(cfg["seed"])
            torch.cuda.manual_seed_all(cfg["seed"])

        f_scores = []
        r_scores = []
        
        for _, row in tqdm(det_df.iterrows(), total=len(det_df), desc=cname):
            m = row["model"]
            c = row["condition"]
            qid = int(row["question_id"])
            s_info = stored_per_question.get((m, c, qid), {})
            
            q = s_info.get("question", "")
            a = str(s_info.get("generated_answer", ""))
            cids = s_info.get("chunk_ids", [])
            ctx_str = "\n\n".join([chunk_dict.get(cid, "") for cid in cids if cid in chunk_dict])

            if (not a.strip()) or (a.strip().lower() == "nan"):
                f_scores.append(np.nan)
                r_scores.append(np.nan)
                continue

            # Faithfulness
            prompt_f = f"<|im_start|>system\nYou are a strict evaluator. Return only a number.<|im_end|>\n<|im_start|>user\n{RAGAS_PROMPTS['faithfulness'].format(context=ctx_str, answer=a)}<|im_end|>\n<|im_start|>assistant\n"
            inp_f = tokenizer(prompt_f, return_tensors="pt").to(model_fp4.device)
            gen_kwargs = {
                "max_new_tokens": cfg["max_tokens"],
                "do_sample": cfg["do_sample"],
                "pad_token_id": tokenizer.eos_token_id
            }
            if cfg["temperature"] is not None and cfg["do_sample"]:
                gen_kwargs["temperature"] = cfg["temperature"]
            
            with torch.inference_mode():
                out_f = model_fp4.generate(**inp_f, **gen_kwargs)
            res_f = tokenizer.decode(out_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            f_scores.append(parse_score(res_f))

            # Relevance
            prompt_r = f"<|im_start|>system\nYou are a strict evaluator. Return only a number.<|im_end|>\n<|im_start|>user\n{RAGAS_PROMPTS['relevance'].format(question=q, answer=a)}<|im_end|>\n<|im_start|>assistant\n"
            inp_r = tokenizer(prompt_r, return_tensors="pt").to(model_fp4.device)
            with torch.inference_mode():
                out_r = model_fp4.generate(**inp_r, **gen_kwargs)
            res_r = tokenizer.decode(out_r[0][inp_r["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            r_scores.append(parse_score(res_r))

        r300_eval_results[f"faith_{cname}"] = f_scores
        r300_eval_results[f"rel_{cname}"] = r_scores
        with open(checkpoint_300rows_path, "w") as f:
            json.dump(r300_eval_results, f)

    # Compare 300 rows agreement with stored values
    r300_agreement_records = []
    stored_faith = []
    stored_rel = []
    for _, r in det_df.iterrows():
        s_info = stored_per_question.get((r["model"], r["condition"], int(r["question_id"])), {})
        stored_faith.append(s_info.get("stored_faithfulness", np.nan))
        stored_rel.append(s_info.get("stored_relevance", np.nan))
    stored_faith = np.array(stored_faith, dtype=float)
    stored_rel = np.array(stored_rel, dtype=float)

    for cfg in configs_to_test:
        cname = cfg["name"]
        pred_f = np.array(r300_eval_results[f"faith_{cname}"])
        pred_r = np.array(r300_eval_results[f"rel_{cname}"])
        
        f_match = ((np.abs(pred_f - stored_faith) <= 1e-6) | (np.isnan(pred_f) & np.isnan(stored_faith))).sum()
        r_match = ((np.abs(pred_r - stored_rel) <= 1e-6) | (np.isnan(pred_r) & np.isnan(stored_rel))).sum()
        both_match = (((np.abs(pred_f - stored_faith) <= 1e-6) | (np.isnan(pred_f) & np.isnan(stored_faith))) & 
                      ((np.abs(pred_r - stored_rel) <= 1e-6) | (np.isnan(pred_r) & np.isnan(stored_rel)))).sum()

        r300_agreement_records.append({
            "configuration": cname,
            "total_rows": len(det_df),
            "faithfulness_exact_matches": f_match,
            "faithfulness_match_pct": f_match / len(det_df) * 100,
            "relevance_exact_matches": r_match,
            "relevance_match_pct": r_match / len(det_df) * 100,
            "both_exact_matches": both_match,
            "both_match_pct": both_match / len(det_df) * 100,
            "reproduces_ge_90pct": (f_match / len(det_df) >= 0.90) and (r_match / len(det_df) >= 0.90)
        })

    r300_agreement_df = pd.DataFrame(r300_agreement_records)
    r300_agreement_path = os.path.join(TABLES_DIR, "faithfulness_relevance_14ragas_determinism_300rows.csv")
    r300_agreement_df.to_csv(r300_agreement_path, index=False)
    print(f"Saved 300 rows agreement table to: {r300_agreement_path}")

    # Check if any configuration achieves >= 90%
    high_perf = r300_agreement_df[r300_agreement_df["reproduces_ge_90pct"] == True]
    if len(high_perf) > 0:
        best_cfg_row = high_perf.sort_values(by="both_match_pct", ascending=False).iloc[0]
        best_cfg_name = best_cfg_row["configuration"]
        print(f"Configuration {best_cfg_name} achieved >= 90% reproduction! Running on all 2,940 answers...")
        best_cfg = next(c for c in configs_to_test if c["name"] == best_cfg_name)
        # Evaluate all 2,940 with best_cfg
        r14_all_records = []
        for m in ORIGINAL_MODELS:
            for cond in ["Fewshot", "Zeroshot"]:
                for qid in range(1, 148):
                    key = (m, cond, qid)
                    s_info = stored_per_question.get(key, {})
                    q = s_info.get("question", "")
                    a = str(s_info.get("generated_answer", ""))
                    cids = s_info.get("chunk_ids", [])
                    ctx_str = "\n\n".join([chunk_dict.get(cid, "") for cid in cids if cid in chunk_dict])
                    if (not a.strip()) or (a.strip().lower() == "nan"):
                        f_v, r_v = np.nan, np.nan
                    else:
                        prompt_f = f"<|im_start|>system\nYou are a strict evaluator. Return only a number.<|im_end|>\n<|im_start|>user\n{RAGAS_PROMPTS['faithfulness'].format(context=ctx_str, answer=a)}<|im_end|>\n<|im_start|>assistant\n"
                        inp_f = tokenizer(prompt_f, return_tensors="pt").to(model_fp4.device)
                        gen_kwargs = {
                            "max_new_tokens": best_cfg["max_tokens"],
                            "do_sample": best_cfg["do_sample"],
                            "pad_token_id": tokenizer.eos_token_id
                        }
                        if best_cfg["temperature"] is not None and best_cfg["do_sample"]:
                            gen_kwargs["temperature"] = best_cfg["temperature"]
                        with torch.inference_mode():
                            out_f = model_fp4.generate(**inp_f, **gen_kwargs)
                        f_v = parse_score(tokenizer.decode(out_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True).strip())

                        prompt_r = f"<|im_start|>system\nYou are a strict evaluator. Return only a number.<|im_end|>\n<|im_start|>user\n{RAGAS_PROMPTS['relevance'].format(question=q, answer=a)}<|im_end|>\n<|im_start|>assistant\n"
                        inp_r = tokenizer(prompt_r, return_tensors="pt").to(model_fp4.device)
                        with torch.inference_mode():
                            out_r = model_fp4.generate(**inp_r, **gen_kwargs)
                        r_v = parse_score(tokenizer.decode(out_r[0][inp_r["input_ids"].shape[1]:], skip_special_tokens=True).strip())

                    r14_all_records.append({
                        "model": m, "condition": cond, "question_id": qid,
                        "pred_faith": f_v, "pred_rel": r_v,
                        "stored_faith": s_info.get("stored_faithfulness", np.nan),
                        "stored_rel": s_info.get("stored_relevance", np.nan)
                    })
        # Save agreement table per set
        df_r14_all = pd.DataFrame(r14_all_records)
        r14_set_records = []
        for (m, cond), grp in df_r14_all.groupby(["model", "condition"]):
            f_m = ((np.abs(grp["pred_faith"] - grp["stored_faith"]) <= 1e-6) | (grp["pred_faith"].isna() & grp["stored_faith"].isna())).sum()
            r_m = ((np.abs(grp["pred_rel"] - grp["stored_rel"]) <= 1e-6) | (grp["pred_rel"].isna() & grp["stored_rel"].isna())).sum()
            r14_set_records.append({
                "model": m, "condition": cond, "total_rows": len(grp),
                "faithfulness_exact_matches": f_m, "faithfulness_match_pct": f_m / len(grp) * 100,
                "relevance_exact_matches": r_m, "relevance_match_pct": r_m / len(grp) * 100
            })
        pd.DataFrame(r14_set_records).to_csv(os.path.join(TABLES_DIR, "faithfulness_relevance_14ragas_agreement_20sets.csv"), index=False)
    else:
        print("None of the tested 14_ragas_metrics_local configurations achieved >= 90% reproduction on the 300 rows.")

    del model_fp4
    torch.cuda.empty_cache()

    # 4. Sub-item 2.3: Run shipped evaluator 06_evaluation_context_metrics_r24.py on all 2,940 answers
    print("\n--- Sub-item 2.3: Running Shipped Evaluator (06_evaluation_context_metrics_r24.py, NF4) on All 2,940 Answers ---")
    quant_nf4 = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    print(f"Loading Judge Model in NF4 on GPU 0...")
    torch.cuda.empty_cache()
    model_nf4 = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL,
        quantization_config=quant_nf4,
        torch_dtype=torch.float16,
        device_map={"": 0}
    )
    model_nf4.eval()

    r24_eval_records = []
    checkpoint_2940_path = os.path.join(CHECKPOINTS_DIR, "r24_stored_contexts_eval_checkpoint.csv")
    completed_evals = {}
    if os.path.exists(checkpoint_2940_path):
        chk_df = pd.read_csv(checkpoint_2940_path)
        for _, crow in chk_df.iterrows():
            cd = crow.to_dict()
            cd["faithfulness"] = parse_score(str(cd.get("faithfulness", "")))
            cd["relevance"] = parse_score(str(cd.get("relevance", "")))
            completed_evals[(crow["model"], crow["condition"], int(crow["question_id"]))] = cd
        print(f"Resuming from checkpoint with {len(completed_evals)} already evaluated rows.")

    for m in ORIGINAL_MODELS:
        print(f"Evaluating {m} on stored contexts (NF4, greedy)...")
        for cond in ["Fewshot", "Zeroshot"]:
            for qid in range(1, 148):
                key = (m, cond, qid)
                if key in completed_evals:
                    r24_eval_records.append(completed_evals[key])
                    continue

                s_info = stored_per_question.get(key, {})
                q = s_info.get("question", "")
                a = str(s_info.get("generated_answer", ""))
                cids = s_info.get("chunk_ids", [])
                ctx_str = "\n\n".join([chunk_dict.get(cid, "") for cid in cids if cid in chunk_dict])

                is_empty = (not a.strip()) or (a.strip().lower() == "nan")
                if is_empty:
                    f_val, raw_f = np.nan, "EMPTY"
                    r_val, raw_r = np.nan, "EMPTY"
                else:
                    # Faithfulness
                    prompt_f = f"<|im_start|>system\nYou are a strict evaluator. Return only a number.<|im_end|>\n<|im_start|>user\n{RAGAS_PROMPTS['faithfulness'].format(context=ctx_str, answer=a)}<|im_end|>\n<|im_start|>assistant\n"
                    inp_f = tokenizer(prompt_f, return_tensors="pt").to(model_nf4.device)
                    with torch.inference_mode():
                        out_f = model_nf4.generate(**inp_f, max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.eos_token_id)
                    raw_f = tokenizer.decode(out_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                    f_val = parse_score(raw_f)

                    # Relevance
                    prompt_r = f"<|im_start|>system\nYou are a strict evaluator. Return only a number.<|im_end|>\n<|im_start|>user\n{RAGAS_PROMPTS['relevance'].format(question=q, answer=a)}<|im_end|>\n<|im_start|>assistant\n"
                    inp_r = tokenizer(prompt_r, return_tensors="pt").to(model_nf4.device)
                    with torch.inference_mode():
                        out_r = model_nf4.generate(**inp_r, max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.eos_token_id)
                    raw_r = tokenizer.decode(out_r[0][inp_r["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                    r_val = parse_score(raw_r)

                rec = {
                    "model": m,
                    "condition": cond,
                    "question_id": qid,
                    "faithfulness": f_val,
                    "raw_faithfulness": raw_f,
                    "relevance": r_val,
                    "raw_relevance": raw_r,
                    "stored_faithfulness": s_info.get("stored_faithfulness", np.nan),
                    "stored_relevance": s_info.get("stored_relevance", np.nan),
                    "context_source": "stored_contexts_original_run",
                    "source": "original"
                }
                r24_eval_records.append(rec)
                completed_evals[key] = rec

        # Save checkpoint after each model
        pd.DataFrame(list(completed_evals.values())).to_csv(checkpoint_2940_path, index=False)

    del model_nf4
    torch.cuda.empty_cache()

    # 5. Merge with the 1,470 regenerated-set values from round 33
    print("\nMerging with 1,470 regenerated-set values from round 33...")
    r33_4410_df = pd.read_csv(R33_4410_CSV)
    regen_1470_df = r33_4410_df[~r33_4410_df["model"].isin(ORIGINAL_MODELS)].copy()
    regen_1470_df["context_source"] = "reconstructed_round33"

    orig_2940_df = pd.DataFrame(r24_eval_records)
    all_4410_df = pd.concat([orig_2940_df, regen_1470_df], ignore_index=True)

    out_4410_path = os.path.join(TABLES_DIR, "faithfulness_relevance_all_4410_stored_contexts.csv")
    all_4410_df.to_csv(out_4410_path, index=False)
    print(f"Saved: {out_4410_path} ({len(all_4410_df)} rows)")

    # 6. Compute 45 per-set means next to stored values and round-33 values
    print("Computing 45 per-set means...")
    # Load round 33 set means
    r33_means_path = os.path.join(BASE_DIR, "documentation/pull/round33/tables/faithfulness_relevance_set_means_round33.csv")
    r33_means_df = pd.read_csv(r33_means_path) if os.path.exists(r33_means_path) else None

    set_means_45 = []
    # All 15 models x 3 conditions (closed_book, fewshot, zeroshot)
    all_models = r33_means_df["model"].unique().tolist() if r33_means_df is not None else ORIGINAL_MODELS

    for m in all_models:
        for cond in ["closed_book", "fewshot", "zeroshot"]:
            cond_cap = "Fewshot" if cond == "fewshot" else ("Zeroshot" if cond == "zeroshot" else "closed_book")
            
            sub_4410 = all_4410_df[(all_4410_df["model"] == m) & (all_4410_df["condition"].str.lower() == cond.lower())]
            
            # Stored means from individual_metrics or reported master
            if len(sub_4410) > 0:
                stored_f = sub_4410["stored_faithfulness"].mean()
                stored_r = sub_4410["stored_relevance"].mean()
                new_f = sub_4410["faithfulness"].mean()
                new_r = sub_4410["relevance"].mean()
                src = sub_4410["source"].iloc[0]
            else:
                stored_f, stored_r, new_f, new_r = np.nan, np.nan, np.nan, np.nan
                src = "closed_book"

            # R33 means
            r33_f, r33_r = np.nan, np.nan
            if r33_means_df is not None:
                r33_sub = r33_means_df[(r33_means_df["model"] == m) & (r33_means_df["condition"].str.lower() == cond.lower())]
                if len(r33_sub) > 0:
                    if "rerun_mean_faithfulness" in r33_sub.columns:
                        r33_f = r33_sub["rerun_mean_faithfulness"].iloc[0]
                    elif "round33_faithfulness" in r33_sub.columns:
                        r33_f = r33_sub["round33_faithfulness"].iloc[0]

                    if "rerun_mean_relevance" in r33_sub.columns:
                        r33_r = r33_sub["rerun_mean_relevance"].iloc[0]
                    elif "round33_relevance" in r33_sub.columns:
                        r33_r = r33_sub["round33_relevance"].iloc[0]

            set_means_45.append({
                "model": m,
                "condition": cond_cap,
                "source": src,
                "stored_faithfulness": stored_f,
                "round33_faithfulness": r33_f,
                "stored_context_faithfulness": new_f,
                "stored_relevance": stored_r,
                "round33_relevance": r33_r,
                "stored_context_relevance": new_r
            })

    set_means_45_df = pd.DataFrame(set_means_45)
    set_means_45_path = os.path.join(TABLES_DIR, "faithfulness_relevance_per_set_means_45sets.csv")
    set_means_45_df.to_csv(set_means_45_path, index=False)
    print(f"Saved: {set_means_45_path}")

    print("=" * 80)
    print("Part 2 Complete!")
    print("=" * 80)

if __name__ == "__main__":
    main()
