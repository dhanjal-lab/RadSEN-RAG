#!/usr/bin/env python3
"""
RadSEN-RAG: Stage 5 Evaluation - Round 19 Master Evaluation & Sheet Rebuild
========================================================================
Implements Section 1.3 of documentation/server_doubts19.md:
1. Evaluates all newly generated answers across all 7 reported metrics:
   - BERTScore (raw F1, roberta-large, lang="en", no rescaling)
   - ROUGE-L (rouge_scorer with rougeL, stemmer=True)
   - BLEU (nltk.word_tokenize, SmoothingFunction().method1)
   - METEOR (nltk.word_tokenize, meteor_score)
   - LLM Judge: Qwen2.5-7B-Instruct (4-bit greedy, temp 0.01, do_sample=False)
     using orig_eval.get_judge_score and orig_eval.JUDGE_PROMPTS
2. BERTScore Sanity Check: Prints min and max raw F1 beside round-14 originals.
3. Builds:
   - master_qa_pairs_all_metrics_r19.csv (round-14 copy with only the 10 sets replaced, source='regenerated_r19')
   - master_qa_pairs_all_metrics_r19_new_rows_only.csv (1,470 rows)
   - master_scores_summary_r19.csv (45 rows summary)
   - row_level_diff_proof.txt (row-level diff count proof: <= 1,470 changed rows)
"""

import os
import sys
import gc
import re
import csv
import time
import argparse
import numpy as np
import pandas as pd
import torch
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from bert_score import score as bert_score_eval
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm

WORKSPACE_DIR = os.environ.get("RADSENRAG_ROOT", os.getcwd())   # repository / working-directory root
sys.path.insert(0, os.path.join(WORKSPACE_DIR, "analysis/07_scripts/05_evaluate"))
import run_evaluation_closedbook_v2 as orig_eval

# Paths
R14_MASTER_QA = os.path.join(WORKSPACE_DIR, "analysis/08_results_r14/master_qa_pairs_all_metrics_r14.csv")
R14_SUMMARY = os.path.join(WORKSPACE_DIR, "analysis/08_results_r14/master_scores_summary_r14.csv")
OUT_DIR = os.path.join(WORKSPACE_DIR, "documentation/pull/round19")
TABLES_DIR = os.path.join(OUT_DIR, "tables")
GEN_DIR = os.path.join(OUT_DIR, "generation")
CMD_DIR = os.path.join(OUT_DIR, "command_outputs")

os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(CMD_DIR, exist_ok=True)

OUT_MASTER_QA = os.path.join(TABLES_DIR, "master_qa_pairs_all_metrics_r19.csv")
OUT_NEW_ROWS = os.path.join(TABLES_DIR, "master_qa_pairs_all_metrics_r19_new_rows_only.csv")
OUT_SUMMARY = os.path.join(TABLES_DIR, "master_scores_summary_r19.csv")
OUT_DIFF_FILE = os.path.join(CMD_DIR, "row_level_diff_proof.txt")

REGEN_MODELS = [
    "deepseek-ai_deepseek-llm-7b-chat",
    "ContactDoctor_Bio-Medical-Llama-3-8B",
    "stanford-crfm_BioMedLM",
    "microsoft_BioGPT-Large",
    "microsoft_BioGPT-Large-PubMedQA"
]

CONDITIONS = ["zero_shot", "few_shot"]
SHOT_TYPES = ["Zeroshot", "Fewshot"]

JUDGE_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def compute_nlp_metrics(preds, refs):
    """
    Computes ROUGE-L, BLEU, METEOR, and raw BERTScore F1.
    """
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    smooth = SmoothingFunction().method1

    rouge_l_scores = []
    bleu_scores = []
    meteor_scores = []

    print("[NLP Metrics] Computing ROUGE-L, BLEU, and METEOR...")
    for ref, pred in zip(refs, preds):
        ref_s = str(ref)
        pred_s = str(pred)
        rouge_l_scores.append(scorer.score(ref_s, pred_s)['rougeL'].fmeasure)
        ref_tokens = nltk.word_tokenize(ref_s)
        pred_tokens = nltk.word_tokenize(pred_s)
        bleu_scores.append(sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smooth))
        meteor_scores.append(meteor_score([ref_tokens], pred_tokens))

    print("[NLP Metrics] Computing raw BERTScore F1 with roberta-large (device='cuda:0')...")
    # Rule 7: raw F1 with lang='en', NO rescale_with_baseline!
    P, R, F1 = bert_score_eval(preds, refs, lang="en", verbose=False, device='cuda:0', batch_size=16)
    bert_f1_scores = F1.cpu().numpy().tolist()

    return {
        "ROUGE_L": [round(x, 4) for x in rouge_l_scores],
        "BLEU": [round(x, 4) for x in bleu_scores],
        "METEOR": [round(x, 4) for x in meteor_scores],
        "BERT_Score": [round(x, 4) for x in bert_f1_scores]
    }


def compute_judge_metrics(df_set, model, tokenizer):
    """
    Computes Correctness, Completeness, Alignment, and Hallucination using orig_eval.get_judge_score.
    """
    results = {"Correctness": [], "Completeness": [], "Alignment": [], "Hallucination": []}
    for metric_name in ["Correctness", "Completeness", "Alignment", "Hallucination"]:
        prompt_tmpl = orig_eval.JUDGE_PROMPTS[metric_name]
        scores = []
        for _, row in tqdm(df_set.iterrows(), total=len(df_set), desc=f"Judging {metric_name}"):
            q = row["Question"]
            ref = row["Golden_Answer"]
            ans = row["Generated_Answer"]
            prompt = prompt_tmpl.format(question=q, reference=ref, answer=ans)
            score = orig_eval.get_judge_score(prompt, model, tokenizer)
            scores.append(score)
        results[metric_name] = scores
    return results


def main():
    print("=" * 80)
    print("RadSEN-RAG ROUND 19: EVALUATION & MASTER SHEET REBUILD")
    print("=" * 80)

    # 1. Load newly generated answers for all 10 sets
    all_new_records = []
    print("\n--- Step 1: Gathering Newly Generated Answers ---")
    for m in REGEN_MODELS:
        for cond in CONDITIONS:
            gen_path = os.path.join(GEN_DIR, f"answers_{m}_{cond}.csv")
            if not os.path.exists(gen_path):
                print(f"[ERROR] Missing generated file: {gen_path}")
                sys.exit(1)
            df_gen = pd.read_csv(gen_path)
            if len(df_gen) != 147:
                print(f"[ERROR] Generated file {gen_path} has {len(df_gen)} rows (expected 147)!")
                sys.exit(1)
            shot_type = "Zeroshot" if cond == "zero_shot" else "Fewshot"
            for _, r in df_gen.iterrows():
                all_new_records.append({
                    "Model": m,
                    "Shot_Type": shot_type,
                    "Condition": cond,
                    "Question_Number": int(r["Question_Number"]),
                    "Question": r["Question"],
                    "Golden_Answer": r["Golden_Answer"],
                    "Generated_Answer": r["Generated_Answer"],
                    "chunk_ids_included": r.get("chunk_ids_included", ""),
                    "num_passages": r.get("num_passages", ""),
                    "prompt_tokens": r.get("prompt_tokens", ""),
                    "fits_context": r.get("fits_context", 1),
                    "fallback_used": r.get("fallback_used", 0)
                })

    df_new = pd.DataFrame(all_new_records)
    print(f"Loaded total new answers: {len(df_new)} (expected 1,470 across 10 sets).")

    # 2. Compute Classical NLP Metrics & raw BERTScore
    print("\n--- Step 2: Computing NLP Metrics (ROUGE-L, BLEU, METEOR, BERTScore) ---")
    preds = [str(x) for x in df_new["Generated_Answer"].values]
    refs = [str(x) for x in df_new["Golden_Answer"].values]
    nlp_res = compute_nlp_metrics(preds, refs)
    for col, vals in nlp_res.items():
        df_new[col] = vals

    # 3. Load Qwen Judge Model
    print(f"\n--- Step 3: Loading Judge Model ({JUDGE_MODEL} 4-bit) ---")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4"
    )
    judge_tok = AutoTokenizer.from_pretrained(JUDGE_MODEL, local_files_only=True)
    judge_model = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL,
        quantization_config=bnb_config,
        device_map={"": 0},
        local_files_only=True
    )
    judge_model.eval()
    print("Judge model loaded successfully.")

    # 4. Compute Judge Scores
    print("\n--- Step 4: LLM Judge Scoring (Correctness, Completeness, Alignment, Hallucination) ---")
    judge_res = compute_judge_metrics(df_new, judge_model, judge_tok)
    for col, vals in judge_res.items():
        df_new[col] = vals

    # Unload judge model to free memory
    del judge_model
    del judge_tok
    gc.collect()
    torch.cuda.empty_cache()
    print("Judge model unloaded from GPU.")

    # Context-based metrics for RAG
    df_new["Faithfulness"] = np.nan
    df_new["Relevance"] = np.nan
    df_new["source"] = "regenerated_r19"

    # 5. BERTScore Sanity Check
    print("\n" + "=" * 80)
    print("BERTScore SANITY CHECK (Raw F1 Range Check)")
    print("=" * 80)
    df_r14 = pd.read_csv(R14_MASTER_QA)

    sanity_rows = []
    for m in REGEN_MODELS:
        for shot in SHOT_TYPES:
            r14_sub = df_r14[(df_r14["Model"] == m) & (df_r14["Shot_Type"] == shot)]
            r19_sub = df_new[(df_new["Model"] == m) & (df_new["Shot_Type"] == shot)]
            min_r14, max_r14 = r14_sub["BERT_Score"].min(), r14_sub["BERT_Score"].max()
            min_r19, max_r19 = r19_sub["BERT_Score"].min(), r19_sub["BERT_Score"].max()
            mean_r14, mean_r19 = r14_sub["BERT_Score"].mean(), r19_sub["BERT_Score"].mean()
            print(f"{m:35s} | {shot:8s} | R14: [{min_r14:.4f}, {max_r14:.4f}] (mean {mean_r14:.4f}) -> R19: [{min_r19:.4f}, {max_r19:.4f}] (mean {mean_r19:.4f})")
            sanity_rows.append({
                "Model": m,
                "Shot_Type": shot,
                "R14_BERT_Min": min_r14,
                "R14_BERT_Max": max_r14,
                "R14_BERT_Mean": round(mean_r14, 4),
                "R19_BERT_Min": min_r19,
                "R19_BERT_Max": max_r19,
                "R19_BERT_Mean": round(mean_r19, 4)
            })

    pd.DataFrame(sanity_rows).to_csv(os.path.join(TABLES_DIR, "bertscore_sanity_check.csv"), index=False)

    # 6. Rebuild Master QA Pairs Sheet r19
    print("\n--- Step 5: Rebuilding master_qa_pairs_all_metrics_r19.csv ---")
    new_lookup = {}
    for _, r in df_new.iterrows():
        key = (r["Model"], r["Shot_Type"], r["Question"])
        new_lookup[key] = r

    r19_rows = []
    updated_count = 0
    untouched_count = 0
    diff_records = []

    for _, orig_row in df_r14.iterrows():
        key = (orig_row["Model"], orig_row["Shot_Type"], orig_row["Question"])
        if key in new_lookup:
            updated_count += 1
            up = new_lookup[key]
            diff_records.append(
                f"UPDATE [{updated_count}]: Model={orig_row['Model']} | Shot={orig_row['Shot_Type']} | Q={orig_row['Question'][:60]}...\n"
                f"  R14 -> Corr={orig_row['Correctness']}, Comp={orig_row['Completeness']}, BERT={orig_row['BERT_Score']}, ROUGE={orig_row['ROUGE_L']}\n"
                f"  R19 -> Corr={up['Correctness']}, Comp={up['Completeness']}, BERT={up['BERT_Score']}, ROUGE={up['ROUGE_L']}\n"
            )
            r19_row = dict(orig_row)
            r19_row["Generated_Answer"] = up["Generated_Answer"]
            r19_row["Correctness"] = up["Correctness"]
            r19_row["Completeness"] = up["Completeness"]
            r19_row["Alignment"] = up["Alignment"]
            r19_row["Hallucination"] = up["Hallucination"]
            r19_row["BERT_Score"] = up["BERT_Score"]
            r19_row["ROUGE_L"] = up["ROUGE_L"]
            r19_row["BLEU"] = up["BLEU"]
            r19_row["METEOR"] = up["METEOR"]
            r19_row["source"] = "regenerated_r19"
            r19_rows.append(r19_row)
        else:
            untouched_count += 1
            r19_rows.append(dict(orig_row))

    df_master_r19 = pd.DataFrame(r19_rows)
    df_master_r19.to_csv(OUT_MASTER_QA, index=False)
    print(f"Saved master QA pairs: {OUT_MASTER_QA} ({len(df_master_r19)} rows).")
    print(f"Row diff proof: Updated rows = {updated_count} / 1,470; Untouched rows = {untouched_count} / 5,145.")

    # Save new rows only
    cols_order = list(df_r14.columns)
    df_new_ordered = pd.DataFrame(r19_rows)
    df_new_only = df_new_ordered[df_new_ordered["source"] == "regenerated_r19"][cols_order]
    df_new_only.to_csv(OUT_NEW_ROWS, index=False)
    print(f"Saved new rows only: {OUT_NEW_ROWS} ({len(df_new_only)} rows).")

    # Write diff proof
    with open(OUT_DIFF_FILE, "w", encoding="utf-8") as f:
        f.write("ROUND 19 ROW-LEVEL DIFF COUNT PROOF\n")
        f.write(f"Total Rows: {len(df_master_r19)}\nUpdated Rows: {updated_count}\nUntouched Rows: {untouched_count}\n")
        f.write("=" * 80 + "\n\n")
        for rec in diff_records:
            f.write(rec + "\n")
    print(f"Diff log saved to: {OUT_DIFF_FILE}")

    # 7. Rebuild Summary Sheet r19
    print("\n--- Step 6: Rebuilding master_scores_summary_r19.csv ---")
    df_summary_r14 = pd.read_csv(R14_SUMMARY)
    summary_rows = []
    metric_cols = ["Correctness", "Completeness", "Alignment", "Hallucination", "Faithfulness", "Relevance", "BERT_Score", "ROUGE_L", "BLEU", "METEOR"]

    for _, orig_sum in df_summary_r14.iterrows():
        m_tag = orig_sum["Model"]  # e.g. Qwen_Qwen2.5-7B-Instruct_Fewshot
        # Parse model and shot
        matched = False
        for rm in REGEN_MODELS:
            for shot in SHOT_TYPES:
                if m_tag == f"{rm}_{shot}":
                    matched = True
                    # Recompute mean from r19 master
                    sub = df_master_r19[(df_master_r19["Model"] == rm) & (df_master_r19["Shot_Type"] == shot)]
                    row_dict = {"Model": m_tag}
                    for c in metric_cols:
                        vals = pd.to_numeric(sub[c], errors="coerce").dropna()
                        row_dict[c] = round(float(vals.mean()), 4) if len(vals) > 0 else np.nan
                    summary_rows.append(row_dict)
                    break
            if matched:
                break
        if not matched:
            summary_rows.append(dict(orig_sum))

    df_sum_r19 = pd.DataFrame(summary_rows)
    df_sum_r19.to_csv(OUT_SUMMARY, index=False)
    print(f"Saved master summary: {OUT_SUMMARY} ({len(df_sum_r19)} rows).")

    print("\n" + "=" * 80)
    print("ROUND 19 EVALUATION & MASTER SHEET REBUILD COMPLETE!")
    print("=" * 80)


if __name__ == "__main__":
    main()
