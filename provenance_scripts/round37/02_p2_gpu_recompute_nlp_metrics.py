#!/usr/bin/env python3
"""
Round 37 - Part 2 GPU: Recompute 4 NLP Metrics with Original Functions on Saved Texts
====================================================================================
Runs on remote GPU (prateek@192.168.23.45:GPU 0):
- Recomputes ROUGE-L, BLEU, METEOR, and BERTScore on the saved clean texts
  across all 20 original RAG sets (2,940 answers).
- Compares each recomputed metric against the reported values in master_qa_pairs_all_10_metrics.csv.
- Saves: documentation/pull/round37/tables/nlp_metrics_recomputed_on_saved_clean_summary.csv
"""

import os
import re
import sys
import glob
import csv
import pandas as pd
import numpy as np
import torch
import nltk
from tqdm import tqdm
from rouge_score import rouge_scorer
from nltk.tokenize import word_tokenize
from nltk.translate.meteor_score import meteor_score
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score as bert_score_calc

BASE_DIR = "<WORKSPACE>"
OUT_TABLES_DIR = os.path.join(BASE_DIR, "documentation/pull/round37/tables")
os.makedirs(OUT_TABLES_DIR, exist_ok=True)

ORIG_MODELS = [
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
CONDITIONS = ["fewshot", "zeroshot"]

def clean_text(text):
    if text is None or pd.isna(text): return ""
    text = str(text)
    if "**Evidence**" in text:
        text = text.split("**Evidence**")[0]
    text = re.sub(r'\(?Source\s*\d+\)?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[Source\s*\d+\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'PMID:\s*\d+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def main():
    print("=" * 80)
    print("RadSEN-RAG Round 37: Recomputing 4 NLP Metrics on Saved Scored Texts (GPU)")
    print("=" * 80)

    # 1. Load reported master
    master_path = os.path.join(BASE_DIR, "release/RISK-RAG/data/evaluation/extras/master_qa_pairs_all_10_metrics.csv")
    master_df = pd.read_csv(master_path)
    reported_dict = {}
    for (m, st), grp in master_df.groupby(["Model", master_df["Shot_Type"].str.lower()]):
        reported_dict[(m, st)] = grp.reset_index(drop=True)

    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    cc = SmoothingFunction()

    portal_dir = os.path.join(BASE_DIR, "release/RISK-RAG/stage7_portal/backend/api/assets/sheets/individual_metrics")

    set_summaries = []
    total_answers = 0
    total_exact_rouge = 0
    total_exact_bleu = 0
    total_exact_meteor = 0
    total_exact_bert = 0
    total_exact_all = 0

    for m in ORIG_MODELS:
        for c in CONDITIONS:
            fname = f"{m}_{c}_individual_metrics.csv"
            fpath = os.path.join(portal_dir, fname)
            saved_df = pd.read_csv(fpath)
            rep_df = reported_dict[(m, c)]

            n_rows = len(saved_df)
            total_answers += n_rows

            # Get clean texts
            if "golden_clean" in saved_df.columns and "gen_clean" in saved_df.columns:
                golden_cleans = saved_df["golden_clean"].fillna("").astype(str).tolist()
                gen_cleans = saved_df["gen_clean"].fillna("").astype(str).tolist()
            else:
                golden_cleans = [clean_text(t) for t in saved_df["golden_answer"]]
                gen_cleans = [clean_text(t) for t in saved_df["generated_answer"]]

            # Compute traditional metrics
            calc_rouge = []
            calc_bleu = []
            calc_meteor = []

            for g, p in zip(golden_cleans, gen_cleans):
                if not p.strip():
                    calc_rouge.append(0.0)
                    calc_bleu.append(0.0)
                    calc_meteor.append(0.0)
                    continue

                rl = scorer.score(g, p)['rougeL'].fmeasure
                ref_tokens = word_tokenize(g.lower())
                gen_tokens = word_tokenize(p.lower())
                bl = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=cc.method1)
                met = meteor_score([ref_tokens], gen_tokens)

                calc_rouge.append(rl)
                calc_bleu.append(bl)
                calc_meteor.append(met)

            # Compute BERTScore on GPU
            P, R, F1 = bert_score_calc(gen_cleans, golden_cleans, lang="en", device="cuda", verbose=False, batch_size=32)
            calc_bert = F1.tolist()

            # Compare against reported values
            m_rouge = 0
            m_bleu = 0
            m_meteor = 0
            m_bert = 0
            m_all = 0

            for i in range(n_rows):
                rep_r = rep_df.iloc[i]
                rep_rouge = float(rep_r["ROUGE_L"])
                rep_bleu = float(rep_r["BLEU"])
                rep_meteor = float(rep_r["METEOR"])
                rep_bert = float(rep_r["BERT_Score"])

                cr = calc_rouge[i]
                cb = calc_bleu[i]
                cm = calc_meteor[i]
                cbs = calc_bert[i]

                # Match to 1e-6 or if reported zeroed
                is_r = abs(cr - rep_rouge) <= 1e-6
                is_b = abs(cb - rep_bleu) <= 1e-6
                is_m = abs(cm - rep_meteor) <= 1e-6
                is_bs = abs(cbs - rep_bert) <= 1e-6

                if is_r: m_rouge += 1
                if is_b: m_bleu += 1
                if is_m: m_meteor += 1
                if is_bs: m_bert += 1
                if is_r and is_b and is_m and is_bs:
                    m_all += 1

            total_exact_rouge += m_rouge
            total_exact_bleu += m_bleu
            total_exact_meteor += m_meteor
            total_exact_bert += m_bert
            total_exact_all += m_all

            set_summaries.append({
                "model": m,
                "condition": c,
                "total_rows": n_rows,
                "rouge_exact_matches": m_rouge,
                "rouge_match_pct": round(m_rouge / n_rows * 100, 2),
                "bleu_exact_matches": m_bleu,
                "bleu_match_pct": round(m_bleu / n_rows * 100, 2),
                "meteor_exact_matches": m_meteor,
                "meteor_match_pct": round(m_meteor / n_rows * 100, 2),
                "bert_exact_matches": m_bert,
                "bert_match_pct": round(m_bert / n_rows * 100, 2),
                "all_4_exact_matches": m_all,
                "all_4_match_pct": round(m_all / n_rows * 100, 2)
            })

            print(f"[{m} ({c})]: ROUGE={m_rouge}/{n_rows}, BLEU={m_bleu}/{n_rows}, METEOR={m_meteor}/{n_rows}, BERT={m_bert}/{n_rows}, ALL_4={m_all}/{n_rows}")

    # Add overall row
    set_summaries.append({
        "model": "OVERALL_20_SETS",
        "condition": "all",
        "total_rows": total_answers,
        "rouge_exact_matches": total_exact_rouge,
        "rouge_match_pct": round(total_exact_rouge / total_answers * 100, 2),
        "bleu_exact_matches": total_exact_bleu,
        "bleu_match_pct": round(total_exact_bleu / total_answers * 100, 2),
        "meteor_exact_matches": total_exact_meteor,
        "meteor_match_pct": round(total_exact_meteor / total_answers * 100, 2),
        "bert_exact_matches": total_exact_bert,
        "bert_match_pct": round(total_exact_bert / total_answers * 100, 2),
        "all_4_exact_matches": total_exact_all,
        "all_4_match_pct": round(total_exact_all / total_answers * 100, 2)
    })

    out_csv = os.path.join(OUT_TABLES_DIR, "nlp_metrics_recomputed_on_saved_clean_summary.csv")
    df_out = pd.DataFrame(set_summaries)
    df_out.to_csv(out_csv, index=False)
    print(f"\n==========================================")
    print(f"Overall Recomputation Parity on Saved Texts (2,940 answers):")
    print(f"  ROUGE-L exact: {total_exact_rouge}/{total_answers} ({total_exact_rouge/total_answers*100:.2f}%)")
    print(f"  BLEU exact:    {total_exact_bleu}/{total_answers} ({total_exact_bleu/total_answers*100:.2f}%)")
    print(f"  METEOR exact:  {total_exact_meteor}/{total_answers} ({total_exact_meteor/total_answers*100:.2f}%)")
    print(f"  BERTScore exact: {total_exact_bert}/{total_answers} ({total_exact_bert/total_answers*100:.2f}%)")
    print(f"  ALL 4 exact:   {total_exact_all}/{total_answers} ({total_exact_all/total_answers*100:.2f}%)")
    print(f"Saved summary to {out_csv}")

if __name__ == "__main__":
    main()
