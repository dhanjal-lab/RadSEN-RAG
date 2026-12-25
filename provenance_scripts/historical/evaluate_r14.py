#!/usr/bin/env python3
"""
Round 14: Re-scoring 29 Regenerated Answers with Original Evaluator
===================================================================
Uses exact functions and logic from run_evaluation_closedbook_v2.py:
1. BERTScore: raw roberta-large F1 (NO rescale_with_baseline, lang='en')
2. BLEU & METEOR: nltk.word_tokenize, sentence_bleu (method1), meteor_score
3. ROUGE-L: rouge_scorer (rougeL, use_stemmer=True)
4. Judge: Qwen2.5-7B-Instruct with max_new_tokens=20, temperature=0.01, do_sample=False
   calling orig_eval.get_judge_score(prompt, model, tokenizer)
   Prompts: orig_eval.JUDGE_PROMPTS (Correctness, Completeness, Alignment, Hallucination)
5. Rebuild master_qa_pairs_all_metrics_r14.csv & master_scores_summary_r14.csv
6. Outputs in analysis/08_results_r14/
"""

import os
import sys
import time
import re
import csv
import pandas as pd
import numpy as np
import torch

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from bert_score import score as bert_score_eval
from transformers import AutoTokenizer, AutoModelForCausalLM

# Add original evaluator path and import directly
WORKSPACE_DIR = "<WORKSPACE>"
sys.path.insert(0, os.path.join(WORKSPACE_DIR, "analysis/07_scripts/05_evaluate"))
import run_evaluation_closedbook_v2 as orig_eval

# Environment settings
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = "~/.cache/huggingface"
torch.set_num_threads(32)

GEN_CSV = os.path.join(WORKSPACE_DIR, "analysis/04_generation_r13/regenerated_29_answers_r13.csv")
R13_MASTER_QA = os.path.join(WORKSPACE_DIR, "analysis/08_results_r13/master_qa_pairs_all_metrics_r13.csv")
R13_JUDGED_CSV = os.path.join(WORKSPACE_DIR, "analysis/08_results_r13/regenerated_29_judged_rows.csv")

OUT_DIR = os.path.join(WORKSPACE_DIR, "analysis/08_results_r14")
os.makedirs(OUT_DIR, exist_ok=True)

LOG_FILE = os.path.join(OUT_DIR, "evaluation_r14.log")
OUT_29_JUDGED = os.path.join(OUT_DIR, "regenerated_29_judged_rows.csv")
OUT_MASTER_QA = os.path.join(OUT_DIR, "master_qa_pairs_all_metrics_r14.csv")
OUT_MASTER_SUM = os.path.join(OUT_DIR, "master_scores_summary_r14.csv")
DIFF_QA_FILE = os.path.join(OUT_DIR, "master_qa_pairs_diff.txt")

MODEL_PATH = "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"

def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    fmsg = f"[{ts}] {msg}"
    print(fmsg, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(fmsg + "\n")

def main():
    log("=" * 80)
    log("STARTING ROUND 14 - EVALUATION WITH ORIGINAL EVALUATOR")
    log("=" * 80)

    df_29 = pd.read_csv(GEN_CSV)
    df_r13_judged = pd.read_csv(R13_JUDGED_CSV)
    log(f"Loaded {len(df_29)} regenerated answers from {GEN_CSV}")

    refs = [str(r) if pd.notna(r) else "" for r in df_29["Golden_Answer"]]
    preds = [str(a) if pd.notna(a) else "" for a in df_29["Generated_Answer"]]

    # 1. Classical NLP Metrics
    log("Computing Classical NLP Metrics using original logic...")
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    smooth = SmoothingFunction().method1

    rouge_scores = []
    bleu_scores = []
    meteor_scores = []

    for ref, pred in zip(refs, preds):
        s = scorer.score(ref, pred)
        rouge_scores.append(round(float(s['rougeL'].fmeasure), 4))

        ref_tokens = nltk.word_tokenize(ref)
        pred_tokens = nltk.word_tokenize(pred)
        bleu_scores.append(round(float(sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smooth)), 4))
        meteor_scores.append(round(float(meteor_score([ref_tokens], pred_tokens)), 4))

    # BERTScore on CPU: raw roberta-large F1 (NO rescale_with_baseline)
    log("Running BERTScore on CPU (raw roberta-large F1)...")
    t0_bert = time.time()
    P, R, F1 = bert_score_eval(preds, refs, lang="en", verbose=False, device="cpu", batch_size=8)
    bert_scores = [round(float(f), 4) for f in F1]
    log(f"BERTScore finished in {time.time()-t0_bert:.2f}s")
    log(f"BERTScore min = {min(bert_scores):.4f}, max = {max(bert_scores):.4f}, mean = {np.mean(bert_scores):.4f}")

    # 2. LLM Judge Scoring (Original Evaluator functions)
    log("Loading Qwen2.5-7B-Instruct Judge Model on CPU...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    judge_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float32,
        device_map="cpu",
        local_files_only=True
    )
    judge_model.eval()
    log("Judge model loaded successfully.")

    correctness_list = []
    completeness_list = []
    alignment_list = []
    hallucination_list = []
    faithfulness_list = []
    relevance_list = []

    log(f"Scoring {len(df_29)} answers with orig_eval.get_judge_score (max_new_tokens=20, temp=0.01)...")
    for idx, row in df_29.iterrows():
        q = row["Question"]
        ref = row["Golden_Answer"]
        ans = row["Generated_Answer"]
        cond = row["Shot_Type"]

        t_row0 = time.time()
        # Reference-based metrics
        p_corr = orig_eval.JUDGE_PROMPTS["Correctness"].format(question=q, reference=ref, answer=ans)
        score_corr = orig_eval.get_judge_score(p_corr, judge_model, tokenizer)

        p_comp = orig_eval.JUDGE_PROMPTS["Completeness"].format(question=q, reference=ref, answer=ans)
        score_comp = orig_eval.get_judge_score(p_comp, judge_model, tokenizer)

        p_align = orig_eval.JUDGE_PROMPTS["Alignment"].format(question=q, reference=ref, answer=ans)
        score_align = orig_eval.get_judge_score(p_align, judge_model, tokenizer)

        p_hall = orig_eval.JUDGE_PROMPTS["Hallucination"].format(question=q, reference=ref, answer=ans)
        score_hall = orig_eval.get_judge_score(p_hall, judge_model, tokenizer)

        correctness_list.append(score_corr)
        completeness_list.append(score_comp)
        alignment_list.append(score_align)
        hallucination_list.append(score_hall)

        # For Faithfulness & Relevance: closed-book is strictly NA; RAG rows preserve r13 scores
        if cond.lower() == "closed_book" or cond.lower() == "baseline":
            faithfulness_list.append("NA")
            relevance_list.append("NA")
            f_disp = "NA"
            r_disp = "NA"
        else:
            f_val = df_r13_judged.iloc[idx]["Faithfulness"]
            r_val = df_r13_judged.iloc[idx]["Relevance"]
            faithfulness_list.append(f_val)
            relevance_list.append(r_val)
            f_disp = str(f_val)
            r_disp = str(r_val)

        dt = time.time() - t_row0
        log(f"[{idx+1}/{len(df_29)}] {row['Model']} | {cond} | Q#{row['Question_Number']} -> Corr={score_corr}, Comp={score_comp}, Align={score_align}, Hall={score_hall}, Faith={f_disp}, Rel={r_disp} ({dt:.2f}s)")

    # Save judged 29 rows
    judged_29_df = pd.DataFrame({
        "Model": df_29["Model"],
        "Shot_Type": df_29["Shot_Type"],
        "Question_Number": df_29["Question_Number"],
        "Question": df_29["Question"],
        "Generated_Answer": df_29["Generated_Answer"],
        "Golden_Answer": df_29["Golden_Answer"],
        "Correctness": correctness_list,
        "Completeness": completeness_list,
        "Alignment": alignment_list,
        "Hallucination": hallucination_list,
        "Faithfulness": faithfulness_list,
        "Relevance": relevance_list,
        "BERT_Score": bert_scores,
        "ROUGE_L": rouge_scores,
        "BLEU": bleu_scores,
        "METEOR": meteor_scores,
        "source": "regenerated_r14"
    })
    judged_29_df.to_csv(OUT_29_JUDGED, index=False)
    log(f"Saved judged 29 rows to {OUT_29_JUDGED}")

    # 3. Rebuild Master QA sheet r14
    log("Rebuilding master_qa_pairs_all_metrics_r14.csv from r13 master...")
    df_r13 = pd.read_csv(R13_MASTER_QA)
    log(f"Loaded r13 master: {len(df_r13)} rows")

    # Map of updates: key = (Model, Shot_Type, Question)
    # Note: Model in master may be 'gpt-oss_120b', Shot_Type may be 'Baseline', 'Zeroshot', 'Fewshot'
    def norm_shot(s):
        s = s.lower().replace("-", "").replace("_", "")
        if "base" in s or "close" in s: return "Baseline"
        if "zero" in s: return "Zeroshot"
        if "few" in s: return "Fewshot"
        return s

    updates_map = {}
    for _, row in judged_29_df.iterrows():
        key = (str(row["Model"]).strip(), norm_shot(str(row["Shot_Type"])), str(row["Question"]).strip())
        updates_map[key] = row

    updated_count = 0
    untouched_count = 0
    diff_records = []

    r14_rows = []
    for idx, row in df_r13.iterrows():
        key = (str(row["Model"]).strip(), norm_shot(str(row["Shot_Type"])), str(row["Question"]).strip())
        if key in updates_map:
            up = updates_map[key]
            updated_count += 1
            diff_records.append(
                f"UPDATE [{updated_count}/29] Model={row['Model']}, Shot={row['Shot_Type']}, Q={row['Question'][:40]}...\n"
                f"  R13 -> Corr={row['Correctness']}, Comp={row['Completeness']}, Align={row['Alignment']}, Hall={row['Hallucination']}, BERT={row['BERT_Score']}, ROUGE={row['ROUGE_L']}, BLEU={row['BLEU']}, MET={row['METEOR']}\n"
                f"  R14 -> Corr={up['Correctness']}, Comp={up['Completeness']}, Align={up['Alignment']}, Hall={up['Hallucination']}, BERT={up['BERT_Score']}, ROUGE={up['ROUGE_L']}, BLEU={up['BLEU']}, MET={up['METEOR']}\n"
            )
            r14_row = dict(row)
            r14_row["Correctness"] = up["Correctness"]
            r14_row["Completeness"] = up["Completeness"]
            r14_row["Alignment"] = up["Alignment"]
            r14_row["Hallucination"] = up["Hallucination"]
            r14_row["BERT_Score"] = up["BERT_Score"]
            r14_row["ROUGE_L"] = up["ROUGE_L"]
            r14_row["BLEU"] = up["BLEU"]
            r14_row["METEOR"] = up["METEOR"]
            r14_row["source"] = "regenerated_r14"
            r14_rows.append(r14_row)
        else:
            untouched_count += 1
            r14_rows.append(dict(row))

    df_r14 = pd.DataFrame(r14_rows)
    df_r14.to_csv(OUT_MASTER_QA, index=False)
    log(f"Successfully wrote {len(df_r14)} rows to {OUT_MASTER_QA}")
    log(f"Exact rows updated: {updated_count} / 29. Untouched rows: {untouched_count} / 6586.")

    with open(DIFF_QA_FILE, "w", encoding="utf-8") as f:
        f.write(f"ROUND 14 ROW-LEVEL DIFF COUNT PROOF\n")
        f.write(f"Total Rows: {len(df_r14)}\nUpdated Rows: {updated_count}\nUntouched Rows: {untouched_count}\n")
        f.write("=" * 80 + "\n\n")
        for rec in diff_records:
            f.write(rec + "\n")
    log(f"Diff log saved to {DIFF_QA_FILE}")

    # 4. Rebuild Summary Sheet r14
    log("Rebuilding master_scores_summary_r14.csv...")
    summary_rows = []
    for model_name in sorted(df_r14["Model"].unique()):
        for cond_name in ["Baseline", "Zeroshot", "Fewshot"]:
            sub = df_r14[(df_r14["Model"] == model_name) & (df_r14["Shot_Type"] == cond_name)]
            if sub.empty:
                continue

            entry = {"Model": f"{model_name}_{cond_name}"}
            for col in ["Correctness", "Completeness", "Alignment", "Hallucination"]:
                entry[col] = round(float(pd.to_numeric(sub[col], errors="coerce").mean()), 4)

            # Faithfulness and Relevance
            if cond_name == "Baseline":
                entry["Faithfulness"] = np.nan
                entry["Relevance"] = np.nan
            else:
                entry["Faithfulness"] = round(float(pd.to_numeric(sub["Faithfulness"], errors="coerce").mean()), 4)
                entry["Relevance"] = round(float(pd.to_numeric(sub["Relevance"], errors="coerce").mean()), 4)

            for col in ["BERT_Score", "ROUGE_L", "BLEU", "METEOR"]:
                entry[col] = round(float(pd.to_numeric(sub[col], errors="coerce").mean()), 4)

            summary_rows.append(entry)

    df_sum_r14 = pd.DataFrame(summary_rows)
    df_sum_r14.to_csv(OUT_MASTER_SUM, index=False)
    log(f"Successfully generated summary sheet with {len(df_sum_r14)} rows at {OUT_MASTER_SUM}")
    log("=" * 80)
    log("ROUND 14 EVALUATION COMPLETE!")
    log("=" * 80)

if __name__ == "__main__":
    main()
