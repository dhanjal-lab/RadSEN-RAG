#!/usr/bin/env python3
"""
RadSEN-RAG: Closed-Book Reference-Based Evaluation & Scoring (Round 7 - v2)
========================================================================
Specifications:
1. Target Directory: analysis/08_results_reference_based_closedbook_v2/
2. Inputs:
   - Baselines/: answers from analysis/04_generation_closedbook_v2/Baselines/
   - Fewshot/ & Zeroshot/: copied unchanged from analysis/08_results_reference_based_rerun/
3. Judge Model: Qwen/Qwen2.5-7B-Instruct (4-bit greedy, temperature=0.01, do_sample=False)
4. Metrics:
   - Reference-based: Correctness, Completeness, Alignment, Hallucination
   - Context-based for closed-book: Faithfulness = "NA", Relevance = "NA"
   - NLP metrics: ROUGE-L, BLEU, METEOR, BERTScore
5. Master Consolidated Sheets:
   - analysis/08_results_reference_based_closedbook_v2/score_sheets/master_qa_pairs_all_metrics.csv
   - analysis/08_results_reference_based_closedbook_v2/score_sheets/master_scores_summary.csv
6. Mirrors:
   - documentation/pull/round7/analysis/08_results_reference_based_closedbook_v2/score_sheets/
   - documentation/results/reference_based/
"""

import os
import sys
import glob
import shutil
import re
import gc
import json
import time
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from bert_score import score as bert_score_eval

# Environment settings
os.environ["HF_HUB_OFFLINE"] = "1"
# HF_HOME configured via environment variable if desired

WORKSPACE_DIR = "."
GENERATION_DIR = os.path.join(WORKSPACE_DIR, "analysis/04_generation_closedbook_v2/Baselines")
RERUN_DIR = os.path.join(WORKSPACE_DIR, "analysis/08_results_reference_based_rerun")
EVAL_BASE_DIR = os.path.join(WORKSPACE_DIR, "analysis/08_results_reference_based_closedbook_v2")
PULL_ROUND7_DIR = os.path.join(WORKSPACE_DIR, "documentation/pull/round7")
DOC_RESULTS_DIR = os.path.join(WORKSPACE_DIR, "documentation/results/reference_based")

JUDGE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

JUDGE_PROMPTS = {
    "Correctness": (
        "You will be given a question, a reference answer, and a generated answer.\n"
        "CRITICAL INSTRUCTION: If the answer consists of heavy formatting abuse, gibberish, or incoherent repetitive text, you MUST heavily penalize it and assign a rating of 1.0.\n"
        "Your task is to provide a 'total rating' scoring how factually accurate the generated answer is compared to the reference answer.\n"
        "Give your answer on a scale of 1.0 to 10.0. *Be lenient.* Score 10.0 if the answer captures the main clinical idea of the reference, even if it is brief, paraphrased, or missing secondary details. Only penalize heavily if it is dangerously wrong.\n"
        "Question: {question}\nReference answer: {reference}\nGenerated answer: {answer}\n"
        "Return ONLY the Total rating: <score>"
    ),
    "Completeness": (
        "You will be given a question, a reference answer, and a generated answer.\n"
        "CRITICAL INSTRUCTION: If the answer consists of heavy formatting abuse, gibberish, or incoherent repetitive text, you MUST heavily penalize it and assign a rating of 1.0.\n"
        "Your task is to provide a 'total rating' scoring how completely the generated answer covers the key points present in the reference answer.\n"
        "Give your answer on a scale of 1.0 to 10.0. *Be lenient.* Score 10.0 as long as the primary medical point from the reference is present. Do not penalize for omitting extra contextual facts.\n"
        "Question: {question}\nReference answer: {reference}\nGenerated answer: {answer}\n"
        "Return ONLY the Total rating: <score>"
    ),
    "Alignment": (
        "You will be given a question, a reference answer, and a generated answer.\n"
        "CRITICAL INSTRUCTION: If the answer consists of heavy formatting abuse, gibberish, or incoherent repetitive text, you MUST heavily penalize it and assign a rating of 1.0.\n"
        "Your task is to provide a 'total rating' scoring how directly the generated answer addresses the question asked, without drifting off-topic.\n"
        "Give your answer on a scale of 1.0 to 10.0. *Be lenient.* Score 10.0 if the answer generally addresses the question, even if the wording is slightly awkward.\n"
        "Question: {question}\nReference answer: {reference}\nGenerated answer: {answer}\n"
        "Return ONLY the Total rating: <score>"
    ),
    "Hallucination": (
        "You will be given a question, a reference answer, and a generated answer.\n"
        "CRITICAL INSTRUCTION: If the answer consists of heavy formatting abuse, gibberish, or incoherent repetitive text, you MUST heavily penalize it and assign a rating of 1.0.\n"
        "Your task is to provide a 'total rating' scoring whether the generated answer contradicts or is factually inconsistent with the reference answer.\n"
        "Give your answer on a scale of 1.0 to 10.0. *Be lenient.* Score 10.0 if there are no dangerous/fatal medical contradictions. Ignore minor harmless discrepancies.\n"
        "Question: {question}\nReference answer: {reference}\nGenerated answer: {answer}\n"
        "Return ONLY the Total rating: <score>"
    )
}


def setup_directories():
    print("--- Step 1: Setting up Directory Structure ---")
    annotated_dir = os.path.join(EVAL_BASE_DIR, "model_outputs_annotated")
    os.makedirs(os.path.join(annotated_dir, "Baselines"), exist_ok=True)
    os.makedirs(os.path.join(annotated_dir, "Zeroshot"), exist_ok=True)
    os.makedirs(os.path.join(annotated_dir, "Fewshot"), exist_ok=True)
    os.makedirs(os.path.join(EVAL_BASE_DIR, "individual_metrics"), exist_ok=True)
    os.makedirs(os.path.join(EVAL_BASE_DIR, "score_sheets"), exist_ok=True)

    # 1. Copy Baselines from 04_generation_closedbook_v2
    gen_files = glob.glob(os.path.join(GENERATION_DIR, "*.csv"))
    print(f"Copying {len(gen_files)} closed-book baseline answer files...")
    for f in gen_files:
        dest = os.path.join(annotated_dir, "Baselines", os.path.basename(f))
        shutil.copy2(f, dest)

    # 2. Copy Zeroshot and Fewshot unchanged from 08_results_reference_based_rerun
    for shot in ["Zeroshot", "Fewshot"]:
        src_files = glob.glob(os.path.join(RERUN_DIR, "model_outputs_annotated", shot, "*.csv"))
        print(f"Copying {len(src_files)} {shot} files unchanged from rerun...")
        for f in src_files:
            dest = os.path.join(annotated_dir, shot, os.path.basename(f))
            shutil.copy2(f, dest)

    # 3. Copy existing Zeroshot and Fewshot individual metrics
    rerun_metrics = glob.glob(os.path.join(RERUN_DIR, "individual_metrics", "*.csv"))
    for f in rerun_metrics:
        bname = os.path.basename(f)
        if "_baseline_" not in bname:
            dest = os.path.join(EVAL_BASE_DIR, "individual_metrics", bname)
            if not os.path.exists(dest):
                shutil.copy2(f, dest)

    # 4. Copy completion baseline metrics from closedbook round 6 if available
    r6_metrics = glob.glob(os.path.join(WORKSPACE_DIR, "analysis/08_results_reference_based_closedbook/individual_metrics/*_baseline_individual_metrics.csv"))
    for f in r6_metrics:
        bname = os.path.basename(f)
        if any(c in bname for c in ["BioGPT", "BioMedLM"]):
            dest = os.path.join(EVAL_BASE_DIR, "individual_metrics", bname)
            if not os.path.exists(dest):
                shutil.copy2(f, dest)

    print("Directory setup and staging complete.")


def compute_baseline_nlp_metrics():
    print("\n--- Step 2: Computing NLP Metrics for Closed-Book Baselines ---")
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    smooth = SmoothingFunction().method1

    baseline_files = sorted(glob.glob(os.path.join(EVAL_BASE_DIR, "model_outputs_annotated/Baselines", "*.csv")))
    print(f"Found {len(baseline_files)} baseline files.")

    for fpath in baseline_files:
        filename = os.path.basename(fpath)
        model_clean = filename.replace('answers_', '').replace('.csv', '')
        out_metric_file = os.path.join(EVAL_BASE_DIR, "individual_metrics", f"{model_clean}_baseline_individual_metrics.csv")

        if os.path.exists(out_metric_file):
            print(f"Skipping already computed NLP metrics: {os.path.basename(out_metric_file)}")
            continue

        print(f"Processing NLP: {filename} -> {os.path.basename(out_metric_file)}")
        df = pd.read_csv(fpath)
        df['golden_answer'] = df['golden_answer'].fillna("")
        df['generated_answer'] = df['generated_answer'].fillna("")

        refs = df['golden_answer'].astype(str).tolist()
        preds = df['generated_answer'].astype(str).tolist()

        rouge_scores = []
        bleu_scores = []
        meteor_scores = []

        for ref, pred in zip(refs, preds):
            s = scorer.score(ref, pred)
            rouge_scores.append(s['rougeL'].fmeasure)

            ref_tokens = nltk.word_tokenize(ref)
            pred_tokens = nltk.word_tokenize(pred)
            bleu_scores.append(sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smooth))
            meteor_scores.append(meteor_score([ref_tokens], pred_tokens))

        P, R, F1 = bert_score_eval(preds, refs, lang="en", verbose=False, device='cuda', batch_size=32)
        bert_scores = F1.cpu().numpy().tolist()

        metric_df = pd.DataFrame({
            "question": df['question'],
            "golden_answer": df['golden_answer'],
            "generated_answer": df['generated_answer'],
            "rouge_l": rouge_scores,
            "bleu": bleu_scores,
            "meteor": meteor_scores,
            "bert_score": bert_scores
        })
        metric_df.to_csv(out_metric_file, index=False)
        print(f"Saved NLP metrics: {out_metric_file} (ROUGE-L mean={np.mean(rouge_scores):.4f}, BERT mean={np.mean(bert_scores):.4f})")


def get_judge_score(prompt, model, tokenizer):
    full_prompt = f"<|im_start|>system\nStrict Evaluator.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            temperature=0.01,
            do_sample=False
        )
    res = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    match = re.search(r"(\d+\.?\d*)", res)
    return float(match.group(1)) if match else 1.0


def score_baseline_judge():
    print(f"\n--- Step 3: LLM Judge Scoring (Local Qwen2.5-7B-Instruct 4-bit Greedy) ---")
    baseline_files = sorted(glob.glob(os.path.join(EVAL_BASE_DIR, "model_outputs_annotated/Baselines", "*.csv")))
    
    files_to_score = []
    for fpath in baseline_files:
        df = pd.read_csv(fpath)
        if not all(col in df.columns and df[col].notna().all() for col in JUDGE_PROMPTS.keys()):
            files_to_score.append(fpath)

    if not files_to_score:
        print("All baseline files are already judged! Skipping model loading.")
        return

    print(f"Checking GPU VRAM for judge model ({JUDGE_MODEL})...")
    required_gb = 7.0
    while True:
        try:
            free_bytes = torch.cuda.mem_get_info()[0]
            free_gb = free_bytes / (1024 ** 3)
            if free_gb >= required_gb:
                print(f"GPU VRAM available: {free_gb:.2f} GB (>= {required_gb} GB required). Proceeding with load.")
                break
            else:
                print(f"Waiting for GPU VRAM: currently {free_gb:.2f} GB free, need >= {required_gb} GB. Retrying in 30s...")
        except Exception as e:
            print(f"Error checking VRAM: {e}. Retrying in 30s...")
        time.sleep(30)

    print(f"Loading local judge model: {JUDGE_MODEL} for {len(files_to_score)} files on CUDA:0...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4"
    )
    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL,
        quantization_config=bnb_config,
        device_map={"": 0},
        local_files_only=True
    )
    model.eval()
    print("Local judge model loaded successfully on CUDA:0.")

    for fpath in files_to_score:
        bname = os.path.basename(fpath)
        df = pd.read_csv(fpath)

        print(f"\nEvaluating: {bname}")
        for col in JUDGE_PROMPTS.keys():
            df[col] = np.nan
        df['Faithfulness'] = "NA"
        df['Relevance'] = "NA"

        for idx, row in tqdm(df.iterrows(), total=len(df), desc=bname):
            q = str(row['question'])
            ref = str(row['golden_answer'])
            a = str(row['generated_answer'])

            if not a.strip() or a == "nan" or a == "Error during generation":
                for col in JUDGE_PROMPTS:
                    df.at[idx, col] = 1.0
                continue

            for col, p_template in JUDGE_PROMPTS.items():
                p = p_template.format(question=q, reference=ref, answer=a)
                df.at[idx, col] = get_judge_score(p, model, tokenizer)

        df.to_csv(fpath, index=False)
        print(f"Saved judged baseline: {fpath}")
        print(f"Means: Correctness={df['Correctness'].mean():.2f}, Completeness={df['Completeness'].mean():.2f}, Alignment={df['Alignment'].mean():.2f}, Hallucination={df['Hallucination'].mean():.2f}")

    del model; del tokenizer
    torch.cuda.empty_cache(); gc.collect()


def build_consolidated_sheets():
    print("\n--- Step 4: Building Master Consolidated Sheets ---")
    out_dir = os.path.join(EVAL_BASE_DIR, "score_sheets")
    os.makedirs(out_dir, exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(EVAL_BASE_DIR, 'model_outputs_annotated', '**', '*.csv'), recursive=True))

    all_qa_rows = []
    summary_rows = []

    for f in csv_files:
        if 'individual_metrics' in f:
            continue

        shot_type = os.path.basename(os.path.dirname(f))
        if shot_type.lower() == 'baselines':
            shot_type = 'Baseline'
        model_name = os.path.basename(f).replace('answers_', '').replace('.csv', '')

        df = pd.read_csv(f)
        shot_label = shot_type.lower()

        nlp_file = os.path.join(EVAL_BASE_DIR, 'individual_metrics', f"{model_name}_{shot_label}_individual_metrics.csv")
        nlp_df = None
        if os.path.exists(nlp_file):
            nlp_df = pd.read_csv(nlp_file)

        for idx, row in df.iterrows():
            qa_row = {
                'Model': model_name,
                'Shot_Type': shot_type,
                'Question': row.get('question', ''),
                'Generated_Answer': row.get('generated_answer', ''),
                'Golden_Answer': row.get('golden_answer', ''),
                'Correctness': row.get('Correctness', np.nan),
                'Completeness': row.get('Completeness', np.nan),
                'Alignment': row.get('Alignment', np.nan),
                'Hallucination': row.get('Hallucination', np.nan),
                'Faithfulness': row.get('Faithfulness', np.nan),
                'Relevance': row.get('Relevance', np.nan),
            }
            if nlp_df is not None and idx < len(nlp_df):
                qa_row['BERT_Score'] = nlp_df.iloc[idx].get('bert_score', np.nan)
                qa_row['ROUGE_L'] = nlp_df.iloc[idx].get('rouge_l', np.nan)
                qa_row['BLEU'] = nlp_df.iloc[idx].get('bleu', np.nan)
                qa_row['METEOR'] = nlp_df.iloc[idx].get('meteor', np.nan)
            else:
                qa_row['BERT_Score'] = np.nan
                qa_row['ROUGE_L'] = np.nan
                qa_row['BLEU'] = np.nan
                qa_row['METEOR'] = np.nan

            all_qa_rows.append(qa_row)

        stats = {'Model': f"{model_name}_{shot_type}"}
        for col in ['Correctness', 'Completeness', 'Alignment', 'Hallucination', 'Faithfulness', 'Relevance']:
            if col in df.columns:
                val = pd.to_numeric(df[col], errors='coerce').mean()
                stats[col] = val if pd.notna(val) else np.nan
            else:
                stats[col] = np.nan

        if nlp_df is not None:
            stats['BERT_Score'] = nlp_df['bert_score'].mean() if 'bert_score' in nlp_df.columns else np.nan
            stats['ROUGE_L'] = nlp_df['rouge_l'].mean() if 'rouge_l' in nlp_df.columns else np.nan
            stats['BLEU'] = nlp_df['bleu'].mean() if 'bleu' in nlp_df.columns else np.nan
            stats['METEOR'] = nlp_df['meteor'].mean() if 'meteor' in nlp_df.columns else np.nan
        else:
            stats['BERT_Score'] = np.nan
            stats['ROUGE_L'] = np.nan
            stats['BLEU'] = np.nan
            stats['METEOR'] = np.nan

        summary_rows.append(stats)

    qa_df = pd.DataFrame(all_qa_rows)
    qa_path = os.path.join(out_dir, 'master_qa_pairs_all_metrics.csv')
    qa_df.to_csv(qa_path, index=False)
    print(f"Saved master QA pairs: {qa_path} ({len(qa_df)} rows)")

    sum_df = pd.DataFrame(summary_rows)
    sum_path = os.path.join(out_dir, 'master_scores_summary.csv')
    sum_df.to_csv(sum_path, index=False)
    print(f"Saved master summary: {sum_path} ({len(sum_df)} rows)")

    # Mirror to documentation/pull/round7
    pull_scores_dir = os.path.join(PULL_ROUND7_DIR, "analysis/08_results_reference_based_closedbook_v2/score_sheets")
    os.makedirs(pull_scores_dir, exist_ok=True)
    shutil.copy2(qa_path, os.path.join(pull_scores_dir, "master_qa_pairs_all_metrics.csv"))
    shutil.copy2(sum_path, os.path.join(pull_scores_dir, "master_scores_summary.csv"))

    # R6 requirement: Mirror to documentation/results/reference_based/
    os.makedirs(DOC_RESULTS_DIR, exist_ok=True)
    shutil.copy2(qa_path, os.path.join(DOC_RESULTS_DIR, "master_qa_pairs_all_metrics.csv"))
    shutil.copy2(sum_path, os.path.join(DOC_RESULTS_DIR, "master_scores_summary.csv"))
    print(f"Mirrored master sheets to publication release folder: {DOC_RESULTS_DIR}")


def main():
    print("=" * 80)
    print("STARTING ROUND 7 (V2) CLOSED-BOOK REFERENCE EVALUATOR")
    print("=" * 80)
    setup_directories()
    compute_baseline_nlp_metrics()
    score_baseline_judge()
    build_consolidated_sheets()
    print("=" * 80)
    print("EVALUATION AND MASTER SHEET COMPILATION COMPLETE!")
    print("=" * 80)


if __name__ == "__main__":
    main()
