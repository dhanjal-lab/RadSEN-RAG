#!/usr/bin/env python3
"""
Stage 5: Evaluation - Step 01: Classical NLP Metrics Computation
Computes ROUGE-L, BLEU-4, METEOR, and BERTScore (roberta-large) between model answers and reference answers.
"""

import os
import sys

# Set HF_HUB_OFFLINE=1 yourself to forbid downloads; by default roberta-large is downloaded on first use.
import argparse
import json
import pandas as pd
import numpy as np
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from bert_score import score as bert_score_eval
from tqdm import tqdm

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet", quiet=True)
    nltk.download("punkt", quiet=True)

def parse_args():
    parser = argparse.ArgumentParser(description="Compute classical NLP metrics.")
    parser.add_argument("--candidate_csv", type=str, required=True, help="Input CSV with generated_answer")
    parser.add_argument("--benchmark_json", type=str, default="data/benchmark/golden_qa.json", help="Benchmark golden QA JSON")
    parser.add_argument("--output_csv", type=str, default=None, help="Output CSV path for NLP scores")
    parser.add_argument("--device", type=str, default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu", help="Device for BERTScore")
    return parser.parse_args()

def compute_nlp_metrics(candidates, references, device="cpu"):
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    smooth = SmoothingFunction().method1
    
    rouge_l_scores = []
    bleu_scores = []
    meteor_scores = []
    
    for cand, ref in zip(candidates, references):
        cand_str = str(cand).strip() if pd.notna(cand) else ""
        ref_str = str(ref).strip() if pd.notna(ref) else ""
        
        # ROUGE-L
        r_res = rouge.score(ref_str, cand_str)
        rouge_l_scores.append(r_res["rougeL"].fmeasure)
        
        # BLEU-4
        cand_tok = nltk.word_tokenize(cand_str)   # no lower-casing: same as legacy/run_evaluation_closedbook_v2.py
        ref_tok = [nltk.word_tokenize(ref_str)]
        b_res = sentence_bleu(ref_tok, cand_tok, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)
        bleu_scores.append(b_res)
        
        # METEOR
        try:
            m_res = meteor_score(ref_tok, cand_tok)
        except Exception as e:  # do not hide a missing NLTK resource as a score of 0
            raise RuntimeError(f"METEOR failed (are the NLTK 'wordnet' and 'omw-1.4' data installed?): {e}")
        meteor_scores.append(m_res)
        
    # BERTScore
    print(f"Computing BERTScore (roberta-large) on {len(candidates)} pairs...")
    try:
        P, R, F1 = bert_score_eval(candidates, references, model_type="roberta-large", device=device, verbose=False)
        bert_scores = F1.numpy().tolist()
    except Exception as e:  # never turn a failure into a score of 0
        raise RuntimeError(f"BERTScore failed (is roberta-large downloadable or cached?): {e}")
        
    return {
        "ROUGE_L": rouge_l_scores,
        "BLEU": bleu_scores,
        "METEOR": meteor_scores,
        "BERT_Score": bert_scores
    }

def main():
    args = parse_args()
    df = pd.read_csv(args.candidate_csv)
    with open(args.benchmark_json, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
        
    gold_refs = [item.get("reference_answer", item.get("answer", "")) for item in gold_data]
    if len(df) != len(gold_refs):
        gold_refs = gold_refs[:len(df)]
        
    ANS = next(c for c in ("generated_answer", "Generated_Answer", "answer") if c in df.columns)  # shipped files use "answer" or "Generated_Answer"
    candidates = df[ANS].tolist()
    metrics = compute_nlp_metrics(candidates, gold_refs, device=args.device)
    for k, v in metrics.items():
        df[k] = v
        
    out_csv = args.output_csv or args.candidate_csv.replace(".csv", "_nlp_metrics.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved NLP metrics to {out_csv}")

if __name__ == "__main__":
    main()
