#!/usr/bin/env python3
"""
Stage 6: Analysis - Step 03: Overall Score and Bootstrap Analysis
Implements min-max composite scaling across 6 core metrics:
  - Correctness, Completeness, Hallucination, BERT_Score, METEOR, ROUGE_L
Runs non-parametric bootstrap resampling over the 147 questions to evaluate
the statistical difference between the top-performing models (Qwen2.5-7B-Instruct vs Gemma3-27B).
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

CORE_METRICS = [
    "Correctness",
    "Completeness",
    "Hallucination",
    "BERT_Score",
    "METEOR",
    "ROUGE_L"
]

def parse_args():
    parser = argparse.ArgumentParser(description="Overall composite score and bootstrap confidence interval.")
    parser.add_argument("--input_qa", type=str, default="data/evaluation/final/master_qa_pairs_final_6615.csv", help="Input master QA sheet (final scoring basis; use data/evaluation/master_qa_pairs_reported_metrics.csv for the manuscript v18 sheet)")
    parser.add_argument("--condition", type=str, default="few_shot", help="Condition to analyze (few_shot or zero_shot)")
    parser.add_argument("--n_resamples", type=int, default=1000, help="Number of bootstrap resamples")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for reproducibility")
    parser.add_argument("--nlp_variant", choices=["as_scored", "recomputed_all", "raw_replaced", "excluded"], default="as_scored",
                        help="230 answers (mostly refusals) carry BERTScore/ROUGE-L/BLEU/METEOR = 0 in the reported sheet. "
                             "as_scored: use the sheet given by --input_qa as it is (the final sheet by default); "
                             "recomputed_all: use the NLP metrics recomputed from the shipped answer text for ALL 6,615 answers "
                             "(one rule for every answer; the reported NLP values of the original answer sets cannot be reproduced "
                             "from the shipped text, see PROVENANCE.md); "
                             "raw_replaced: recomputed values only for the 230 zero-scored answers; excluded: drop those 230 from the NLP means. "
                             "The three alternatives are a sensitivity analysis of the manuscript v18 basis: they read --r28_sheet (the v18 judge scores with the recomputed raw NLP columns), not the final sheet.")
    parser.add_argument("--r28_sheet", type=str, default="data/evaluation/extras/master_qa_pairs_all_metrics_r28.csv")
    parser.add_argument("--output_csv", type=str, default=None, help="Output path (default: data/tables_figures/overall_composite_<condition>_<variant>.csv)")
    return parser.parse_args()

def compute_model_composite_scores(df_condition):
    """
    Min-max scales the 6 core metrics across the 15 models within the condition,
    then takes the arithmetic mean across the six scaled dimensions.
    """
    means = df_condition.groupby("Model")[CORE_METRICS].mean()
    norm_means = (means - means.min()) / (means.max() - means.min())
    composite = norm_means.mean(axis=1)
    return composite, norm_means

def run_bootstrap_ci(df_condition, model_a="Qwen_Qwen2.5-7B-Instruct", model_b="gemma3_27b", n_resamples=1000, seed=2026):
    """
    Resamples questions with replacement across the 147 benchmark items,
    recomputes the min-max composite score, and calculates the paired difference distribution.
    """
    np.random.seed(seed)
    # Resample by Question_Number: the benchmark has 147 questions (question TEXT has 159 spellings
    # because one sheet folds accents, so keying on text would give a different resampling unit).
    questions = np.sort(df_condition["Question_Number"].unique())
    n_q = len(questions)
    assert n_q == 147, n_q

    # Pre-index by question for fast vector lookups
    indexed = df_condition.set_index("Question_Number").sort_index()
    diffs = []
    
    for _ in range(n_resamples):
        sampled_q = np.random.choice(questions, size=n_q, replace=True)
        sub = indexed.loc[sampled_q]
        comp, _ = compute_model_composite_scores(sub)
        diff = comp[model_a] - comp[model_b]
        diffs.append(diff)
        
    ci_lower = np.percentile(diffs, 2.5)
    ci_upper = np.percentile(diffs, 97.5)
    return ci_lower, ci_upper, diffs

def main():
    args = parse_args()
    print("=" * 80)
    print("RadSEN-RAG: Stage 6 Analysis - Overall Composite Score & Bootstrap CI")
    print("=" * 80)
    
    if args.nlp_variant == "as_scored":
        df = pd.read_csv(args.input_qa)
    else:
        df = pd.read_csv(args.r28_sheet)
        z = df["nlp_zeroed_in_r27"].astype(bool)
        if args.nlp_variant == "recomputed_all":
            z = pd.Series(True, index=df.index)
        pairs = {"BERT_Score": "BERT_Score_raw", "METEOR": "METEOR_raw", "ROUGE_L": "ROUGE_L_raw"}
        for col, raw in pairs.items():
            if args.nlp_variant in ("raw_replaced", "recomputed_all"):
                df.loc[z, col] = df.loc[z, raw]
            else:
                df.loc[z, col] = np.nan
        print(f"NLP variant {args.nlp_variant}: {int(z.sum())} answers affected")
    
    # Map condition names if necessary
    cond_target = args.condition
    df_cond = df[df["Condition"].isin([cond_target, cond_target.replace("_", ""), "Fewshot" if "few" in cond_target else "Zeroshot"])]
    if len(df_cond) == 0:
        raise ValueError(f"No records found for condition {cond_target}")

    print(f"Condition: {cond_target} ({len(df_cond)} records across {df_cond['Model'].nunique()} models)")
    
    composite, norm_table = compute_model_composite_scores(df_cond)
    composite_sorted = composite.sort_values(ascending=False)
    
    print("\nOverall Min-Max Composite Scores (Mean of 6 normalized metrics):")
    print("-" * 60)
    for model_name, score in composite_sorted.items():
        print(f"  {model_name:42s}: {score:.4f} (rounds to {score:.3f})")
    print("-" * 60)

    # Key model lookups
    qwen_key = [k for k in composite.index if "Qwen" in k][0]
    gemma_key = [k for k in composite.index if "gemma3" in k][0]
    llama4_key = [k for k in composite.index if "llama4" in k][0]
    
    qwen_score = composite[qwen_key]
    gemma_score = composite[gemma_key]
    llama4_score = composite[llama4_key]
    
    print(f"\nKey Model Performance ({cond_target}):")
    print(f"  Qwen2.5-7B-Instruct: {qwen_score:.4f}")
    print(f"  Gemma-3-27B:         {gemma_score:.4f}")
    print(f"  Llama4:              {llama4_score:.4f}")

    # Bootstrap comparison 1: Qwen - Gemma3
    print(f"\nRunning Bootstrap Resampling ({args.n_resamples} iterations, seed={args.seed}) for {qwen_key} - {gemma_key}...")
    ci_low_qg, ci_high_qg, _ = run_bootstrap_ci(df_cond, qwen_key, gemma_key, n_resamples=args.n_resamples, seed=args.seed)
    print(f"  Comparison (Qwen - Gemma3) 95% Confidence Interval: [{ci_low_qg:.3f}, {ci_high_qg:.3f}]")

    # Bootstrap comparison 2: Qwen - Llama4
    print(f"\nRunning Bootstrap Resampling ({args.n_resamples} iterations, seed={args.seed}) for {qwen_key} - {llama4_key}...")
    ci_low_ql, ci_high_ql, _ = run_bootstrap_ci(df_cond, qwen_key, llama4_key, n_resamples=args.n_resamples, seed=args.seed)
    print(f"  Comparison (Qwen - Llama4) 95% Confidence Interval: [{ci_low_ql:.3f}, {ci_high_ql:.3f}]")
    
    out_csv = args.output_csv or f"data/tables_figures/overall_composite_{cond_target}_{args.nlp_variant}.csv"
    if out_csv:
        args.output_csv = out_csv
        os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
        res_df = pd.DataFrame({
            "Model": composite_sorted.index,
            "Overall_Composite_Score": composite_sorted.values
        })
        res_df.to_csv(args.output_csv, index=False)
        print(f"\nSaved composite rankings to {args.output_csv}")

if __name__ == "__main__":
    main()
