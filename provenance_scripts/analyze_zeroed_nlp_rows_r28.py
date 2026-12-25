#!/usr/bin/env python3
"""
Round 28 - Section 4: NLP Zeroed Rows Analysis, Raw Recomputation & Composite Impact
====================================================================================
1. Forensic audit of the 230 zeroed rows:
   - Origin: scripts/patch_nlp.py dated 2026-09-07 17:09:54
   - Outputs: documentation/pull/round28/tables/nlp_zeroed_230_rows_analysis.csv
2. Refusal counts:
   - Refusal-like answers matching regex in original sets NOT zeroed vs regenerated sets.
3. Raw NLP Metrics Recomputation using original evaluator functions:
   - rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
   - sentence_bleu(..., smoothing_function=SmoothingFunction().method1)
   - meteor_score
   - bert_score (lang='en')
   - Saves: documentation/pull/round28/tables/master_qa_pairs_all_metrics_r28.csv
     with columns: BERT_Score_raw, ROUGE_L_raw, BLEU_raw, METEOR_raw, nlp_zeroed_in_r27
4. Overall Composite Scores (Three Ways):
   - Min-max composite scaling across 6 core metrics (Correctness, Completeness, Hallucination, BERTScore, METEOR, ROUGE-L)
   - Variants:
     (a) r27 as is
     (b) 230 rows replaced by raw recomputed NLP values
     (c) 230 rows excluded from NLP means
   - Bootstrapped on Question_Number (147 clusters, 1000 resamples, seed 2026)
   - Reports full rankings, Qwen minus Gemma3, Qwen minus Llama4 with 95% CIs, and DeepSeek-Coder mean BERTScore.
   - Saves: documentation/pull/round28/tables/overall_composite_three_ways_r28.csv
5. Chat-Template Tokens & Invented Turns Census:
   - Saves: documentation/pull/round28/tables/chat_template_tokens_census.csv
6. Text Normalisation Impact (Manuscript claim check):
   - Regex removing citation markers ("Source n", "[n]", URLs)
   - Saves side-by-side means: documentation/pull/round28/tables/nlp_metrics_normalised_comparison.csv
"""

import os
import sys
import re
import time
import numpy as np
import pandas as pd
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from bert_score import score as bert_score_eval

BASE_DIR = os.environ.get("RADSENRAG_WORKSPACE", ".")
INPUT_CSV = os.path.join(BASE_DIR, "release/RISK-RAG/data/evaluation/master_qa_pairs_reported_metrics.csv")
OUT_DIR = os.path.join(BASE_DIR, "documentation/pull/round28")
TABLES_DIR = os.path.join(OUT_DIR, "tables")
CACHE_DIR = os.path.join(OUT_DIR, "cache")

os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# 1. Regex patterns
# Flexible refusal regex accounting for ASCII and curly apostrophes
REFUSAL_PATTERN = r"(?:as an ai|i am an ai|i cannot|i am sorry|i[’']m sorry|don[’']t have the capability|do not have the capability|language model)"
refusal_regex = re.compile(REFUSAL_PATTERN, re.IGNORECASE)

CHAT_TOKENS_PATTERN = r"(<\|im_end\|>|<\|im_start\|>|</s>|<s>|\[INST\]|\[/INST\]|<\|eot_id\|>|<\|start_header_id\|>|<\|end_header_id\|>)"
chat_tokens_regex = re.compile(CHAT_TOKENS_PATTERN, re.IGNORECASE)

INVENTED_TURNS_PATTERN = r"(?:\n|^)(?:User:|Human:|Question:|Assistant:|AI:)"
invented_turns_regex = re.compile(INVENTED_TURNS_PATTERN)

CORE_METRICS = ["Correctness", "Completeness", "Hallucination", "BERT_Score", "METEOR", "ROUGE_L"]

def clean_citations(text):
    """Normalizes text by removing citation markers [n], 'Source n', and URLs."""
    t = str(text)
    # Remove URLs
    t = re.sub(r"https?://\S+", "", t)
    # Remove [1], [1, 2], [PMC12345]
    t = re.sub(r"\[[0-9,\s\-PMCpmc]+\]", "", t)
    # Remove 'Source n', 'Source: n', 'Sources: n'
    t = re.sub(r"\bSources?\s*(?::|\b)\s*[0-9,\s\-]+", "", t, flags=re.IGNORECASE)
    # Normalize extra whitespaces
    t = " ".join(t.split())
    return t

def run_paired_bootstrap(vec_a, vec_b, n_resamples=1000, seed=2026):
    rng = np.random.RandomState(seed)
    diff = np.array(vec_a) - np.array(vec_b)
    obs = float(np.mean(diff))
    n = len(diff)
    boot = []
    for _ in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        boot.append(float(np.mean(diff[idx])))
    return obs, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), float(np.std(boot))

def main():
    t_start = time.time()
    print("=" * 100)
    print("RadSEN-RAG: Stage 6 Analysis - Section 4 Zeroed NLP Rows & Composites Pipeline")
    print("=" * 100)

    # 1. Load Master Reported Metrics
    print("\n[Step 1] Loading master_qa_pairs_reported_metrics.csv...")
    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} rows across {df['Model'].nunique()} models and {df['Condition'].nunique()} conditions.")

    # 2. Identify the 230 Zeroed Rows
    zeroed_mask = (df["ROUGE_L"] == 0.0) & (df["BLEU"] == 0.0) & (df["METEOR"] == 0.0) & (df["BERT_Score"] == 0.0)
    df_zeroed = df[zeroed_mask].copy()
    print(f"Identified {len(df_zeroed)} zeroed rows (expected 230).")

    # 3. Section 4.2: List the 230 rows with details and refusal match flag
    zeroed_rows_list = []
    for _, r in df_zeroed.iterrows():
        ans_str = str(r["Generated_Answer"])
        match_ref = bool(refusal_regex.search(ans_str))
        zeroed_rows_list.append({
            "Model": r["Model"],
            "Condition": r["Condition"],
            "Question_Number": r["Question_Number"],
            "Generated_Answer_200": ans_str[:200].replace("\n", " "),
            "Correctness": r["Correctness"],
            "Matches_Refusal_Rule": int(match_ref),
            "Full_Answer_Length": len(ans_str)
        })
    df_zeroed_analysis = pd.DataFrame(zeroed_rows_list)
    out_230_path = os.path.join(TABLES_DIR, "nlp_zeroed_230_rows_analysis.csv")
    df_zeroed_analysis.to_csv(out_230_path, index=False)
    print(f"Saved 230 zeroed rows audit to {out_230_path}")
    print(f"  Refusal matches in 230 rows: {df_zeroed_analysis['Matches_Refusal_Rule'].sum()} / {len(df_zeroed_analysis)}")

    # 4. Section 4.3: Count unzeroed refusal-like answers
    df_unzeroed = df[~zeroed_mask]
    orig_unzeroed = df_unzeroed[df_unzeroed["source"] == "original"]
    regen_unzeroed = df_unzeroed[df_unzeroed["source"] != "original"]

    unzeroed_refusal_orig = orig_unzeroed["Generated_Answer"].astype(str).apply(lambda x: bool(refusal_regex.search(x))).sum()
    unzeroed_refusal_regen = regen_unzeroed["Generated_Answer"].astype(str).apply(lambda x: bool(refusal_regex.search(x))).sum()

    print(f"\n[Step 2] Refusal-like answers census:")
    print(f"  - Zeroed rows: 230 (all in source=original)")
    print(f"  - Unzeroed refusal-like answers in original sets: {unzeroed_refusal_orig}")
    print(f"  - Unzeroed refusal-like answers in regenerated sets: {unzeroed_refusal_regen}")

    # 5. Section 4.4: Recompute Raw NLP Metrics for All Rows
    print("\n[Step 3] Recomputing Raw NLP Metrics using original evaluator functions...")
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    smooth = SmoothingFunction().method1

    # Check cache for raw NLP metrics
    cache_nlp_path = os.path.join(CACHE_DIR, "raw_nlp_metrics_all_6615.parquet")
    if os.path.exists(cache_nlp_path):
        print(f"  Loading cached raw NLP metrics from {cache_nlp_path}...")
        df_raw_nlp = pd.read_parquet(cache_nlp_path)
    else:
        print("  Computing ROUGE-L, BLEU, METEOR for all 6,615 rows...")
        rouge_l_raw = []
        bleu_raw = []
        meteor_raw = []

        for _, r in df.iterrows():
            ref = str(r["Golden_Answer"]) if pd.notna(r["Golden_Answer"]) else ""
            ans = str(r["Generated_Answer"]) if pd.notna(r["Generated_Answer"]) else ""

            if not ans.strip():
                rouge_l_raw.append(0.0)
                bleu_raw.append(0.0)
                meteor_raw.append(0.0)
                continue

            # ROUGE-L
            s = scorer.score(ref, ans)
            rouge_l_raw.append(float(s["rougeL"].fmeasure))

            # BLEU & METEOR
            ref_toks = nltk.word_tokenize(ref)
            ans_toks = nltk.word_tokenize(ans)
            b = sentence_bleu([ref_toks], ans_toks, smoothing_function=smooth)
            m = meteor_score([ref_toks], ans_toks)
            bleu_raw.append(float(b))
            meteor_raw.append(float(m))

        print("  Computing BERTScore on CPU (batch_size=32)...")
        refs_all = [str(x) if pd.notna(x) else "" for x in df["Golden_Answer"]]
        ans_all = [str(x) if pd.notna(x) else "" for x in df["Generated_Answer"]]
        
        # Batch BERTScore
        P, R, F1 = bert_score_eval(ans_all, refs_all, lang="en", verbose=True, device="cpu", batch_size=32)
        bert_score_raw = [float(f) for f in F1.numpy()]

        df_raw_nlp = pd.DataFrame({
            "BERT_Score_raw": bert_score_raw,
            "ROUGE_L_raw": rouge_l_raw,
            "BLEU_raw": bleu_raw,
            "METEOR_raw": meteor_raw
        })
        df_raw_nlp.to_parquet(cache_nlp_path)
        print(f"  Cached recomputed raw NLP metrics to {cache_nlp_path}")

    # Build master_qa_pairs_all_metrics_r28.csv
    print("\n[Step 4] Assembling master_qa_pairs_all_metrics_r28.csv...")
    df_r28 = df.copy()
    df_r28["BERT_Score_raw"] = df_raw_nlp["BERT_Score_raw"]
    df_r28["ROUGE_L_raw"] = df_raw_nlp["ROUGE_L_raw"]
    df_r28["BLEU_raw"] = df_raw_nlp["BLEU_raw"]
    df_r28["METEOR_raw"] = df_raw_nlp["METEOR_raw"]
    df_r28["nlp_zeroed_in_r27"] = zeroed_mask.astype(int)

    out_r28_path = os.path.join(TABLES_DIR, "master_qa_pairs_all_metrics_r28.csv")
    df_r28.to_csv(out_r28_path, index=False)
    print(f"Saved master QA sheet with raw metrics to {out_r28_path}")

    # 6. Section 4.5: Overall Composite Scores (Three Ways)
    print("\n[Step 5] Computing Overall Composite Scores Three Ways...")
    # Conditions: few_shot and zero_shot
    def evaluate_composite_variant(df_source, condition, nlp_mode):
        """
        nlp_mode:
          - "as_is": reported r27 NLP metrics
          - "raw_replaced": raw NLP metrics replacing zeroed rows
          - "excluded": 230 zeroed rows excluded when computing NLP means
        """
        sub = df_source[df_source["Condition"] == condition].copy()
        
        if nlp_mode == "as_is":
            # Uses original reported metrics
            means = sub.groupby("Model")[CORE_METRICS].mean()
        elif nlp_mode == "raw_replaced":
            # Replace NLP metrics with raw for the zeroed rows
            sub_rep = sub.copy()
            sub_rep["BERT_Score"] = sub_rep["BERT_Score_raw"]
            sub_rep["ROUGE_L"] = sub_rep["ROUGE_L_raw"]
            sub_rep["BLEU"] = sub_rep["BLEU_raw"]
            sub_rep["METEOR"] = sub_rep["METEOR_raw"]
            means = sub_rep.groupby("Model")[CORE_METRICS].mean()
        elif nlp_mode == "excluded":
            # Exclude the zeroed rows from NLP means
            sub_non_zero = sub[sub["nlp_zeroed_in_r27"] == 0]
            nlp_means = sub_non_zero.groupby("Model")[["BERT_Score", "METEOR", "ROUGE_L"]].mean()
            judge_means = sub.groupby("Model")[["Correctness", "Completeness", "Hallucination"]].mean()
            means = pd.concat([judge_means, nlp_means], axis=1)
            
        norm = (means - means.min()) / (means.max() - means.min())
        composite = norm.mean(axis=1)
        return composite, means

    def bootstrap_composite_diff(df_source, condition, nlp_mode, model_a="Qwen_Qwen2.5-7B-Instruct", model_b="gemma3_27b", n_resamples=1000, seed=2026):
        rng = np.random.RandomState(seed)
        sub = df_source[df_source["Condition"] == condition].copy()
        
        # Prepare working columns
        if nlp_mode == "as_is":
            w_df = sub.copy()
        elif nlp_mode == "raw_replaced":
            w_df = sub.copy()
            w_df["BERT_Score"] = w_df["BERT_Score_raw"]
            w_df["ROUGE_L"] = w_df["ROUGE_L_raw"]
            w_df["METEOR"] = w_df["METEOR_raw"]
        elif nlp_mode == "excluded":
            w_df = sub.copy()
            # Set NLP values of zeroed rows to NaN so .mean() ignores them
            w_df.loc[w_df["nlp_zeroed_in_r27"] == 1, ["BERT_Score", "METEOR", "ROUGE_L"]] = np.nan

        # Keyed on Question_Number (1..147)
        q_nums = np.sort(w_df["Question_Number"].unique())
        n_q = len(q_nums)
        
        diffs = []
        for _ in range(n_resamples):
            boot_qs = rng.choice(q_nums, size=n_q, replace=True)
            # Sample by repeating question blocks
            sampled_dfs = [w_df[w_df["Question_Number"] == q] for q in boot_qs]
            boot_sub = pd.concat(sampled_dfs, ignore_index=True)
            
            means = boot_sub.groupby("Model")[CORE_METRICS].mean()
            norm = (means - means.min()) / (means.max() - means.min())
            comp = norm.mean(axis=1)
            diffs.append(comp[model_a] - comp[model_b])
            
        point_diff = np.mean(diffs)
        ci_low = np.percentile(diffs, 2.5)
        ci_high = np.percentile(diffs, 97.5)
        se = np.std(diffs)
        return point_diff, ci_low, ci_high, se

    comp_rows = []
    print("\nComposite Scores & Key Contrasts Across Variants:")
    print("-" * 105)
    print(f"{'Condition':<12} | {'Variant':<14} | {'Qwen':<7} | {'Gemma3':<7} | {'Llama4':<7} | {'Qwen-Gemma [95% CI]':<26} | {'DeepSeek-Coder BERTScore':<24}")
    print("-" * 105)

    for cond in ["few_shot", "zero_shot"]:
        for var_name, var_key in [("(a) As Is", "as_is"), ("(b) Raw Replaced", "raw_replaced"), ("(c) Excluded", "excluded")]:
            comp, raw_means = evaluate_composite_variant(df_r28, cond, var_key)
            
            qwen_val = comp.get("Qwen_Qwen2.5-7B-Instruct", np.nan)
            gemma_val = comp.get("gemma3_27b", np.nan)
            llama_val = comp.get("llama4_latest", np.nan)
            
            # DeepSeek-Coder BERTScore
            ds_bert = raw_means.loc["deepseek-ai_deepseek-coder-6.7b-instruct", "BERT_Score"] if "deepseek-ai_deepseek-coder-6.7b-instruct" in raw_means.index else np.nan
            
            # Bootstrap CIs for Qwen - Gemma3 and Qwen - Llama4
            diff_q_g, ci_l_g, ci_h_g, se_g = bootstrap_composite_diff(df_r28, cond, var_key, "Qwen_Qwen2.5-7B-Instruct", "gemma3_27b")
            diff_q_l, ci_l_l, ci_h_l, se_l = bootstrap_composite_diff(df_r28, cond, var_key, "Qwen_Qwen2.5-7B-Instruct", "llama4_latest")
            
            ci_g_str = f"{diff_q_g:+.3f} [{ci_l_g:+.3f}, {ci_h_g:+.3f}]"
            print(f"{cond:<12} | {var_name:<14} | {qwen_val:<7.3f} | {gemma_val:<7.3f} | {llama_val:<7.3f} | {ci_g_str:<26} | {ds_bert:<24.4f}")
            
            # Record rankings
            ranks = comp.sort_values(ascending=False)
            for rk, (model_name, s_val) in enumerate(ranks.items(), start=1):
                comp_rows.append({
                    "Condition": cond,
                    "Variant": var_name,
                    "Rank": rk,
                    "Model": model_name,
                    "Composite_Score": round(s_val, 4),
                    "DeepSeek_BERTScore": round(ds_bert, 4) if model_name == "deepseek-ai_deepseek-coder-6.7b-instruct" else np.nan,
                    "Qwen_minus_Gemma3": round(diff_q_g, 4) if model_name == "Qwen_Qwen2.5-7B-Instruct" else np.nan,
                    "Qwen_minus_Gemma3_CI_low": round(ci_l_g, 4) if model_name == "Qwen_Qwen2.5-7B-Instruct" else np.nan,
                    "Qwen_minus_Gemma3_CI_high": round(ci_h_g, 4) if model_name == "Qwen_Qwen2.5-7B-Instruct" else np.nan,
                    "Qwen_minus_Llama4": round(diff_q_l, 4) if model_name == "Qwen_Qwen2.5-7B-Instruct" else np.nan,
                    "Qwen_minus_Llama4_CI_low": round(ci_l_l, 4) if model_name == "Qwen_Qwen2.5-7B-Instruct" else np.nan,
                    "Qwen_minus_Llama4_CI_high": round(ci_h_l, 4) if model_name == "Qwen_Qwen2.5-7B-Instruct" else np.nan
                })

    df_comp_out = pd.DataFrame(comp_rows)
    out_comp_path = os.path.join(TABLES_DIR, "overall_composite_three_ways_r28.csv")
    df_comp_out.to_csv(out_comp_path, index=False)
    print(f"\nSaved overall composite comparisons to {out_comp_path}")

    # 7. Section 4.6: Chat-Template Tokens & Invented Turns Census
    print("\n[Step 6] Counting Chat-Template Tokens and Invented Turns...")
    census_rows = []
    for (m, c), group in df.groupby(["Model", "Condition"]):
        ans_list = group["Generated_Answer"].astype(str).tolist()
        
        n_chat_tokens = sum(1 for a in ans_list if chat_tokens_regex.search(a))
        n_invented_turns = sum(1 for a in ans_list if invented_turns_regex.search(a))
        n_either = sum(1 for a in ans_list if chat_tokens_regex.search(a) or invented_turns_regex.search(a))
        
        census_rows.append({
            "Model": m,
            "Condition": c,
            "N_Answers": len(group),
            "Answers_with_Chat_Tokens": n_chat_tokens,
            "Answers_with_Invented_Turns": n_invented_turns,
            "Answers_with_Either": n_either
        })

    df_census = pd.DataFrame(census_rows)
    out_census_path = os.path.join(TABLES_DIR, "chat_template_tokens_census.csv")
    df_census.to_csv(out_census_path, index=False)
    print(f"Saved chat tokens census to {out_census_path}")
    print("Total answers with chat template tokens across corpus:", df_census["Answers_with_Chat_Tokens"].sum())
    print("Total answers with invented turns across corpus:", df_census["Answers_with_Invented_Turns"].sum())

    # 8. Section 4.7: Normalised vs Raw NLP Metrics Impact
    print("\n[Step 7] Testing Text Normalisation Claim & Computing Side-by-Side Means...")
    # Check cache for normalised NLP metrics
    cache_norm_path = os.path.join(CACHE_DIR, "nlp_metrics_normalised_comparison_raw.parquet")
    if os.path.exists(cache_norm_path):
        print(f"  Loading cached normalised NLP metrics from {cache_norm_path}...")
        df_norm_nlp = pd.read_parquet(cache_norm_path)
    else:
        print("  Evaluating normalised text metrics...")
        cleaned_ans_all = [clean_citations(a) for a in ans_all]
        cleaned_refs_all = [clean_citations(r) for r in refs_all]
        
        norm_rouge = []
        norm_bleu = []
        norm_meteor = []
        for ref, ans in zip(cleaned_refs_all, cleaned_ans_all):
            if not ans.strip():
                norm_rouge.append(0.0)
                norm_bleu.append(0.0)
                norm_meteor.append(0.0)
                continue
            s = scorer.score(ref, ans)
            norm_rouge.append(float(s["rougeL"].fmeasure))
            
            ref_toks = nltk.word_tokenize(ref)
            ans_toks = nltk.word_tokenize(ans)
            norm_bleu.append(float(sentence_bleu([ref_toks], ans_toks, smoothing_function=smooth)))
            norm_meteor.append(float(meteor_score([ref_toks], ans_toks)))
            
        print("  Computing BERTScore on normalised text...")
        P, R, F1 = bert_score_eval(cleaned_ans_all, cleaned_refs_all, lang="en", verbose=False, device="cpu", batch_size=32)
        norm_bert = [float(f) for f in F1.numpy()]
        
        df_norm_nlp = pd.DataFrame({
            "BERT_Score_norm": norm_bert,
            "ROUGE_L_norm": norm_rouge,
            "BLEU_norm": norm_bleu,
            "METEOR_norm": norm_meteor
        })
        df_norm_nlp.to_parquet(cache_norm_path)
        print(f"  Cached normalised metrics to {cache_norm_path}")

    # Combine for side-by-side comparison across all 15 models x 3 conditions (45 sets)
    df_compare = df.copy()
    df_compare["BERT_Score_raw"] = df_raw_nlp["BERT_Score_raw"]
    df_compare["ROUGE_L_raw"] = df_raw_nlp["ROUGE_L_raw"]
    df_compare["BLEU_raw"] = df_raw_nlp["BLEU_raw"]
    df_compare["METEOR_raw"] = df_raw_nlp["METEOR_raw"]
    
    df_compare["BERT_Score_norm"] = df_norm_nlp["BERT_Score_norm"]
    df_compare["ROUGE_L_norm"] = df_norm_nlp["ROUGE_L_norm"]
    df_compare["BLEU_norm"] = df_norm_nlp["BLEU_norm"]
    df_compare["METEOR_norm"] = df_norm_nlp["METEOR_norm"]

    comp_set_rows = []
    for (m, c), group in df_compare.groupby(["Model", "Condition"]):
        comp_set_rows.append({
            "Model": m,
            "Condition": c,
            "BERT_Score_Raw": round(group["BERT_Score_raw"].mean(), 4),
            "BERT_Score_Norm": round(group["BERT_Score_norm"].mean(), 4),
            "ROUGE_L_Raw": round(group["ROUGE_L_raw"].mean(), 4),
            "ROUGE_L_Norm": round(group["ROUGE_L_norm"].mean(), 4),
            "BLEU_Raw": round(group["BLEU_raw"].mean(), 4),
            "BLEU_Norm": round(group["BLEU_norm"].mean(), 4),
            "METEOR_Raw": round(group["METEOR_raw"].mean(), 4),
            "METEOR_Norm": round(group["METEOR_norm"].mean(), 4)
        })

    df_comp_sets = pd.DataFrame(comp_set_rows)
    out_comp_sets_path = os.path.join(TABLES_DIR, "nlp_metrics_normalised_comparison.csv")
    df_comp_sets.to_csv(out_comp_sets_path, index=False)
    print(f"Saved side-by-side normalised vs raw comparison to {out_comp_sets_path}")

    total_time = time.time() - t_start
    print("\n" + "=" * 100)
    print(f"Section 4 Pipeline Completed in {total_time:.2f}s ({total_time/60:.2f} min).")
    print("=" * 100)

if __name__ == "__main__":
    main()
