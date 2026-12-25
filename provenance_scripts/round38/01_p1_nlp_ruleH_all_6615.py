#!/usr/bin/env python3
"""
RadSEN-RAG Round 38 - Part 1: Uniform Historical-Normalisation NLP Sheet ("Rule H")
=================================================================================
Rule H Definition:
- Text normalisation: clean_text(ascii_fold(text)) applied to both Generated_Answer and Golden_Answer.
- ascii_fold is clean_special_chars from 12_fix_csv_encoding.py.
- clean_text is from results_plottnig.py.
- ROUGE-L with stemmer (rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)).
- BLEU (SmoothingFunction().method1) on lower-cased NLTK word tokens.
- METEOR on lower-cased NLTK word tokens.
- BERTScore (roberta-large, lang="en", F1) on cleaned texts.
- Empty cleaned answer scored 0.0.
- Do NOT apply refusal/gibberish zeroing patch.

Evaluates all 6,615 answers (45 sets x 147 questions).
Outputs:
1. tables/nlp_metrics_all_6615_ruleH.csv
2. tables/nlp_ruleH_agreement_by_source_condition.csv
3. tables/nlp_ruleH_agreement_20_original_sets.csv
4. tables/nlp_ruleH_230_zero_patched_rows.csv
5. tables/nlp_ruleH_non_reproducing_20examples.csv
6. tables/nlp_rules_H_R_reported_per_set.csv
7. tables/composite_rankings_side_by_side_ruleH.csv
8. tables/composite_bootstrap_side_by_side_ruleH.csv
9. tables/closed_book_vs_retrieval_ruleH.csv
"""

import os
import sys
import re
import unicodedata
import time
import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
import torch
from bert_score import score as bert_score_calc
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

# Set offline
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Robust BASE_DIR resolver
cur_dir = os.path.abspath(os.path.dirname(__file__))
while cur_dir != "/" and not os.path.exists(os.path.join(cur_dir, "release")):
    cur_dir = os.path.dirname(cur_dir)
BASE_DIR = cur_dir
ROUND38_DIR = os.path.join(BASE_DIR, "documentation/pull/round38")
TABLES_DIR = os.path.join(ROUND38_DIR, "tables")
os.makedirs(TABLES_DIR, exist_ok=True)

REPORTED_MASTER = os.path.join(BASE_DIR, "release/RISK-RAG/data/evaluation/master_qa_pairs_reported_metrics.csv")
RULE_R_CSV = os.path.join(BASE_DIR, "documentation/pull/round30/tables/nlp_metrics_all_6615_ruleR.csv")
JUDGE_NF4_CSV = os.path.join(BASE_DIR, "documentation/pull/round36/tables/judge_all_6615_rawtext.csv")
if not os.path.exists(JUDGE_NF4_CSV):
    JUDGE_NF4_CSV = os.path.join(BASE_DIR, "documentation/pull/round33/tables/judge_all_6615_rawtext.csv")
JUDGE_FP4_CSV = os.path.join(BASE_DIR, "documentation/pull/round37/tables/judge_all_6615_fp4_greedy.csv")

CORE_METRICS = ["Correctness", "Completeness", "Hallucination", "BERT_Score", "METEOR", "ROUGE_L"]

# --- Text Cleaning Functions (Rule H) ---
def ascii_fold(text):
    if not isinstance(text, str):
        return "" if pd.isna(text) else str(text)
    
    replacements = {
        "ï": "i", "ë": "e", "†": "*", "⁻": "-", "⁺": "+", "₂": "2",
        "γ": "gamma", "α": "alpha", "β": "beta", "μ": "mu", "±": "+/-",
        "–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"'
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')
    return text

def clean_text(text):
    if not isinstance(text, str) or pd.isna(text):
        return ""
    text = str(text)
    if "**Evidence**" in text:
        text = text.split("**Evidence**")[0]
    text = re.sub(r'\(?Source\s*\d+\)?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[Source\s*\d+\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'PMID:\s*\d+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def rule_h_clean(text):
    return clean_text(ascii_fold(text))

# --- Traditional Metrics Worker ---
def compute_trad_worker(args):
    idx, golden_clean, gen_clean = args
    if not gen_clean or str(gen_clean).strip() == "" or str(gen_clean).lower() == "nan":
        return idx, 0.0, 0.0, 0.0

    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rl = scorer.score(golden_clean, gen_clean)['rougeL'].fmeasure

    ref_tokens = word_tokenize(golden_clean.lower())
    gen_tokens = word_tokenize(gen_clean.lower())
    cc = SmoothingFunction()
    bleu = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=cc.method1)

    met = meteor_score([ref_tokens], gen_tokens)
    return idx, float(rl), float(bleu), float(met)

def main():
    print("=" * 80)
    print("RadSEN-RAG Round 38: Part 1 Rule H Evaluation Across All 6,615 Answers")
    print("=" * 80)

    # Ensure NLTK data
    for res in ["punkt", "wordnet"]:
        try:
            nltk.data.find(f"tokenizers/{res}" if res == "punkt" else f"corpora/{res}")
        except LookupError:
            nltk.download(res, quiet=True)

    print(f"Loading reported master from: {REPORTED_MASTER}")
    df = pd.read_csv(REPORTED_MASTER)
    print(f"Loaded {len(df)} rows.")
    assert len(df) == 6615, f"Expected 6615 rows, got {len(df)}"

    # Standardize column naming
    # Ensure Model, Condition, Question_Number, Generated_Answer, Golden_Answer
    cond_col = "Condition" if "Condition" in df.columns else "Shot_Type"
    q_col = "Question_Number" if "Question_Number" in df.columns else "question_id"
    model_col = "Model" if "Model" in df.columns else "model"
    gen_col = "Generated_Answer" if "Generated_Answer" in df.columns else "generated_answer"
    gold_col = "Golden_Answer" if "Golden_Answer" in df.columns else "golden_answer"

    df["Model"] = df[model_col]
    df["Condition"] = df[cond_col]
    df["Question_Number"] = df[q_col].astype(int)
    df["Generated_Answer"] = df[gen_col].fillna("")
    df["Golden_Answer"] = df[gold_col].fillna("")

    # Identify 230 zero-patched rows
    is_zero_patched = (
        (df["BERT_Score"] == 0) & 
        (df["ROUGE_L"] == 0) & 
        (df["BLEU"] == 0) & 
        (df["METEOR"] == 0)
    )
    df["is_zero_patched"] = is_zero_patched
    print(f"Identified {is_zero_patched.sum()} zero-patched rows.")

    # 1. Clean texts under Rule H
    print("Cleaning texts under Rule H: clean_text(ascii_fold(text))...")
    df["golden_clean"] = [rule_h_clean(t) for t in tqdm(df["Golden_Answer"], desc="Cleaning Golden")]
    df["gen_clean"] = [rule_h_clean(t) for t in tqdm(df["Generated_Answer"], desc="Cleaning Generated")]

    out_ruleH_path = os.path.join(TABLES_DIR, "nlp_metrics_all_6615_ruleH.csv")
    if os.path.exists(out_ruleH_path):
        print(f"Loading already computed Rule H metrics from: {out_ruleH_path}")
        out_ruleH_df = pd.read_csv(out_ruleH_path)
        df["BERT_Score_ruleH"] = out_ruleH_df["BERT_Score"]
        df["ROUGE_L_ruleH"] = out_ruleH_df["ROUGE_L"]
        df["BLEU_ruleH"] = out_ruleH_df["BLEU"]
        df["METEOR_ruleH"] = out_ruleH_df["METEOR"]
    else:
        # 2. Compute ROUGE-L, BLEU, METEOR in parallel
        print("Computing ROUGE-L, BLEU, and METEOR in parallel...")
        worker_args = [(idx, row["golden_clean"], row["gen_clean"]) for idx, row in df.iterrows()]
        
        num_cpus = min(cpu_count(), 32)
        with Pool(num_cpus) as pool:
            trad_results = list(tqdm(pool.imap(compute_trad_worker, worker_args, chunksize=100), total=len(worker_args), desc="Traditional Metrics"))

        trad_results.sort(key=lambda x: x[0])
        df["ROUGE_L_ruleH"] = [r[1] for r in trad_results]
        df["BLEU_ruleH"] = [r[2] for r in trad_results]
        df["METEOR_ruleH"] = [r[3] for r in trad_results]

        # 3. Compute BERTScore on GPU
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Computing BERTScore (roberta-large) on {device}...")
        
        c_gens = df["gen_clean"].tolist()
        c_golds = df["golden_clean"].tolist()

        non_empty_indices = [i for i, g in enumerate(c_gens) if g.strip() != ""]
        empty_indices = [i for i, g in enumerate(c_gens) if g.strip() == ""]

        bert_scores = [0.0] * len(df)
        if non_empty_indices:
            sub_gens = [c_gens[i] for i in non_empty_indices]
            sub_golds = [c_golds[i] for i in non_empty_indices]
            
            P, R, F1 = bert_score_calc(
                sub_gens,
                sub_golds,
                model_type="roberta-large",
                lang="en",
                verbose=True,
                device=device,
                batch_size=64
            )
            f1_list = F1.cpu().numpy().tolist()
            for i, idx in enumerate(non_empty_indices):
                bert_scores[idx] = float(f1_list[i])

        for idx in empty_indices:
            bert_scores[idx] = 0.0

        df["BERT_Score_ruleH"] = bert_scores

        out_ruleH_df = df[["Model", "Condition", "Question_Number", "BERT_Score_ruleH", "ROUGE_L_ruleH", "BLEU_ruleH", "METEOR_ruleH"]].copy()
        out_ruleH_df.columns = ["Model", "Condition", "Question_Number", "BERT_Score", "ROUGE_L", "BLEU", "METEOR"]
        out_ruleH_df.to_csv(out_ruleH_path, index=False)
        print(f"Saved: {out_ruleH_path}")

    # 5. Agreement with Reported Sheet (excluding 230 zero-patched rows)
    valid_mask = ~df["is_zero_patched"]
    valid_df = df[valid_mask].copy()

    # By source x condition
    by_src_cond = []
    for (src, cond), grp in valid_df.groupby(["source", "Condition"]):
        rec = {"source": src, "condition": cond, "total_valid_rows": len(grp)}
        for m in ["ROUGE_L", "BLEU", "METEOR", "BERT_Score"]:
            diff = np.abs(grp[f"{m}_ruleH"] - grp[m])
            rec[f"{m}_exact_matches"] = int((diff <= 1e-6).sum())
            rec[f"{m}_exact_pct"] = float((diff <= 1e-6).mean() * 100)
            rec[f"{m}_within_1e4_matches"] = int((diff <= 1e-4).sum())
            rec[f"{m}_within_1e4_pct"] = float((diff <= 1e-4).mean() * 100)
        by_src_cond.append(rec)
    by_src_cond_df = pd.DataFrame(by_src_cond)
    by_src_cond_path = os.path.join(TABLES_DIR, "nlp_ruleH_agreement_by_source_condition.csv")
    by_src_cond_df.to_csv(by_src_cond_path, index=False)
    print(f"Saved: {by_src_cond_path}")

    # For each of the 20 original sets
    orig_20_sets = valid_df[valid_df["source"] == "original"].copy()
    by_set = []
    for (m_name, cond), grp in orig_20_sets.groupby(["Model", "Condition"]):
        rec = {"model": m_name, "condition": cond, "valid_rows": len(grp)}
        for m in ["ROUGE_L", "BLEU", "METEOR", "BERT_Score"]:
            diff = np.abs(grp[f"{m}_ruleH"] - grp[m])
            rec[f"{m}_exact_matches"] = int((diff <= 1e-6).sum())
            rec[f"{m}_exact_pct"] = float((diff <= 1e-6).mean() * 100)
            rec[f"{m}_within_1e4_matches"] = int((diff <= 1e-4).sum())
            rec[f"{m}_within_1e4_pct"] = float((diff <= 1e-4).mean() * 100)
        by_set.append(rec)
    by_set_df = pd.DataFrame(by_set)
    by_set_path = os.path.join(TABLES_DIR, "nlp_ruleH_agreement_20_original_sets.csv")
    by_set_df.to_csv(by_set_path, index=False)
    print(f"Saved: {by_set_path}")

    # Zero-patched 230 rows report
    zero_df = df[df["is_zero_patched"]].copy()
    zero_summary = []
    for (m_name, cond), grp in zero_df.groupby(["Model", "Condition"]):
        zero_summary.append({
            "model": m_name,
            "condition": cond,
            "zero_patched_rows": len(grp),
            "mean_BERT_Score_ruleH": grp["BERT_Score_ruleH"].mean(),
            "mean_ROUGE_L_ruleH": grp["ROUGE_L_ruleH"].mean(),
            "mean_BLEU_ruleH": grp["BLEU_ruleH"].mean(),
            "mean_METEOR_ruleH": grp["METEOR_ruleH"].mean()
        })
    zero_summary_df = pd.DataFrame(zero_summary)
    zero_summary_path = os.path.join(TABLES_DIR, "nlp_ruleH_230_zero_patched_rows.csv")
    zero_summary_df.to_csv(zero_summary_path, index=False)
    print(f"Saved: {zero_summary_path}")

    # 6. Non-reproducing rows for 18 original sets (excluding llama3.1_8b)
    orig_18_mask = (df["source"] == "original") & (~df["Model"].str.contains("llama3.1_8b", case=False)) & (~df["is_zero_patched"])
    orig_18_df = df[orig_18_mask].copy()
    
    non_reprod_mask = False
    for m in ["ROUGE_L", "BLEU", "METEOR", "BERT_Score"]:
        non_reprod_mask = non_reprod_mask | (np.abs(orig_18_df[f"{m}_ruleH"] - orig_18_df[m]) > 1e-6)
    
    non_reprod_df = orig_18_df[non_reprod_mask]
    print(f"Found {len(non_reprod_df)} non-reproducing rows among 18 original sets.")
    
    np.random.seed(2026)
    if len(non_reprod_df) > 20:
        sample_indices = np.random.choice(non_reprod_df.index, size=20, replace=False)
        sample_df = non_reprod_df.loc[sample_indices]
    else:
        sample_df = non_reprod_df

    diff_records = []
    for idx, row in sample_df.iterrows():
        diff_records.append({
            "model": row["Model"],
            "condition": row["Condition"],
            "question_number": row["Question_Number"],
            "golden_answer_preview": row["Golden_Answer"][:100].replace("\n", " "),
            "golden_clean_preview": row["golden_clean"][:100].replace("\n", " "),
            "generated_answer_preview": row["Generated_Answer"][:100].replace("\n", " "),
            "gen_clean_preview": row["gen_clean"][:100].replace("\n", " "),
            "reported_rouge": row["ROUGE_L"],
            "ruleH_rouge": row["ROUGE_L_ruleH"],
            "diff_rouge": row["ROUGE_L_ruleH"] - row["ROUGE_L"],
            "reported_bert": row["BERT_Score"],
            "ruleH_bert": row["BERT_Score_ruleH"],
            "diff_bert": row["BERT_Score_ruleH"] - row["BERT_Score"]
        })
    diff_records_df = pd.DataFrame(diff_records)
    diff_records_path = os.path.join(TABLES_DIR, "nlp_ruleH_non_reproducing_20examples.csv")
    diff_records_df.to_csv(diff_records_path, index=False)
    print(f"Saved: {diff_records_path}")

    # 7. Per-set Means: Rule H vs Rule R vs Reported (45 sets)
    print("Computing per-set means for Rule H, Rule R, and Reported across 45 sets...")
    df_ruleR = pd.read_csv(RULE_R_CSV)
    df_merged = df.merge(
        df_ruleR[["Model", "Condition", "Question_Number", "BERT_Score", "ROUGE_L", "BLEU", "METEOR"]],
        on=["Model", "Condition", "Question_Number"],
        suffixes=("", "_ruleR")
    )

    set_means = []
    for (m_name, cond), grp in df_merged.groupby(["Model", "Condition"]):
        rec = {
            "Model": m_name,
            "Condition": cond,
            "source": grp["source"].iloc[0],
            "BERT_Score_reported": grp["BERT_Score"].mean(),
            "BERT_Score_ruleR": grp["BERT_Score_ruleR"].mean(),
            "BERT_Score_ruleH": grp["BERT_Score_ruleH"].mean(),
            "ROUGE_L_reported": grp["ROUGE_L"].mean(),
            "ROUGE_L_ruleR": grp["ROUGE_L_ruleR"].mean(),
            "ROUGE_L_ruleH": grp["ROUGE_L_ruleH"].mean(),
            "BLEU_reported": grp["BLEU"].mean(),
            "BLEU_ruleR": grp["BLEU_ruleR"].mean(),
            "BLEU_ruleH": grp["BLEU_ruleH"].mean(),
            "METEOR_reported": grp["METEOR"].mean(),
            "METEOR_ruleR": grp["METEOR_ruleR"].mean(),
            "METEOR_ruleH": grp["METEOR_ruleH"].mean()
        }
        set_means.append(rec)
    set_means_df = pd.DataFrame(set_means)
    set_means_path = os.path.join(TABLES_DIR, "nlp_rules_H_R_reported_per_set.csv")
    set_means_df.to_csv(set_means_path, index=False)
    print(f"Saved: {set_means_path}")

    # 8. Composites & Bootstrapping
    # Load NF4 judge scores and FP4 judge scores
    print("Loading Judge scores (NF4 and FP4)...")
    df_nf4 = pd.read_csv(JUDGE_NF4_CSV)
    df_fp4 = pd.read_csv(JUDGE_FP4_CSV)

    # Standardize column names
    for d, tag in [(df_nf4, "NF4"), (df_fp4, "FP4")]:
        col_rename = {}
        for c in d.columns:
            cl = c.lower()
            if cl == "model": col_rename[c] = "Model"
            elif cl in ["condition", "shot_type"]: col_rename[c] = "Condition"
            elif cl in ["question_number", "question_id"]: col_rename[c] = "Question_Number"
            elif cl == "correctness": col_rename[c] = "Correctness"
            elif cl == "completeness": col_rename[c] = "Completeness"
            elif cl == "hallucination": col_rename[c] = "Hallucination"
        d.rename(columns=col_rename, inplace=True)

    # Prepare datasets for composite ranking
    # Four configurations:
    # 1. Reported (Reported Judge + Reported NLP)
    # 2. NF4 + Rule R (Round 33)
    # 3. NF4 + Rule H
    # 4. FP4 + Rule H

    # Helper function to compute composite ranking
    def compute_composite(df_cond):
        means = df_cond.groupby("Model")[CORE_METRICS].mean()
        norm = (means - means.min()) / (means.max() - means.min())
        composite = norm.mean(axis=1)
        return composite, norm

    # Helper function for bootstrap CI
    def run_bootstrap_ci(df_cond, model_a, model_b, n_resamples=1000, seed=2026):
        np.random.seed(seed)
        questions = np.sort(df_cond["Question_Number"].unique())
        n_q = len(questions)
        indexed = df_cond.set_index("Question_Number").sort_index()
        diffs = []
        for _ in range(n_resamples):
            sampled_q = np.random.choice(questions, size=n_q, replace=True)
            sub = indexed.loc[sampled_q]
            comp, _ = compute_composite(sub.reset_index())
            diffs.append(comp[model_a] - comp[model_b])
        diffs = np.array(diffs)
        return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

    configs = {}
    
    # Config 1: Reported
    c1 = df[["Model", "Condition", "Question_Number", "Correctness", "Completeness", "Hallucination", "BERT_Score", "ROUGE_L", "METEOR"]].copy()
    configs["Reported"] = c1

    # Config 2: NF4 + Rule R
    c2 = df_ruleR[["Model", "Condition", "Question_Number", "BERT_Score", "ROUGE_L", "METEOR"]].copy()
    c2 = c2.merge(df_nf4[["Model", "Condition", "Question_Number", "Correctness", "Completeness", "Hallucination"]], on=["Model", "Condition", "Question_Number"])
    configs["NF4_RuleR"] = c2

    # Config 3: NF4 + Rule H
    c3 = out_ruleH_df[["Model", "Condition", "Question_Number", "BERT_Score", "ROUGE_L", "METEOR"]].copy()
    c3 = c3.merge(df_nf4[["Model", "Condition", "Question_Number", "Correctness", "Completeness", "Hallucination"]], on=["Model", "Condition", "Question_Number"])
    configs["NF4_RuleH"] = c3

    # Config 4: FP4 + Rule H
    c4 = out_ruleH_df[["Model", "Condition", "Question_Number", "BERT_Score", "ROUGE_L", "METEOR"]].copy()
    c4 = c4.merge(df_fp4[["Model", "Condition", "Question_Number", "Correctness", "Completeness", "Hallucination"]], on=["Model", "Condition", "Question_Number"])
    configs["FP4_RuleH"] = c4

    # Build Side-by-Side Composite Rankings
    composite_tables = {}
    for cond_name in ["few_shot", "zero_shot"]:
        c_filter = "Fewshot" if cond_name == "few_shot" else "Zeroshot"
        
        comp_df = pd.DataFrame()
        for cfg_name, cfg_data in configs.items():
            sub = cfg_data[cfg_data["Condition"].str.lower().str.replace("_", "") == cond_name.replace("_", "")]
            comp, _ = compute_composite(sub)
            rank = comp.rank(ascending=False).astype(int)
            comp_df[f"{cfg_name}_Composite"] = comp
            comp_df[f"{cfg_name}_Rank"] = rank
        
        comp_df = comp_df.sort_values(by="Reported_Rank")
        comp_df.reset_index(inplace=True)
        comp_df.rename(columns={"index": "Model"}, inplace=True)
        composite_tables[cond_name] = comp_df

    # Combine few-shot and zero-shot composite side-by-side
    few_df = composite_tables["few_shot"].copy()
    few_df["Condition"] = "Fewshot"
    zero_df = composite_tables["zero_shot"].copy()
    zero_df["Condition"] = "Zeroshot"
    all_comp_df = pd.concat([few_df, zero_df], ignore_index=True)
    comp_out_path = os.path.join(TABLES_DIR, "composite_rankings_side_by_side_ruleH.csv")
    all_comp_df.to_csv(comp_out_path, index=False)
    print(f"Saved: {comp_out_path}")

    # Bootstrap Comparisons
    print("Running Paired Bootstrap Comparisons (1,000 resamples, seed 2026)...")
    boot_records = []
    for cond_name in ["Fewshot", "Zeroshot"]:
        for cfg_name, cfg_data in configs.items():
            sub = cfg_data[cfg_data["Condition"].str.lower().str.replace("_", "") == cond_name.lower().replace("_", "")]
            diff_g, low_g, high_g = run_bootstrap_ci(sub, "Qwen_Qwen2.5-7B-Instruct", "gemma3_27b")
            diff_l, low_l, high_l = run_bootstrap_ci(sub, "Qwen_Qwen2.5-7B-Instruct", "llama4_latest")
            
            boot_records.append({
                "Configuration": cfg_name,
                "Condition": cond_name,
                "Comparison": "Qwen minus Gemma3",
                "Mean_Diff": diff_g,
                "CI_Lower": low_g,
                "CI_Upper": high_g
            })
            boot_records.append({
                "Configuration": cfg_name,
                "Condition": cond_name,
                "Comparison": "Qwen minus Llama4",
                "Mean_Diff": diff_l,
                "CI_Lower": low_l,
                "CI_Upper": high_l
            })
    boot_df = pd.DataFrame(boot_records)
    boot_out_path = os.path.join(TABLES_DIR, "composite_bootstrap_side_by_side_ruleH.csv")
    boot_df.to_csv(boot_out_path, index=False)
    print(f"Saved: {boot_out_path}")

    # Closed-book vs Retrieval Correctness comparisons
    print("Computing closed-book vs retrieval correctness counts...")
    cb_ret_records = []
    for cfg_name, cfg_data in configs.items():
        cb = cfg_data[cfg_data["Condition"].str.lower().str.contains("closed")].groupby("Model")["Correctness"].mean()
        few = cfg_data[cfg_data["Condition"].str.lower().str.contains("few")].groupby("Model")["Correctness"].mean()
        zero = cfg_data[cfg_data["Condition"].str.lower().str.contains("zero")].groupby("Model")["Correctness"].mean()
        
        models = cb.index.intersection(few.index).intersection(zero.index)
        
        cb_ge_both = int(((cb.loc[models] >= few.loc[models]) & (cb.loc[models] >= zero.loc[models])).sum())
        few_gt_zero = int((few.loc[models] > zero.loc[models]).sum())
        mean_change = float((few.loc[models] - zero.loc[models]).mean())
        
        cb_ret_records.append({
            "Configuration": cfg_name,
            "Total_Models": len(models),
            "Closed_Book_GE_Both_Retrieval": cb_ge_both,
            "Few_Shot_GT_Zero_Shot": few_gt_zero,
            "Few_Minus_Zero_Mean_Change": mean_change
        })
    cb_ret_df = pd.DataFrame(cb_ret_records)
    cb_ret_path = os.path.join(TABLES_DIR, "closed_book_vs_retrieval_ruleH.csv")
    cb_ret_df.to_csv(cb_ret_path, index=False)
    print(f"Saved: {cb_ret_path}")

    print("=" * 80)
    print("Part 1 Complete!")
    print("=" * 80)

if __name__ == "__main__":
    main()
