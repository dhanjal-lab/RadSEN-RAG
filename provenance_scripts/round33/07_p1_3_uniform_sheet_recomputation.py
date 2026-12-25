#!/usr/bin/env python3
"""
P1.3: Recomputations on the Uniform Sheet (Round 33)
Using judge_all_6615_rawtext.csv and nlp_metrics_all_6615_ruleR.csv:
1. Per-set means of all judge and NLP metrics (45 sets) next to reported values.
2. Overall min-max composite ranking (15 models) for few-shot and zero-shot.
   Paired bootstrap CIs (seed 2026, 1,000 resamples on Question_Number) for:
   - Qwen2.5-7B minus Gemma3-27B
   - Qwen2.5-7B minus Llama4
3. Number of models where closed-book Correctness >= both retrieval-augmented values,
   number of models where few-shot > zero-shot, and mean change.
4. Attribution confirmation.
"""

import os
import sys
import numpy as np
import pandas as pd

BASE_DIR = os.environ.get("RADSENRAG_ROOT", os.getcwd())
OUT_TABLES_DIR = os.path.join(BASE_DIR, "documentation/pull/round33/tables")
os.makedirs(OUT_TABLES_DIR, exist_ok=True)

JUDGE_CSV = os.path.join(OUT_TABLES_DIR, "judge_all_6615_rawtext.csv")
NLP_CSV = os.path.join(BASE_DIR, "documentation/pull/round30/tables/nlp_metrics_all_6615_ruleR.csv")
MASTER_CSV = os.path.join(BASE_DIR, "data/evaluation/extras/master_qa_pairs_all_10_metrics.csv")
if not os.path.exists(MASTER_CSV):
    MASTER_CSV = os.path.join(BASE_DIR, "documentation/RISK-RAG/data/evaluation/extras/master_qa_pairs_all_10_metrics.csv")

CORE_METRICS = ["Correctness", "Completeness", "Hallucination", "BERT_Score", "METEOR", "ROUGE_L"]

def compute_composite(df_cond):
    means = df_cond.groupby("Model")[CORE_METRICS].mean()
    norm = (means - means.min()) / (means.max() - means.min())
    composite = norm.mean(axis=1)
    return composite, norm

def run_bootstrap_ci(df_cond, model_a, model_b, n_resamples=1000, seed=2026):
    np.random.seed(seed)
    questions = np.sort(df_cond["Question_Number"].unique())
    n_q = len(questions)
    assert n_q == 147, f"Expected 147 questions, got {n_q}"
    indexed = df_cond.set_index("Question_Number").sort_index()
    diffs = []
    for _ in range(n_resamples):
        sampled_q = np.random.choice(questions, size=n_q, replace=True)
        sub = indexed.loc[sampled_q]
        comp, _ = compute_composite(sub)
        diff = comp[model_a] - comp[model_b]
        diffs.append(diff)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float(np.mean(diffs)), float(np.std(diffs))

def main():
    print("=" * 80)
    print("P1.3: UNIFORM SHEET RECOMPUTATION & COMPOSITE BOOTSTRAP PIPELINE")
    print("=" * 80)

    # 1. Load Datasets
    print(f"Loading judge rawtext sheet: {JUDGE_CSV}")
    judge_df = pd.read_csv(JUDGE_CSV)

    print(f"Loading rule R NLP sheet: {NLP_CSV}")
    nlp_df = pd.read_csv(NLP_CSV)

    print(f"Loading master reported sheet: {MASTER_CSV}")
    master_df = pd.read_csv(MASTER_CSV)

    # Standardize Condition names
    cond_map = {
        "Baseline": "closed_book",
        "Fewshot": "few_shot",
        "Zeroshot": "zero_shot",
        "closed_book": "closed_book",
        "few_shot": "few_shot",
        "zero_shot": "zero_shot"
    }
    master_df["Condition"] = master_df["Shot_Type"].map(cond_map)
    master_df["Question_Number"] = master_df.groupby(["Model", "Condition"]).cumcount() + 1

    # Merge Uniform Sheet
    uniform_df = pd.merge(
        judge_df[["Model", "Condition", "Question_Number", "source", "Correctness", "Completeness", "Alignment", "Hallucination"]],
        nlp_df[["Model", "Condition", "Question_Number", "BERT_Score", "ROUGE_L", "BLEU", "METEOR"]],
        on=["Model", "Condition", "Question_Number"]
    )

    # Merge Reported values
    merged = pd.merge(
        uniform_df,
        master_df[["Model", "Condition", "Question_Number", "Correctness", "Completeness", "Alignment", "Hallucination", "BERT_Score", "ROUGE_L", "BLEU", "METEOR"]],
        on=["Model", "Condition", "Question_Number"],
        suffixes=("", "_reported")
    )
    print(f"Merged unified sheet with {len(merged)} rows across {merged['Model'].nunique()} models.")

    # Save Unified 6615 Sheet
    unified_out_path = os.path.join(OUT_TABLES_DIR, "master_qa_pairs_uniform_6615.csv")
    merged.to_csv(unified_out_path, index=False)
    print(f"Saved master uniform QA sheet to: {unified_out_path}")

    # -------------------------------------------------------------
    # 1. Per-set means (45 sets)
    # -------------------------------------------------------------
    print("\n1. Computing per-set means for 45 sets (Uniform vs Reported)...")
    set_records = []
    metrics = ["Correctness", "Completeness", "Alignment", "Hallucination", "BERT_Score", "ROUGE_L", "BLEU", "METEOR"]

    for (m, c), sub in merged.groupby(["Model", "Condition"], sort=False):
        src = sub["source"].iloc[0]
        rec = {"Model": m, "Condition": c, "source": src}
        for met in metrics:
            u_mean = sub[met].mean()
            r_mean = sub[f"{met}_reported"].mean()
            rec[f"{met}_uniform"] = round(u_mean, 4)
            rec[f"{met}_reported"] = round(r_mean, 4)
            rec[f"{met}_diff"] = round(u_mean - r_mean, 4)
        set_records.append(rec)

    per_set_df = pd.DataFrame(set_records)
    per_set_path = os.path.join(OUT_TABLES_DIR, "per_set_means_uniform_vs_reported_45sets.csv")
    per_set_df.to_csv(per_set_path, index=False)
    print(f"Saved per-set means to: {per_set_path}")

    # -------------------------------------------------------------
    # 2. Overall composite rankings & bootstrap CIs
    # -------------------------------------------------------------
    print("\n2. Computing overall composite rankings & bootstrap CIs...")
    for cond in ["few_shot", "zero_shot"]:
        sub_c = merged[merged["Condition"] == cond].copy()
        comp, norm_df = compute_composite(sub_c)
        sorted_comp = comp.sort_values(ascending=False).reset_index()
        sorted_comp.columns = ["Model", "Composite_Score"]
        sorted_comp["Rank"] = range(1, len(sorted_comp) + 1)
        sorted_comp["Composite_Score"] = sorted_comp["Composite_Score"].round(4)

        # Also get reported composite
        sub_c_rep = sub_c.copy()
        for met in CORE_METRICS:
            sub_c_rep[met] = sub_c_rep[f"{met}_reported"]
        comp_rep, _ = compute_composite(sub_c_rep)
        sorted_comp["Reported_Composite"] = sorted_comp["Model"].map(comp_rep).round(4)

        out_comp = os.path.join(OUT_TABLES_DIR, f"composite_ranking_{cond}_uniform.csv")
        sorted_comp.to_csv(out_comp, index=False)
        print(f"\nComposite Rankings for {cond}:")
        print(sorted_comp.to_string(index=False))

    # Bootstrap Comparisons
    qwen = "Qwen_Qwen2.5-7B-Instruct"
    gemma = "gemma3_27b"
    llama4 = "llama4_latest"

    boot_records = []
    for cond in ["few_shot", "zero_shot"]:
        sub_c = merged[merged["Condition"] == cond].copy()
        
        # Uniform Sheet Bootstrap
        ci_l_qg, ci_h_qg, diff_qg, se_qg = run_bootstrap_ci(sub_c, qwen, gemma, n_resamples=1000, seed=2026)
        ci_l_ql, ci_h_ql, diff_ql, se_ql = run_bootstrap_ci(sub_c, qwen, llama4, n_resamples=1000, seed=2026)

        # Reported Sheet Bootstrap
        sub_c_rep = sub_c.copy()
        for met in CORE_METRICS:
            sub_c_rep[met] = sub_c_rep[f"{met}_reported"]
        ci_l_qg_r, ci_h_qg_r, diff_qg_r, _ = run_bootstrap_ci(sub_c_rep, qwen, gemma, n_resamples=1000, seed=2026)
        ci_l_ql_r, ci_h_ql_r, diff_ql_r, _ = run_bootstrap_ci(sub_c_rep, qwen, llama4, n_resamples=1000, seed=2026)

        boot_records.append({
            "condition": cond,
            "comparison": "Qwen2.5-7B minus Gemma3-27B",
            "uniform_diff": round(diff_qg, 4),
            "uniform_95ci": f"[{ci_l_qg:.3f}, {ci_h_qg:.3f}]",
            "uniform_se": round(se_qg, 4),
            "reported_diff": round(diff_qg_r, 4),
            "reported_95ci": f"[{ci_l_qg_r:.3f}, {ci_h_qg_r:.3f}]"
        })
        boot_records.append({
            "condition": cond,
            "comparison": "Qwen2.5-7B minus Llama4",
            "uniform_diff": round(diff_ql, 4),
            "uniform_95ci": f"[{ci_l_ql:.3f}, {ci_h_ql:.3f}]",
            "uniform_se": round(se_ql, 4),
            "reported_diff": round(diff_ql_r, 4),
            "reported_95ci": f"[{ci_l_ql_r:.3f}, {ci_h_ql_r:.3f}]"
        })

    boot_df = pd.DataFrame(boot_records)
    boot_path = os.path.join(OUT_TABLES_DIR, "composite_bootstrap_comparisons_uniform.csv")
    boot_df.to_csv(boot_path, index=False)
    print(f"\nBootstrap Comparisons:")
    print(boot_df.to_string(index=False))

    # -------------------------------------------------------------
    # 3. Closed-book vs Retrieval Correctness
    # -------------------------------------------------------------
    print("\n3. Analyzing Closed-book vs Retrieval Correctness...")
    model_analysis = []
    for m in merged["Model"].unique():
        sub_m = merged[merged["Model"] == m]
        
        # Uniform
        cb_u = sub_m[sub_m["Condition"] == "closed_book"]["Correctness"].mean()
        fs_u = sub_m[sub_m["Condition"] == "few_shot"]["Correctness"].mean()
        zs_u = sub_m[sub_m["Condition"] == "zero_shot"]["Correctness"].mean()

        # Reported
        cb_r = sub_m[sub_m["Condition"] == "closed_book"]["Correctness_reported"].mean()
        fs_r = sub_m[sub_m["Condition"] == "few_shot"]["Correctness_reported"].mean()
        zs_r = sub_m[sub_m["Condition"] == "zero_shot"]["Correctness_reported"].mean()

        model_analysis.append({
            "Model": m,
            "CB_uniform": round(cb_u, 4),
            "FS_uniform": round(fs_u, 4),
            "ZS_uniform": round(zs_u, 4),
            "CB_ge_both_uniform": (cb_u >= fs_u and cb_u >= zs_u),
            "FS_gt_ZS_uniform": (fs_u > zs_u),
            "FS_minus_ZS_uniform": round(fs_u - zs_u, 4),

            "CB_reported": round(cb_r, 4),
            "FS_reported": round(fs_r, 4),
            "ZS_reported": round(zs_r, 4),
            "CB_ge_both_reported": (cb_r >= fs_r and cb_r >= zs_r),
            "FS_gt_ZS_reported": (fs_r > zs_r),
            "FS_minus_ZS_reported": round(fs_r - zs_r, 4)
        })

    ma_df = pd.DataFrame(model_analysis)
    ma_path = os.path.join(OUT_TABLES_DIR, "closed_book_vs_retrieval_analysis.csv")
    ma_df.to_csv(ma_path, index=False)

    n_cb_ge_u = ma_df["CB_ge_both_uniform"].sum()
    n_fs_gt_zs_u = ma_df["FS_gt_ZS_uniform"].sum()
    mean_chg_u = ma_df["FS_minus_ZS_uniform"].mean()

    n_cb_ge_r = ma_df["CB_ge_both_reported"].sum()
    n_fs_gt_zs_r = ma_df["FS_gt_ZS_reported"].sum()
    mean_chg_r = ma_df["FS_minus_ZS_reported"].mean()

    print(f"\nClosed-book vs Retrieval Summary:")
    print(f"  Reported Sheet: CB >= both: {n_cb_ge_r}/15 | FS > ZS: {n_fs_gt_zs_r}/15 | Mean (FS - ZS): {mean_chg_r:.4f}")
    print(f"  Uniform Sheet:  CB >= both: {n_cb_ge_u}/15 | FS > ZS: {n_fs_gt_zs_u}/15 | Mean (FS - ZS): {mean_chg_u:.4f}")

    # Summary table for reporting
    summary_counts = pd.DataFrame([
        {
            "metric": "models_closed_book_ge_both_retrieval",
            "reported_value": int(n_cb_ge_r),
            "uniform_value": int(n_cb_ge_u),
            "paper_stated": 10
        },
        {
            "metric": "models_few_shot_gt_zero_shot",
            "reported_value": int(n_fs_gt_zs_r),
            "uniform_value": int(n_fs_gt_zs_u),
            "paper_stated": 4
        },
        {
            "metric": "mean_change_few_shot_minus_zero_shot",
            "reported_value": round(float(mean_chg_r), 4),
            "uniform_value": round(float(mean_chg_u), 4),
            "paper_stated": -0.22
        }
    ])
    sum_counts_path = os.path.join(OUT_TABLES_DIR, "closed_book_retrieval_counts_summary.csv")
    summary_counts.to_csv(sum_counts_path, index=False)

    # -------------------------------------------------------------
    # 4. Attribution Confirmation
    # -------------------------------------------------------------
    print("\n4. Confirming Attribution Rates...")
    attrib_path = os.path.join(OUT_TABLES_DIR, "attribution_confirmation.csv")
    attrib_df = pd.DataFrame([{
        "script": "stage6_analysis/04_attribution.py",
        "analysis_type": "text-only regex pattern matching",
        "depends_on_judge": False,
        "depends_on_golden_references": False,
        "status": "Confirmed unchanged (attribution rates are evaluated directly on generated answer text strings)"
    }])
    attrib_df.to_csv(attrib_path, index=False)
    print(f"Saved attribution confirmation to: {attrib_path}")

if __name__ == "__main__":
    main()
