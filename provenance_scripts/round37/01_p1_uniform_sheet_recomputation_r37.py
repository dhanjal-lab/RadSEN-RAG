#!/usr/bin/env python3
"""
Round 37: Script 01 - Uniform Sheet Recomputations (FP4 vs NF4 Side-by-Side) & Checkpoint Partitioning
RadSEN-RAG Project - Part 1 Deliverable

Takes judge_all_6615_fp4_greedy.csv, judge_all_6615_rawtext.csv (Round 33 NF4),
and nlp_metrics_all_6615_ruleR.csv:
1. Partitions judge_all_6615_fp4_greedy.csv into per-set checkpoints and 3 ordered groups:
   - Closed-book sets first (15 sets)
   - Regenerated sets second (10 sets)
   - Original RAG sets third (20 sets)
2. Computes per-set means for 45 sets (Reported, Round 33 NF4, Round 37 FP4 side-by-side).
3. Computes overall min-max composite ranking (15 models) for few-shot and zero-shot
   with side-by-side comparison of Reported, NF4, and FP4.
4. Computes paired bootstrap CIs (seed 2026, 1,000 resamples on Question_Number) for:
   - Qwen2.5-7B minus Gemma3-27B
   - Qwen2.5-7B minus Llama4
   side-by-side for Reported, NF4, and FP4.
5. Computes closed-book vs retrieval comparison (models where CB >= both, models where FS > ZS,
   and mean change FS - ZS) side-by-side for Reported, NF4, and FP4.
6. Saves all comparison CSVs into documentation/pull/round37/tables/.
"""

import os
import sys
import numpy as np
import pandas as pd

OUT_DIR = "documentation/pull/round37/tables"
os.makedirs(OUT_DIR, exist_ok=True)
CHECKPOINTS_DIR = os.path.join(OUT_DIR, "checkpoints")
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

JUDGE_FP4_CANDIDATES = [
    os.path.join(OUT_DIR, "judge_all_6615_fp4_greedy.csv"),
    "documentation/pull/round36/tables/judge_all_6615_fp4_greedy.csv",
    "<WORKSPACE>"
]
JUDGE_FP4_CSV = next((p for p in JUDGE_FP4_CANDIDATES if os.path.exists(p)), None)

JUDGE_NF4_CANDIDATES = [
    os.path.join(OUT_DIR, "judge_all_6615_rawtext.csv"),
    "documentation/pull/round36/tables/judge_all_6615_rawtext.csv",
    "documentation/pull/round33/tables/judge_all_6615_rawtext.csv",
    "<WORKSPACE>"
]
JUDGE_NF4_CSV = next((p for p in JUDGE_NF4_CANDIDATES if os.path.exists(p)), None)

NLP_CANDIDATES = [
    os.path.join(OUT_DIR, "nlp_metrics_all_6615_ruleR.csv"),
    "documentation/pull/round36/tables/nlp_metrics_all_6615_ruleR.csv",
    "documentation/pull/round30/tables/nlp_metrics_all_6615_ruleR.csv",
    "<WORKSPACE>"
]
NLP_CSV = next((p for p in NLP_CANDIDATES if os.path.exists(p)), None)

MASTER_CANDIDATES = [
    "data/evaluation/extras/master_qa_pairs_all_10_metrics.csv",
    "documentation/RISK-RAG/data/evaluation/extras/master_qa_pairs_all_10_metrics.csv",
    "release/RISK-RAG/data/evaluation/extras/master_qa_pairs_all_10_metrics.csv",
    "<WORKSPACE>"
]
MASTER_CSV = next((p for p in MASTER_CANDIDATES if os.path.exists(p)), None)

REGEN_MODELS = [
    "ContactDoctor_Bio-Medical-Llama-3-8B",
    "deepseek-ai_deepseek-llm-7b-chat",
    "microsoft_BioGPT-Large",
    "microsoft_BioGPT-Large-PubMedQA",
    "stanford-crfm_BioMedLM"
]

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
    print("ROUND 37: UNIFORM SHEET RECOMPUTATIONS (FP4 vs NF4 SIDE-BY-SIDE)")
    print("=" * 80)

    print(f"Loading FP4 judge sheet: {JUDGE_FP4_CSV}")
    fp4_df = pd.read_csv(JUDGE_FP4_CSV)
    print(f"Loaded {len(fp4_df)} rows.")

    # 1. Partition into per-set checkpoints and groups in order:
    # Closed-book sets first, then 10 regenerated sets, then 20 original sets
    print("\n1. Partitioning into checkpoints and ordered partial CSVs...")
    
    # Identify groups by model and condition
    cb_mask = fp4_df["Condition"] == "closed_book"
    regen_mask = (fp4_df["Condition"] != "closed_book") & (fp4_df["Model"].isin(REGEN_MODELS))
    orig_mask = (fp4_df["Condition"] != "closed_book") & (~fp4_df["Model"].isin(REGEN_MODELS))

    df_cb = fp4_df[cb_mask].copy()
    df_regen = fp4_df[regen_mask].copy()
    df_orig = fp4_df[orig_mask].copy()

    print(f"Closed-book rows: {len(df_cb)} (15 sets)")
    print(f"Regenerated RAG rows: {len(df_regen)} (10 sets)")
    print(f"Original RAG rows: {len(df_orig)} (20 sets)")

    df_cb.to_csv(os.path.join(OUT_DIR, "judge_checkpoint_closed_book_15sets.csv"), index=False)
    df_regen.to_csv(os.path.join(OUT_DIR, "judge_checkpoint_regenerated_10sets.csv"), index=False)
    df_orig.to_csv(os.path.join(OUT_DIR, "judge_checkpoint_original_rag_20sets.csv"), index=False)

    # Per-set checkpoints
    set_idx = 1
    # Order: closed-book first, then regenerated, then original
    ordered_groups = [("closed_book", df_cb), ("regenerated", df_regen), ("original", df_orig)]
    for grp_name, grp_df in ordered_groups:
        for (m, c), sub in grp_df.groupby(["Model", "Condition"], sort=False):
            safe_name = f"{set_idx:02d}_{grp_name}_{m}_{c}.csv".replace("/", "_")
            sub.to_csv(os.path.join(CHECKPOINTS_DIR, safe_name), index=False)
            set_idx += 1
    print(f"Saved {set_idx - 1} per-set checkpoint CSVs to: {CHECKPOINTS_DIR}")

    # Copy full FP4 greedy sheet to Round 37 if not identical
    dest_fp4 = os.path.join(OUT_DIR, "judge_all_6615_fp4_greedy.csv")
    if os.path.abspath(JUDGE_FP4_CSV) != os.path.abspath(dest_fp4):
        fp4_df.to_csv(dest_fp4, index=False)

    print(f"Loading NF4 judge sheet: {JUDGE_NF4_CSV}")
    nf4_df = pd.read_csv(JUDGE_NF4_CSV)

    print(f"Loading rule R NLP sheet: {NLP_CSV}")
    nlp_df = pd.read_csv(NLP_CSV)

    print(f"Loading master reported sheet: {MASTER_CSV}")
    master_df = pd.read_csv(MASTER_CSV)

    cond_map = {
        "Baseline": "closed_book", "Fewshot": "few_shot", "Zeroshot": "zero_shot",
        "closed_book": "closed_book", "few_shot": "few_shot", "zero_shot": "zero_shot"
    }
    master_df["Condition"] = master_df["Shot_Type"].map(cond_map)
    master_df["Question_Number"] = master_df.groupby(["Model", "Condition"]).cumcount() + 1

    # Build FP4 master sheet
    df_fp4 = pd.merge(
        fp4_df[["Model", "Condition", "Question_Number", "source", "Correctness", "Completeness", "Alignment", "Hallucination"]],
        nlp_df[["Model", "Condition", "Question_Number", "BERT_Score", "ROUGE_L", "BLEU", "METEOR"]],
        on=["Model", "Condition", "Question_Number"]
    )
    df_fp4 = pd.merge(
        df_fp4,
        master_df[["Model", "Condition", "Question_Number", "Correctness", "Completeness", "Alignment", "Hallucination", "BERT_Score", "ROUGE_L", "BLEU", "METEOR"]],
        on=["Model", "Condition", "Question_Number"],
        suffixes=("", "_reported")
    )

    # Build NF4 master sheet
    df_nf4 = pd.merge(
        nf4_df[["Model", "Condition", "Question_Number", "source", "Correctness", "Completeness", "Alignment", "Hallucination"]],
        nlp_df[["Model", "Condition", "Question_Number", "BERT_Score", "ROUGE_L", "BLEU", "METEOR"]],
        on=["Model", "Condition", "Question_Number"]
    )
    df_nf4 = pd.merge(
        df_nf4,
        master_df[["Model", "Condition", "Question_Number", "Correctness", "Completeness", "Alignment", "Hallucination", "BERT_Score", "ROUGE_L", "BLEU", "METEOR"]],
        on=["Model", "Condition", "Question_Number"],
        suffixes=("", "_reported")
    )

    # Save Unified FP4 6615 Sheet
    df_fp4.to_csv(os.path.join(OUT_DIR, "master_qa_pairs_uniform_fp4_6615.csv"), index=False)

    # 2. Per-set means (45 sets) side-by-side
    print("\n2. Computing per-set means for 45 sets (Reported vs NF4 vs FP4)...")
    set_records = []
    judge_metrics = ["Correctness", "Completeness", "Alignment", "Hallucination"]
    nlp_metrics = ["BERT_Score", "ROUGE_L", "BLEU", "METEOR"]
    all_metrics = judge_metrics + nlp_metrics

    for (m, c), sub_fp4 in df_fp4.groupby(["Model", "Condition"], sort=False):
        sub_nf4 = df_nf4[(df_nf4["Model"] == m) & (df_nf4["Condition"] == c)]
        src = sub_fp4["source"].iloc[0]
        rec = {"Model": m, "Condition": c, "source": src}

        for met in all_metrics:
            r_mean = sub_fp4[f"{met}_reported"].mean()
            nf4_mean = sub_nf4[met].mean()
            fp4_mean = sub_fp4[met].mean()

            rec[f"{met}_reported"] = round(r_mean, 4)
            rec[f"{met}_nf4"] = round(nf4_mean, 4)
            rec[f"{met}_fp4"] = round(fp4_mean, 4)
            rec[f"{met}_diff_fp4_minus_rep"] = round(fp4_mean - r_mean, 4)
            rec[f"{met}_diff_fp4_minus_nf4"] = round(fp4_mean - nf4_mean, 4)

        set_records.append(rec)

    per_set_df = pd.DataFrame(set_records)
    per_set_out = os.path.join(OUT_DIR, "per_set_means_side_by_side_45sets.csv")
    per_set_df.to_csv(per_set_out, index=False)
    print(f"Saved side-by-side per-set means to: {per_set_out}")

    # 3. Composite Rankings (Reported vs NF4 vs FP4)
    print("\n3. Computing Composite Rankings (Reported vs NF4 vs FP4)...")
    combined_rankings = []
    for cond in ["few_shot", "zero_shot"]:
        sub_fp4_c = df_fp4[df_fp4["Condition"] == cond]
        sub_nf4_c = df_nf4[df_nf4["Condition"] == cond]

        # Reported composite
        sub_rep_c = sub_fp4_c.copy()
        for met in CORE_METRICS:
            sub_rep_c[met] = sub_rep_c[f"{met}_reported"]
        comp_rep, _ = compute_composite(sub_rep_c)

        # NF4 composite
        comp_nf4, _ = compute_composite(sub_nf4_c)

        # FP4 composite
        comp_fp4, _ = compute_composite(sub_fp4_c)

        ranking_df = pd.DataFrame({
            "Condition": cond,
            "Model": comp_fp4.index,
            "FP4_Composite": comp_fp4.values.round(4),
            "NF4_Composite": comp_nf4.loc[comp_fp4.index].values.round(4),
            "Reported_Composite": comp_rep.loc[comp_fp4.index].values.round(4)
        })
        ranking_df = ranking_df.sort_values("FP4_Composite", ascending=False).reset_index(drop=True)
        ranking_df["FP4_Rank"] = range(1, len(ranking_df) + 1)
        ranking_df["NF4_Rank"] = ranking_df["NF4_Composite"].rank(ascending=False, method="min").astype(int)
        ranking_df["Reported_Rank"] = ranking_df["Reported_Composite"].rank(ascending=False, method="min").astype(int)

        out_rank = os.path.join(OUT_DIR, f"composite_ranking_{cond}_side_by_side.csv")
        ranking_df.to_csv(out_rank, index=False)
        print(f"\nComposite Rankings for {cond}:")
        print(ranking_df.to_string(index=False))
        combined_rankings.append(ranking_df)

    all_ranks_df = pd.concat(combined_rankings, ignore_index=True)
    all_ranks_df.to_csv(os.path.join(OUT_DIR, "composite_ranking_all_conditions_side_by_side.csv"), index=False)

    # 4. Bootstrap Comparisons
    print("\n4. Computing Paired Bootstrap Comparisons (Qwen vs Gemma3 & Llama4)...")
    qwen = "Qwen_Qwen2.5-7B-Instruct"
    gemma = "gemma3_27b"
    llama4 = "llama4_latest"

    boot_records = []
    for cond in ["few_shot", "zero_shot"]:
        sub_fp4_c = df_fp4[df_fp4["Condition"] == cond]
        sub_nf4_c = df_nf4[df_nf4["Condition"] == cond]
        sub_rep_c = sub_fp4_c.copy()
        for met in CORE_METRICS:
            sub_rep_c[met] = sub_rep_c[f"{met}_reported"]

        for comp_name, mod_b in [("Qwen2.5-7B minus Gemma3-27B", gemma), ("Qwen2.5-7B minus Llama4", llama4)]:
            # FP4
            fp4_l, fp4_h, fp4_diff, fp4_se = run_bootstrap_ci(sub_fp4_c, qwen, mod_b, n_resamples=1000, seed=2026)
            # NF4
            nf4_l, nf4_h, nf4_diff, nf4_se = run_bootstrap_ci(sub_nf4_c, qwen, mod_b, n_resamples=1000, seed=2026)
            # Reported
            rep_l, rep_h, rep_diff, rep_se = run_bootstrap_ci(sub_rep_c, qwen, mod_b, n_resamples=1000, seed=2026)

            boot_records.append({
                "condition": cond,
                "comparison": comp_name,
                "FP4_diff": round(fp4_diff, 4),
                "FP4_95CI": f"[{fp4_l:.3f}, {fp4_h:.3f}]",
                "FP4_se": round(fp4_se, 4),
                "NF4_diff": round(nf4_diff, 4),
                "NF4_95CI": f"[{nf4_l:.3f}, {nf4_h:.3f}]",
                "NF4_se": round(nf4_se, 4),
                "Reported_diff": round(rep_diff, 4),
                "Reported_95CI": f"[{rep_l:.3f}, {rep_h:.3f}]",
                "Reported_se": round(rep_se, 4)
            })

    boot_df = pd.DataFrame(boot_records)
    boot_out = os.path.join(OUT_DIR, "composite_bootstrap_comparisons_side_by_side.csv")
    boot_df.to_csv(boot_out, index=False)
    print(f"\nSaved Bootstrap Comparisons to: {boot_out}")
    print(boot_df.to_string(index=False))

    # 5. Closed-Book vs Retrieval Correctness Analysis
    print("\n5. Analyzing Closed-book vs Retrieval Correctness (Reported vs NF4 vs FP4)...")
    models = df_fp4["Model"].unique()
    cb_analysis = []

    for m in models:
        # FP4
        sub_fp4_m = df_fp4[df_fp4["Model"] == m]
        cb_fp4 = sub_fp4_m[sub_fp4_m["Condition"] == "closed_book"]["Correctness"].mean()
        fs_fp4 = sub_fp4_m[sub_fp4_m["Condition"] == "few_shot"]["Correctness"].mean()
        zs_fp4 = sub_fp4_m[sub_fp4_m["Condition"] == "zero_shot"]["Correctness"].mean()

        # NF4
        sub_nf4_m = df_nf4[df_nf4["Model"] == m]
        cb_nf4 = sub_nf4_m[sub_nf4_m["Condition"] == "closed_book"]["Correctness"].mean()
        fs_nf4 = sub_nf4_m[sub_nf4_m["Condition"] == "few_shot"]["Correctness"].mean()
        zs_nf4 = sub_nf4_m[sub_nf4_m["Condition"] == "zero_shot"]["Correctness"].mean()

        # Reported
        cb_rep = sub_fp4_m[sub_fp4_m["Condition"] == "closed_book"]["Correctness_reported"].mean()
        fs_rep = sub_fp4_m[sub_fp4_m["Condition"] == "few_shot"]["Correctness_reported"].mean()
        zs_rep = sub_fp4_m[sub_fp4_m["Condition"] == "zero_shot"]["Correctness_reported"].mean()

        cb_analysis.append({
            "Model": m,
            "CB_FP4": round(cb_fp4, 4), "FS_FP4": round(fs_fp4, 4), "ZS_FP4": round(zs_fp4, 4),
            "CB_ge_both_FP4": bool(cb_fp4 >= fs_fp4 and cb_fp4 >= zs_fp4),
            "FS_gt_ZS_FP4": bool(fs_fp4 > zs_fp4),
            "FS_minus_ZS_FP4": round(fs_fp4 - zs_fp4, 4),

            "CB_NF4": round(cb_nf4, 4), "FS_NF4": round(fs_nf4, 4), "ZS_NF4": round(zs_nf4, 4),
            "CB_ge_both_NF4": bool(cb_nf4 >= fs_nf4 and cb_nf4 >= zs_nf4),
            "FS_gt_ZS_NF4": bool(fs_nf4 > zs_nf4),
            "FS_minus_ZS_NF4": round(fs_nf4 - zs_nf4, 4),

            "CB_Reported": round(cb_rep, 4), "FS_Reported": round(fs_rep, 4), "ZS_Reported": round(zs_rep, 4),
            "CB_ge_both_Reported": bool(cb_rep >= fs_rep and cb_rep >= zs_rep),
            "FS_gt_ZS_Reported": bool(fs_rep > zs_rep),
            "FS_minus_ZS_Reported": round(fs_rep - zs_rep, 4)
        })

    cba_df = pd.DataFrame(cb_analysis)
    cba_out = os.path.join(OUT_DIR, "closed_book_vs_retrieval_side_by_side.csv")
    cba_df.to_csv(cba_out, index=False)
    print(f"Saved Closed-book vs Retrieval analysis to: {cba_out}")

    # Summary table
    summary_counts = pd.DataFrame([
        {
            "metric": "models_closed_book_ge_both_retrieval",
            "reported_value": int(cba_df["CB_ge_both_Reported"].sum()),
            "nf4_round33_value": int(cba_df["CB_ge_both_NF4"].sum()),
            "fp4_round37_value": int(cba_df["CB_ge_both_FP4"].sum()),
            "paper_stated": 10
        },
        {
            "metric": "models_few_shot_gt_zero_shot",
            "reported_value": int(cba_df["FS_gt_ZS_Reported"].sum()),
            "nf4_round33_value": int(cba_df["FS_gt_ZS_NF4"].sum()),
            "fp4_round37_value": int(cba_df["FS_gt_ZS_FP4"].sum()),
            "paper_stated": 4
        },
        {
            "metric": "mean_change_few_shot_minus_zero_shot",
            "reported_value": round(float(cba_df["FS_minus_ZS_Reported"].mean()), 4),
            "nf4_round33_value": round(float(cba_df["FS_minus_ZS_NF4"].mean()), 4),
            "fp4_round37_value": round(float(cba_df["FS_minus_ZS_FP4"].mean()), 4),
            "paper_stated": -0.22
        }
    ])
    sc_out = os.path.join(OUT_DIR, "closed_book_retrieval_counts_side_by_side.csv")
    summary_counts.to_csv(sc_out, index=False)
    print(f"\nSaved Closed-book counts summary to: {sc_out}")
    print(summary_counts.to_string(index=False))

    print("\n>>> Section 1 Uniform FP4 Sheet & Checkpoint Finalization Complete.")

if __name__ == "__main__":
    main()
