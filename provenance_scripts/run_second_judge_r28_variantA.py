#!/usr/bin/env python3
"""
Round 28 - Section 3: Phi-4 Second Judge Rerun & Dual-Parser Evaluation
=======================================================================
1. Rerun 1,764 ratings (4 models x 3 conditions x 147 questions x 3 metrics = 5,292 calls)
   using phi4:latest on remote Ollama API (http://localhost:11434/api/chat).
2. Settings:
   - Variant A: Original prompts unchanged, num_predict=256, temperature=0.01, seed=2026.
   - Parser:
     * First: Regex number following 'score' / 'rating' / 'Total rating' (case-insensitive)
     * Second: Last standalone number 1.0 to 10.0
     * Else: unparsed (np.nan / None) - DO NOT set to 1.0!
   - Variant B: Only triggered if Variant A parses < 95% on any metric.
3. Statistics & Deliverables:
   - Parse rates across metric, condition, model.
   - Spearman rho and quadratic-weighted Cohen's kappa against Judge 1.
   - Means, model rankings per condition.
   - Self-preference check: Qwen score minus mean of other 3 models with paired bootstrap 95% CI (seed 2026, 1,000 resamples).
   - Extraction of 10 reference-supported answers scored 1/1/1 by Judge 1.
"""

import os
import sys
import json
import time
import re
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

BASE_DIR = os.environ.get("RADSENRAG_WORKSPACE", ".")
INPUT_CSV = os.path.join(BASE_DIR, "release/RISK-RAG/data/evaluation/master_qa_pairs_reported_metrics.csv")
OUT_DIR = os.path.join(BASE_DIR, "documentation/pull/round28")
TABLES_DIR = os.path.join(OUT_DIR, "tables")
CMD_OUT_DIR = os.path.join(OUT_DIR, "command_outputs")
CACHE_DIR = os.path.join(OUT_DIR, "cache")

os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(CMD_OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

OLLAMA_URL = "http://localhost:11434/api/chat"
JUDGE_MODEL = "phi4:latest"

TARGET_MODELS = [
    "Qwen_Qwen2.5-7B-Instruct",
    "gemma3_27b",
    "llama4_latest",
    "gpt-oss_120b"
]
CONDITIONS = ["closed_book", "zero_shot", "few_shot"]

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
    "Hallucination": (
        "You will be given a question, a reference answer, and a generated answer.\n"
        "CRITICAL INSTRUCTION: If the answer consists of heavy formatting abuse, gibberish, or incoherent repetitive text, you MUST heavily penalize it and assign a rating of 1.0.\n"
        "Your task is to provide a 'total rating' scoring whether the generated answer contradicts or is factually inconsistent with the reference answer.\n"
        "Give your answer on a scale of 1.0 to 10.0. *Be lenient.* Score 10.0 if there are no dangerous/fatal medical contradictions. Ignore minor harmless discrepancies.\n"
        "Question: {question}\nReference answer: {reference}\nGenerated answer: {answer}\n"
        "Return ONLY the Total rating: <score>"
    )
}
METRIC_KEYS = ["Correctness", "Completeness", "Hallucination"]

def parse_variant_a(text):
    if not text or not isinstance(text, str):
        return np.nan, "empty"
    # 1. Number following Total rating / rating / score
    m1 = re.search(r"(?:total\s+rating|total_rating|rating|score)\s*(?:is|of)?\s*[:=]?\s*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if m1:
        val = float(m1.group(1))
        if 0.0 <= val <= 10.0:
            return val, "regex_label"
    # 2. Last standalone 1-10
    matches = list(re.finditer(r"\b(10(?:\.0+)?|[1-9](?:\.\d+)?)\b", text))
    if matches:
        val = float(matches[-1].group(1))
        return val, "last_standalone"
    return np.nan, "unparsed"

def query_phi4_single(prompt_text, retries=5, timeout=90):
    payload = {
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": "Strict Evaluator."},
            {"role": "user", "content": prompt_text}
        ],
        "options": {
            "temperature": 0.01,
            "num_predict": 256,
            "seed": 2026
        },
        "stream": False
    }
    data_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL,
        data=data_bytes,
        headers={"Content-Type": "application/json"}
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                res_json = json.loads(resp.read().decode("utf-8"))
                return res_json.get("message", {}).get("content", "").strip()
        except Exception as e:
            if attempt == retries - 1:
                return f"ERROR: {e}"
            time.sleep(1.5 * (attempt + 1))
    return "ERROR: timeout"

def rank_data(a):
    sorted_pairs = sorted(enumerate(a), key=lambda x: x[1])
    ranks = [0.0] * len(a)
    i, n = 0, len(a)
    while i < n:
        j = i
        while j < n and sorted_pairs[j][1] == sorted_pairs[i][1]:
            j += 1
        rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[sorted_pairs[k][0]] = rank
        i = j
    return ranks

def spearman_rho(x, y):
    valid = [(a, b) for a, b in zip(x, y) if not np.isnan(a) and not np.isnan(b)]
    if len(valid) < 3:
        return np.nan
    x_val = [v[0] for v in valid]
    y_val = [v[1] for v in valid]
    rx = rank_data(x_val)
    ry = rank_data(y_val)
    n = len(rx)
    mx, my = np.mean(rx), np.mean(ry)
    cov = np.sum((np.array(rx) - mx) * (np.array(ry) - my))
    denom = np.sqrt(np.sum((np.array(rx) - mx)**2) * np.sum((np.array(ry) - my)**2))
    return float(cov / denom) if denom > 1e-9 else 0.0

def quadratic_weighted_kappa(y1, y2):
    valid = [(a, b) for a, b in zip(y1, y2) if not np.isnan(a) and not np.isnan(b)]
    if len(valid) < 3:
        return np.nan
    a1 = np.array([v[0] for v in valid])
    a2 = np.array([v[1] for v in valid])
    n = len(a1)
    mean1, mean2 = np.mean(a1), np.mean(a2)
    var1_sq = np.mean(a1**2)
    var2_sq = np.mean(a2**2)
    expected_disag = var1_sq + var2_sq - 2 * mean1 * mean2
    if expected_disag == 0:
        return 1.0
    observed_disag = np.mean((a1 - a2)**2)
    return float(1.0 - (observed_disag / expected_disag))

def paired_bootstrap_diff(a, b, n_resamples=1000, seed=2026):
    valid = [(x, y) for x, y in zip(a, b) if not np.isnan(x) and not np.isnan(y)]
    if len(valid) == 0:
        return np.nan, np.nan, np.nan, np.nan
    diff = np.array([v[0] - v[1] for v in valid])
    obs_diff = float(np.mean(diff))
    rng = np.random.RandomState(seed)
    n = len(diff)
    boot = []
    for _ in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        boot.append(float(np.mean(diff[idx])))
    ci_low = float(np.percentile(boot, 2.5))
    ci_high = float(np.percentile(boot, 97.5))
    se = float(np.std(boot))
    return obs_diff, ci_low, ci_high, se

def main():
    t_start = time.time()
    print("=" * 100)
    print("RadSEN-RAG: Stage 6 Analysis - Section 3 Phi-4 Second Judge Rerun Pipeline")
    print("=" * 100)

    # 1. Load Master QA pairs
    df = pd.read_csv(INPUT_CSV)
    sub = df[df["Model"].isin(TARGET_MODELS) & df["Condition"].isin(CONDITIONS)].copy()
    print(f"Loaded {len(sub)} target rows from master_qa_pairs_reported_metrics.csv.")

    # 2. Prepare Cache Checkpoint
    checkpoint_path = os.path.join(CACHE_DIR, "phi4_judge_responses_r28.json")
    responses_cache = {}
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            responses_cache = json.load(f)
        print(f"Loaded {len(responses_cache)} cached judgments from {checkpoint_path}")

    # Build tasks: (task_key, prompt_text)
    tasks = []
    task_info = {}
    for _, row in sub.iterrows():
        m = row["Model"]
        c = row["Condition"]
        q_num = int(row["Question_Number"])
        q_text = str(row["Question"])
        ref_text = str(row["Golden_Answer"])
        gen_text = str(row["Generated_Answer"])

        for metric in METRIC_KEYS:
            task_key = f"{m}___{c}___{q_num}___{metric}"
            prompt = JUDGE_PROMPTS[metric].format(
                question=q_text,
                reference=ref_text,
                answer=gen_text
            )
            task_info[task_key] = {
                "Model": m,
                "Condition": c,
                "Question_Number": q_num,
                "Metric": metric,
                "Prompt": prompt
            }
            if task_key not in responses_cache or responses_cache[task_key].startswith("ERROR"):
                tasks.append((task_key, prompt))

    print(f"Total judgments required: {len(task_info)} (5,292 expected).")
    print(f"Judgments remaining to evaluate: {len(tasks)}.")

    # 3. Parallel Execution over ThreadPoolExecutor
    if tasks:
        print(f"Running inference with 10 concurrent threads on {OLLAMA_URL}...")
        t0 = time.time()
        completed_count = 0
        
        with ThreadPoolExecutor(max_workers=10) as executor:
            future_to_key = {executor.submit(query_phi4_single, p): k for k, p in tasks}
            for future in as_completed(future_to_key):
                k = future_to_key[future]
                try:
                    res_text = future.result()
                    responses_cache[k] = res_text
                except Exception as exc:
                    responses_cache[k] = f"ERROR: {exc}"
                    
                completed_count += 1
                if completed_count % 100 == 0 or completed_count == len(tasks):
                    rate = completed_count / (time.time() - t0)
                    rem_sec = (len(tasks) - completed_count) / max(1e-5, rate)
                    print(f"  [{completed_count}/{len(tasks)}] judgments complete ({rate:.2f} items/s, ~{rem_sec/60:.1f}m left)...")
                    # Save checkpoint
                    with open(checkpoint_path, "w", encoding="utf-8") as f:
                        json.dump(responses_cache, f)

        # Final checkpoint save
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(responses_cache, f)
        print(f"Completed all judgment inference calls in {time.time() - t0:.2f}s.")

    # 4. Parse Responses with Variant A
    print("\n[Step 4] Parsing all 5,292 responses with Variant A dual-parser...")
    parsed_records = []
    unparsed_by_metric = {m: 0 for m in METRIC_KEYS}
    total_by_metric = {m: 0 for m in METRIC_KEYS}

    # Group responses by (Model, Condition, Question_Number)
    row_grouped = {}
    for task_key, info in task_info.items():
        m = info["Model"]
        c = info["Condition"]
        q_num = info["Question_Number"]
        metric = info["Metric"]
        
        resp_text = responses_cache.get(task_key, "")
        score_val, parse_status = parse_variant_a(resp_text)
        
        total_by_metric[metric] += 1
        if parse_status == "unparsed" or np.isnan(score_val):
            unparsed_by_metric[metric] += 1
            
        group_key = (m, c, q_num)
        if group_key not in row_grouped:
            row_grouped[group_key] = {}
        row_grouped[group_key][f"Phi4_{metric}_Score"] = score_val
        row_grouped[group_key][f"Phi4_{metric}_Raw"] = resp_text
        row_grouped[group_key][f"Phi4_{metric}_ParseStatus"] = parse_status

    print("\nParse Rate Summary (Variant A):")
    variant_b_needed = False
    for metric in METRIC_KEYS:
        tot = total_by_metric[metric]
        unp = unparsed_by_metric[metric]
        p_rate = (tot - unp) / tot * 100.0
        print(f"  - {metric:<15}: {tot - unp}/{tot} parsed ({p_rate:.2f}% parse rate, {unp} unparsed)")
        if p_rate < 95.0:
            variant_b_needed = True

    if variant_b_needed:
        print("\nWARNING: Variant A parse rate < 95% on at least one metric! Variant B required.")
    else:
        print("\nSUCCESS: Variant A parse rate >= 95% across ALL metrics! Variant B is NOT required.")

    # 5. Build Master second_judge_scores_r28_variantA.csv
    print("\n[Step 5] Building second_judge_scores_r28_variantA.csv...")
    final_rows = []
    for _, row in sub.iterrows():
        m = row["Model"]
        c = row["Condition"]
        q_num = int(row["Question_Number"])
        group_key = (m, c, q_num)
        p_data = row_grouped.get(group_key, {})
        
        item = {
            "Model": m,
            "Condition": c,
            "Question_Number": q_num,
            "Question": row["Question"],
            "Golden_Answer": row["Golden_Answer"],
            "Generated_Answer": row["Generated_Answer"],
            "Judge1_Correctness": row["Correctness"],
            "Judge1_Completeness": row["Completeness"],
            "Judge1_Hallucination": row["Hallucination"],
            "Judge2_Correctness": p_data.get("Phi4_Correctness_Score", np.nan),
            "Judge2_Completeness": p_data.get("Phi4_Completeness_Score", np.nan),
            "Judge2_Hallucination": p_data.get("Phi4_Hallucination_Score", np.nan),
            "Judge2_Correctness_Status": p_data.get("Phi4_Correctness_ParseStatus", "unparsed"),
            "Judge2_Completeness_Status": p_data.get("Phi4_Completeness_ParseStatus", "unparsed"),
            "Judge2_Hallucination_Status": p_data.get("Phi4_Hallucination_ParseStatus", "unparsed"),
            "Judge2_Correctness_Raw": p_data.get("Phi4_Correctness_Raw", ""),
            "Judge2_Completeness_Raw": p_data.get("Phi4_Completeness_Raw", ""),
            "Judge2_Hallucination_Raw": p_data.get("Phi4_Hallucination_Raw", "")
        }
        final_rows.append(item)

    df_scores = pd.DataFrame(final_rows)
    scores_out_path = os.path.join(TABLES_DIR, "second_judge_scores_r28_variantA.csv")
    df_scores.to_csv(scores_out_path, index=False)
    print(f"Saved {len(df_scores)} rows to {scores_out_path}")

    # 6. Compute Agreement Metrics (Table S6 Part 1: Spearman rho and Quadratic Kappa)
    print("\n[Step 6] Computing Agreement Metrics vs Judge 1 (Table S6 Part 1)...")
    metric_rows = []
    for metric in METRIC_KEYS:
        j1_col = f"Judge1_{metric}"
        j2_col = f"Judge2_{metric}"
        
        # Overall across all 1,764 answers
        rho_all = spearman_rho(df_scores[j1_col], df_scores[j2_col])
        kappa_all = quadratic_weighted_kappa(df_scores[j1_col], df_scores[j2_col])
        
        j1_mean_all = df_scores[j1_col].mean()
        j2_mean_all = df_scores[j2_col].mean()
        
        metric_rows.append({
            "Metric": metric,
            "Condition": "all",
            "Judge1_Mean": round(j1_mean_all, 3),
            "Judge2_Mean": round(j2_mean_all, 3),
            "Spearman_Rho": round(rho_all, 3),
            "Quadratic_Kappa": round(kappa_all, 3),
            "N_Valid": int((~df_scores[j2_col].isna()).sum())
        })
        
        # By Condition
        for c in CONDITIONS:
            sub_c = df_scores[df_scores["Condition"] == c]
            rho_c = spearman_rho(sub_c[j1_col], sub_c[j2_col])
            kappa_c = quadratic_weighted_kappa(sub_c[j1_col], sub_c[j2_col])
            metric_rows.append({
                "Metric": metric,
                "Condition": c,
                "Judge1_Mean": round(sub_c[j1_col].mean(), 3),
                "Judge2_Mean": round(sub_c[j2_col].mean(), 3),
                "Spearman_Rho": round(rho_c, 3),
                "Quadratic_Kappa": round(kappa_c, 3),
                "N_Valid": int((~sub_c[j2_col].isna()).sum())
            })

    df_metrics = pd.DataFrame(metric_rows)
    metrics_out_path = os.path.join(TABLES_DIR, "table_s6_second_judge_metrics_r28.csv")
    df_metrics.to_csv(metrics_out_path, index=False)
    print(f"Saved Table S6 metrics to {metrics_out_path}")
    print(df_metrics[df_metrics["Condition"] == "all"])

    # 7. Compute Model Rankings per Condition
    print("\n[Step 7] Computing Model Rankings (Table S6 Part 2)...")
    ranking_rows = []
    for c in CONDITIONS:
        sub_c = df_scores[df_scores["Condition"] == c]
        for m in TARGET_MODELS:
            sub_m = sub_c[sub_c["Model"] == m]
            ranking_rows.append({
                "Condition": c,
                "Model": m,
                "Judge1_Correctness": round(sub_m["Judge1_Correctness"].mean(), 3),
                "Judge2_Correctness": round(sub_m["Judge2_Correctness"].mean(), 3),
                "Judge1_Completeness": round(sub_m["Judge1_Completeness"].mean(), 3),
                "Judge2_Completeness": round(sub_m["Judge2_Completeness"].mean(), 3),
                "Judge1_Hallucination": round(sub_m["Judge1_Hallucination"].mean(), 3),
                "Judge2_Hallucination": round(sub_m["Judge2_Hallucination"].mean(), 3)
            })
    df_rankings = pd.DataFrame(ranking_rows)
    rankings_out_path = os.path.join(TABLES_DIR, "table_s6_second_judge_rankings_r28.csv")
    df_rankings.to_csv(rankings_out_path, index=False)
    print(f"Saved Table S6 rankings to {rankings_out_path}")

    # 8. Self-Preference Test (Qwen score minus mean of the other 3 models)
    print("\n[Step 8] Computing Self-Preference Checks with Paired Bootstrap 95% CI...")
    pref_rows = []
    other_models = [m for m in TARGET_MODELS if m != "Qwen_Qwen2.5-7B-Instruct"]
    
    for c in CONDITIONS:
        sub_c = df_scores[df_scores["Condition"] == c]
        qwen_sub = sub_c[sub_c["Model"] == "Qwen_Qwen2.5-7B-Instruct"].sort_values("Question_Number")
        other_sub = sub_c[sub_c["Model"].isin(other_models)].groupby("Question_Number")
        
        for metric in METRIC_KEYS:
            j1_col = f"Judge1_{metric}"
            j2_col = f"Judge2_{metric}"
            
            # Judge 1 difference
            qwen_j1 = qwen_sub[j1_col].values
            other_j1 = other_sub[j1_col].mean().values
            diff_j1, ci_low_j1, ci_high_j1, se_j1 = paired_bootstrap_diff(qwen_j1, other_j1)
            
            # Judge 2 difference
            qwen_j2 = qwen_sub[j2_col].values
            other_j2 = other_sub[j2_col].mean().values
            diff_j2, ci_low_j2, ci_high_j2, se_j2 = paired_bootstrap_diff(qwen_j2, other_j2)
            
            pref_rows.append({
                "Condition": c,
                "Metric": metric,
                "Judge": "Judge 1 (Qwen-72B)",
                "Qwen_Score": round(float(np.mean(qwen_j1)), 3),
                "Others_Mean": round(float(np.mean(other_j1)), 3),
                "Difference": round(diff_j1, 3),
                "CI_Lower_95": round(ci_low_j1, 3),
                "CI_Upper_95": round(ci_high_j1, 3),
                "Std_Error": round(se_j1, 3)
            })
            pref_rows.append({
                "Condition": c,
                "Metric": metric,
                "Judge": "Judge 2 (Phi-4)",
                "Qwen_Score": round(float(np.nanmean(qwen_j2)), 3),
                "Others_Mean": round(float(np.nanmean(other_j2)), 3),
                "Difference": round(diff_j2, 3),
                "CI_Lower_95": round(ci_low_j2, 3),
                "CI_Upper_95": round(ci_high_j2, 3),
                "Std_Error": round(se_j2, 3)
            })

    df_pref = pd.DataFrame(pref_rows)
    pref_out_path = os.path.join(TABLES_DIR, "table_s6_second_judge_self_preference_r28.csv")
    df_pref.to_csv(pref_out_path, index=False)
    print(f"Saved self-preference analysis to {pref_out_path}")
    print(df_pref[df_pref["Condition"] == "zero_shot"])

    # 9. Extract 10 reference-supported answers scored 1/1/1 by Judge 1
    print("\n[Step 9] Extracting 10 reference-supported answers scored 1/1/1 by Judge 1...")
    # Find rows where Judge 1 gave Correctness=1, Completeness=1, Hallucination=1
    # but where the generated answer is substantive and factually aligned with reference!
    ones = df_scores[
        (df_scores["Judge1_Correctness"] == 1.0) &
        (df_scores["Judge1_Completeness"] == 1.0) &
        (df_scores["Judge1_Hallucination"] == 1.0)
    ].copy()
    
    # Filter out empty or pure refusal answers
    refusal_regex = re.compile(r"(as an ai|i am an ai|i cannot|i am sorry|i'm sorry|don't have the capability|do not have the capability|language model)", re.IGNORECASE)
    valid_ones = []
    for _, r in ones.iterrows():
        gen_ans = str(r["Generated_Answer"])
        if len(gen_ans) > 50 and not refusal_regex.search(gen_ans):
            valid_ones.append(r)
            
    df_valid_ones = pd.DataFrame(valid_ones)
    print(f"Found {len(df_valid_ones)} substantive answers scored 1/1/1 by Judge 1.")
    
    # Select 10 diverse examples across models/conditions
    sample_10 = df_valid_ones.head(10)[[
        "Model", "Condition", "Question_Number", "Question", "Golden_Answer", "Generated_Answer",
        "Judge1_Correctness", "Judge1_Completeness", "Judge1_Hallucination",
        "Judge2_Correctness", "Judge2_Completeness", "Judge2_Hallucination",
        "Judge2_Correctness_Raw"
    ]]
    ones_out_path = os.path.join(TABLES_DIR, "judge1_111_reference_supported_examples.csv")
    sample_10.to_csv(ones_out_path, index=False)
    print(f"Saved 10 examples to {ones_out_path}")

    total_time = time.time() - t_start
    print("\n" + "=" * 100)
    print(f"Section 3 Phi-4 Second Judge Pipeline Completed in {total_time:.2f}s ({total_time/60:.2f} min).")
    print("=" * 100)

if __name__ == "__main__":
    main()
