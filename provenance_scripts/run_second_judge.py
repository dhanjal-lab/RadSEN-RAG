#!/usr/bin/env python3
"""
RadSEN-RAG: Stage 6 Analysis - Round 19 Second Judge Evaluation
=============================================================
Implementation of Section 2 of documentation/server_doubts19.md:
1. Model: phi4:latest (Microsoft Phi-4, 14.7B, Q4_K_M) via local Ollama API.
2. Dataset: release/RISK-RAG/data/evaluation/master_qa_pairs_reported_metrics.csv
3. Models: Qwen_Qwen2.5-7B-Instruct, gemma3_27b, llama4_latest, gpt-oss_120b
4. Conditions: closed_book, zero_shot, few_shot (147 questions each = 1,764 answers)
5. Metrics: Correctness, Completeness, Hallucination (5,292 judgments total)
6. Prompt & Settings: Same prompts as run_evaluation_closedbook_v2.py, temperature=0.01,
   max_new_tokens=20, do_sample=False, ChatML format with system="Strict Evaluator."
7. Computes: Spearman rho, quadratic-weighted Cohen's kappa, mean scores, rankings,
   paired bootstrap 95% CI (seed 2026, 1,000 resamples) for self-preference, and
   unparseable response counts.
"""

import os
import sys
import time
import json
import re
import csv
import argparse
import urllib.request
import urllib.error
import numpy as np
import pandas as pd

# Paths
WORKSPACE_DIR = os.environ.get("RADSENRAG_ROOT", os.getcwd())   # repository / working-directory root
INPUT_CSV = os.path.join(WORKSPACE_DIR, "release/RISK-RAG/data/evaluation/master_qa_pairs_reported_metrics.csv")
OUT_DIR = os.path.join(WORKSPACE_DIR, "documentation/pull/round19")
TABLES_DIR = os.path.join(OUT_DIR, "tables")
SECOND_JUDGE_DIR = os.path.join(OUT_DIR, "second_judge")
CMD_OUT_DIR = os.path.join(OUT_DIR, "command_outputs")

os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(SECOND_JUDGE_DIR, exist_ok=True)
os.makedirs(CMD_OUT_DIR, exist_ok=True)

SCORES_CSV = os.path.join(SECOND_JUDGE_DIR, "second_judge_scores.csv")
METRICS_CSV = os.path.join(TABLES_DIR, "second_judge_metrics.csv")
RANKINGS_CSV = os.path.join(TABLES_DIR, "second_judge_rankings.csv")
SELF_PREF_CSV = os.path.join(TABLES_DIR, "second_judge_self_preference.csv")
LOG_FILE = os.path.join(CMD_OUT_DIR, "second_judge_output.txt")

# Ollama settings
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
JUDGE_MODEL = "phi4:latest"

# Target models and conditions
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


class TeeLogger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.logfile = open(filepath, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.logfile.write(message)
        self.logfile.flush()

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()


def query_ollama_judge(prompt_text, retries=3, timeout=120):
    payload = {
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": "Strict Evaluator."},
            {"role": "user", "content": prompt_text}
        ],
        "options": {
            "temperature": 0.01,
            "num_predict": 20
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
            with urllib.request.urlopen(req, timeout=timeout) as response:
                res_body = response.read().decode("utf-8")
                res_json = json.loads(res_body)
                raw_content = res_json.get("message", {}).get("content", "").strip()
                match = re.search(r"(\d+\.?\d*)", raw_content)
                if match:
                    score = float(match.group(1))
                    # Clamp to [1.0, 10.0] if model gave an out-of-range number
                    score = max(1.0, min(10.0, score))
                    return score, raw_content, True
                else:
                    return 1.0, raw_content, False
        except Exception as e:
            if attempt == retries - 1:
                print(f"[Ollama Error after {retries} retries] {e}")
                return 1.0, f"ERROR: {e}", False
            time.sleep(2)


# Statistics helpers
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
    rx = rank_data(x)
    ry = rank_data(y)
    n = len(x)
    if n == 0:
        return 0.0
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    denom = (sum((a - mx)**2 for a in rx) * sum((b - my)**2 for b in ry))**0.5
    return (cov / denom) if denom != 0 else 0.0


def quadratic_weighted_kappa(y1, y2):
    n = len(y1)
    if n == 0:
        return 0.0
    mean1, mean2 = sum(y1) / n, sum(y2) / n
    var1_sq = sum(x**2 for x in y1) / n
    var2_sq = sum(x**2 for x in y2) / n
    expected_disag = var1_sq + var2_sq - 2 * mean1 * mean2
    if expected_disag == 0:
        return 1.0
    observed_disag = sum((a - b)**2 for a, b in zip(y1, y2)) / n
    return 1.0 - (observed_disag / expected_disag)


def paired_bootstrap_diff(a, b, n_resamples=1000, seed=2026):
    diff = np.array(a) - np.array(b)
    obs_diff = float(np.mean(diff))
    rng = np.random.RandomState(seed)
    n = len(diff)
    boot = []
    for _ in range(n_resamples):
        idx = rng.choice(n, size=n, replace=True)
        boot.append(float(np.mean(diff[idx])))
    ci_low = float(np.percentile(boot, 2.5))
    ci_high = float(np.percentile(boot, 97.5))
    std_err = float(np.std(boot))
    return obs_diff, ci_low, ci_high, std_err


def main():
    parser = argparse.ArgumentParser(description="RadSEN-RAG Round 19 Second Judge")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of answers to judge (for testing)")
    parser.add_argument("--model", type=str, default="phi4:latest", help="Ollama model name")
    args = parser.parse_args()

    global JUDGE_MODEL
    JUDGE_MODEL = args.model

    sys.stdout = TeeLogger(LOG_FILE)

    print("=" * 80)
    print("RadSEN-RAG ROUND 19: SECOND JUDGE EVALUATION")
    print(f"Second Judge Model: {JUDGE_MODEL}")
    print(f"Input Master Sheet: {INPUT_CSV}")
    print(f"Target Models: {TARGET_MODELS}")
    print(f"Conditions: {CONDITIONS}")
    print(f"Metrics: {METRIC_KEYS}")
    print("=" * 80)

    # Load master sheet
    df = pd.read_csv(INPUT_CSV)
    sub_df = df[(df["Model"].isin(TARGET_MODELS)) & (df["Condition"].isin(CONDITIONS))].copy()
    if args.limit:
        sub_df = sub_df.head(args.limit).copy()
    print(f"Filtered subset total answers: {len(sub_df)} (expected 1,764)")
    expected_total_judgments = len(sub_df) * len(METRIC_KEYS)
    print(f"Total judgments to perform: {expected_total_judgments} (expected 5,292)")

    # Resume capability if partially run
    existing_records = {}
    if os.path.exists(SCORES_CSV):
        print(f"Found existing partial scores at {SCORES_CSV}. Loading to resume...")
        try:
            with open(SCORES_CSV, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    key = (r["Model"], r["Condition"], int(r["Question_Number"]))
                    existing_records[key] = r
            print(f"Loaded {len(existing_records)} existing judged rows.")
        except Exception as e:
            print(f"Could not read existing file: {e}")

    out_records = []
    unparseable_counts = {m: 0 for m in METRIC_KEYS}
    total_judgments_made = 0
    start_time = time.time()

    for idx, (_, row) in enumerate(sub_df.iterrows(), 1):
        m_name = row["Model"]
        c_name = row["Condition"]
        q_num = int(row["Question_Number"])
        key = (m_name, c_name, q_num)

        rec = {
            "Model": m_name,
            "Condition": c_name,
            "Question_Number": q_num,
            "Question": row["Question"],
            "Generated_Answer": row["Generated_Answer"],
            "Golden_Answer": row["Golden_Answer"],
            # Judge 1 (Qwen) reported scores
            "Judge1_Correctness": float(row["Correctness"]),
            "Judge1_Completeness": float(row["Completeness"]),
            "Judge1_Hallucination": float(row["Hallucination"]),
        }

        # Check if already computed
        if key in existing_records:
            cached = existing_records[key]
            rec["Judge2_Correctness"] = float(cached["Judge2_Correctness"])
            rec["Judge2_Completeness"] = float(cached["Judge2_Completeness"])
            rec["Judge2_Hallucination"] = float(cached["Judge2_Hallucination"])
            rec["Judge2_Correctness_Raw"] = cached.get("Judge2_Correctness_Raw", "")
            rec["Judge2_Completeness_Raw"] = cached.get("Judge2_Completeness_Raw", "")
            rec["Judge2_Hallucination_Raw"] = cached.get("Judge2_Hallucination_Raw", "")
            rec["Judge2_Correctness_Parsed"] = int(cached.get("Judge2_Correctness_Parsed", 1))
            rec["Judge2_Completeness_Parsed"] = int(cached.get("Judge2_Completeness_Parsed", 1))
            rec["Judge2_Hallucination_Parsed"] = int(cached.get("Judge2_Hallucination_Parsed", 1))
            if rec["Judge2_Correctness_Parsed"] == 0: unparseable_counts["Correctness"] += 1
            if rec["Judge2_Completeness_Parsed"] == 0: unparseable_counts["Completeness"] += 1
            if rec["Judge2_Hallucination_Parsed"] == 0: unparseable_counts["Hallucination"] += 1
            out_records.append(rec)
            continue

        # Evaluate 3 metrics
        for metric_name in METRIC_KEYS:
            prompt_tmpl = JUDGE_PROMPTS[metric_name]
            prompt = prompt_tmpl.format(
                question=row["Question"],
                reference=row["Golden_Answer"],
                answer=row["Generated_Answer"]
            )
            score, raw_content, parsed_ok = query_ollama_judge(prompt)
            rec[f"Judge2_{metric_name}"] = score
            rec[f"Judge2_{metric_name}_Raw"] = raw_content
            rec[f"Judge2_{metric_name}_Parsed"] = 1 if parsed_ok else 0
            if not parsed_ok:
                unparseable_counts[metric_name] += 1
            total_judgments_made += 1

        out_records.append(rec)

        if idx % 50 == 0 or idx == len(sub_df):
            elapsed = time.time() - start_time
            print(f"Progress: [{idx}/{len(sub_df)}] answers evaluated ({idx*3}/{expected_total_judgments} judgments). Elapsed: {elapsed:.1f}s")
            # Save periodic progress
            temp_df = pd.DataFrame(out_records)
            temp_df.to_csv(SCORES_CSV, index=False)

    final_scores_df = pd.DataFrame(out_records)
    final_scores_df.to_csv(SCORES_CSV, index=False)
    print(f"\nAll judgments completed! Saved to {SCORES_CSV} ({len(final_scores_df)} rows).")

    # =========================================================================
    # SECTION 2.3: STATISTICAL REPORTING
    # =========================================================================
    print("\n" + "=" * 80)
    print("SECTION 2.3: STATISTICAL ANALYSIS & INTER-JUDGE RELIABILITY")
    print("=" * 80)

    # 1. Unparseable scores count
    total_unparseable = sum(unparseable_counts.values())
    pct_unparseable = (total_unparseable / expected_total_judgments) * 100.0
    print(f"\n--- Item 5: Unparseable Scores Count ---")
    print(f"Total Judgments: {expected_total_judgments}")
    for m in METRIC_KEYS:
        print(f"  {m} unparseable: {unparseable_counts[m]} / {len(sub_df)} ({unparseable_counts[m]/len(sub_df)*100:.2f}%)")
    print(f"Overall Unparseable: {total_unparseable} / {expected_total_judgments} ({pct_unparseable:.3f}%)")

    # 2. Spearman rho and quadratic kappa per metric and condition
    print(f"\n--- Item 1: Spearman Rho & Quadratic-Weighted Cohen's Kappa ---")
    agreement_rows = []
    for cond in CONDITIONS:
        for metric in METRIC_KEYS:
            slice_df = final_scores_df[final_scores_df["Condition"] == cond]
            y1 = slice_df[f"Judge1_{metric}"].values.tolist()
            y2 = slice_df[f"Judge2_{metric}"].values.tolist()
            n_pairs = len(y1)
            rho = spearman_rho(y1, y2)
            kappa = quadratic_weighted_kappa(y1, y2)
            mean_j1 = float(np.mean(y1))
            mean_j2 = float(np.mean(y2))
            agreement_rows.append({
                "Condition": cond,
                "Metric": metric,
                "N_Paired_Scores": n_pairs,
                "Judge1_Mean": round(mean_j1, 4),
                "Judge2_Mean": round(mean_j2, 4),
                "Mean_Diff_J2_minus_J1": round(mean_j2 - mean_j1, 4),
                "Spearman_Rho": round(rho, 4),
                "Quadratic_Weighted_Kappa": round(kappa, 4)
            })
            print(f"  [{cond:11s} | {metric:13s}] N={n_pairs} | J1={mean_j1:.4f}, J2={mean_j2:.4f} | Rho={rho:+.4f} | Quad-Kappa={kappa:+.4f}")

    agreement_df = pd.DataFrame(agreement_rows)
    agreement_df.to_csv(METRICS_CSV, index=False)
    print(f"Saved agreement table to {METRICS_CSV}")

    # 3. Mean score of every set under both judges
    print(f"\n--- Item 2: Mean Scores of Every Set Under Both Judges ---")
    mean_scores_rows = []
    for m_name in TARGET_MODELS:
        for cond in CONDITIONS:
            sub = final_scores_df[(final_scores_df["Model"] == m_name) & (final_scores_df["Condition"] == cond)]
            row_dict = {"Model": m_name, "Condition": cond, "N_Questions": len(sub)}
            for metric in METRIC_KEYS:
                row_dict[f"Judge1_{metric}"] = round(float(np.mean(sub[f"Judge1_{metric}"])), 4)
                row_dict[f"Judge2_{metric}"] = round(float(np.mean(sub[f"Judge2_{metric}"])), 4)
                row_dict[f"Diff_{metric}"] = round(row_dict[f"Judge2_{metric}"] - row_dict[f"Judge1_{metric}"], 4)
            mean_scores_rows.append(row_dict)
            print(f"  {m_name:24s} | {cond:11s} | Corr: J1={row_dict['Judge1_Correctness']:.2f}, J2={row_dict['Judge2_Correctness']:.2f} | Comp: J1={row_dict['Judge1_Completeness']:.2f}, J2={row_dict['Judge2_Completeness']:.2f} | Hall: J1={row_dict['Judge1_Hallucination']:.2f}, J2={row_dict['Judge2_Hallucination']:.2f}")

    means_summary_csv = os.path.join(TABLES_DIR, "second_judge_mean_scores_per_set.csv")
    pd.DataFrame(mean_scores_rows).to_csv(means_summary_csv, index=False)
    print(f"Saved mean scores per set to {means_summary_csv}")

    # 4. Rankings of the four models under each judge for each condition
    print(f"\n--- Item 3: Rankings of the Four Models Under Each Judge ---")
    ranking_records = []
    for cond in CONDITIONS:
        print(f"\nCondition: {cond.upper()}")
        for metric in METRIC_KEYS:
            sub = final_scores_df[final_scores_df["Condition"] == cond]
            j1_means = sub.groupby("Model")[f"Judge1_{metric}"].mean().to_dict()
            j2_means = sub.groupby("Model")[f"Judge2_{metric}"].mean().to_dict()

            # Rank descending (highest score = rank 1)
            j1_ranked = sorted(j1_means.items(), key=lambda x: x[1], reverse=True)
            j2_ranked = sorted(j2_means.items(), key=lambda x: x[1], reverse=True)

            print(f"  Metric: {metric}")
            print(f"    Judge 1 (Qwen2.5-7B) Ranking:")
            for rank_idx, (m, score) in enumerate(j1_ranked, 1):
                print(f"      {rank_idx}. {m:24s}: {score:.4f}")
            print(f"    Judge 2 (Phi-4) Ranking:")
            for rank_idx, (m, score) in enumerate(j2_ranked, 1):
                print(f"      {rank_idx}. {m:24s}: {score:.4f}")

            for rank_idx in range(min(len(j1_ranked), len(j2_ranked))):
                ranking_records.append({
                    "Condition": cond,
                    "Metric": metric,
                    "Rank": rank_idx + 1,
                    "Judge1_Model": j1_ranked[rank_idx][0],
                    "Judge1_Score": round(j1_ranked[rank_idx][1], 4),
                    "Judge2_Model": j2_ranked[rank_idx][0],
                    "Judge2_Score": round(j2_ranked[rank_idx][1], 4)
                })

    rankings_df = pd.DataFrame(ranking_records)
    rankings_df.to_csv(RANKINGS_CSV, index=False)
    print(f"\nSaved rankings table to {RANKINGS_CSV}")

    # 5. Self-preference check (Few-shot Correctness)
    print(f"\n--- Item 4: Self-Preference Check (Few-Shot Correctness) ---")
    fs_df = final_scores_df[final_scores_df["Condition"] == "few_shot"]
    if len(fs_df) > 0 and "Qwen_Qwen2.5-7B-Instruct" in fs_df["Model"].values and all(m in fs_df["Model"].values for m in ["gemma3_27b", "llama4_latest", "gpt-oss_120b"]):
        # Pivot questions: index = Question_Number
        q_pivot_j1 = fs_df.pivot(index="Question_Number", columns="Model", values="Judge1_Correctness")
        q_pivot_j2 = fs_df.pivot(index="Question_Number", columns="Model", values="Judge2_Correctness")

        qwen_j1 = q_pivot_j1["Qwen_Qwen2.5-7B-Instruct"].values
        others_j1 = q_pivot_j1[["gemma3_27b", "llama4_latest", "gpt-oss_120b"]].mean(axis=1).values

        qwen_j2 = q_pivot_j2["Qwen_Qwen2.5-7B-Instruct"].values
        others_j2 = q_pivot_j2[["gemma3_27b", "llama4_latest", "gpt-oss_120b"]].mean(axis=1).values

        diff_j1, ci_low_j1, ci_high_j1, se_j1 = paired_bootstrap_diff(qwen_j1, others_j1, n_resamples=1000, seed=2026)
        diff_j2, ci_low_j2, ci_high_j2, se_j2 = paired_bootstrap_diff(qwen_j2, others_j2, n_resamples=1000, seed=2026)

        print(f"Judge 1 (Qwen2.5-7B):")
        print(f"  Qwen Mean: {np.mean(qwen_j1):.4f}")
        print(f"  Others Mean (Gemma3, Llama4, GPT-OSS): {np.mean(others_j1):.4f}")
        print(f"  Self-Preference Gap (Qwen - Others): {diff_j1:+.4f} (SE: {se_j1:.4f})")
        print(f"  Paired Bootstrap 95% CI (seed=2026, 1,000 resamples): [{ci_low_j1:.4f}, {ci_high_j1:.4f}]")

        print(f"\nJudge 2 (Phi-4):")
        print(f"  Qwen Mean: {np.mean(qwen_j2):.4f}")
        print(f"  Others Mean (Gemma3, Llama4, GPT-OSS): {np.mean(others_j2):.4f}")
        print(f"  Self-Preference Gap (Qwen - Others): {diff_j2:+.4f} (SE: {se_j2:.4f})")
        print(f"  Paired Bootstrap 95% CI (seed=2026, 1,000 resamples): [{ci_low_j2:.4f}, {ci_high_j2:.4f}]")

        self_pref_rows = [
            {
                "Judge": "Judge 1 (Qwen2.5-7B-Instruct)",
                "Condition": "few_shot",
                "Metric": "Correctness",
                "Qwen_Mean": round(float(np.mean(qwen_j1)), 4),
                "Others_Mean": round(float(np.mean(others_j1)), 4),
                "Gap_Qwen_minus_Others": round(diff_j1, 4),
                "CI_Low_95": round(ci_low_j1, 4),
                "CI_High_95": round(ci_high_j1, 4),
                "Std_Error": round(se_j1, 4),
                "N_Resamples": 1000,
                "Seed": 2026
            },
            {
                "Judge": f"Judge 2 ({JUDGE_MODEL})",
                "Condition": "few_shot",
                "Metric": "Correctness",
                "Qwen_Mean": round(float(np.mean(qwen_j2)), 4),
                "Others_Mean": round(float(np.mean(others_j2)), 4),
                "Gap_Qwen_minus_Others": round(diff_j2, 4),
                "CI_Low_95": round(ci_low_j2, 4),
                "CI_High_95": round(ci_high_j2, 4),
                "Std_Error": round(se_j2, 4),
                "N_Resamples": 1000,
                "Seed": 2026
            }
        ]
        pd.DataFrame(self_pref_rows).to_csv(SELF_PREF_CSV, index=False)
        print(f"Saved self-preference analysis to {SELF_PREF_CSV}")
    else:
        print("Skipping self-preference bootstrap: not all 4 models present in this test slice.")

    print("\n" + "=" * 80)
    print("SECOND JUDGE EVALUATION AND STATISTICAL REPORTING COMPLETE!")
    print("=" * 80)


if __name__ == "__main__":
    main()
