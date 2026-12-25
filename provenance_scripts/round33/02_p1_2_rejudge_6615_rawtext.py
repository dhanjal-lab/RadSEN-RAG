#!/usr/bin/env python3
"""
P1.2 Re-judge All 6,615 Answers on Raw Shipped Text (Round 33 GPU Execution)
Evaluates all 6,615 answers (45 sets x 147 questions x 4 metrics = 26,460 calls)
using raw Generated_Answer and Reference_Answer with Qwen2.5-7B-Instruct in 4-bit NF4
per Rule 8 (legacy/run_evaluation_closedbook_v2.py prompts and evaluator).
Batches the 4 metrics for each answer together (batch_size=4), taking ~5.5 GB VRAM.
"""

import os
import re
import sys
import time
import argparse
import random
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HF_HOME = os.environ.get("HF_HOME", "<WORKSPACE>")
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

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

METRIC_ORDER = ["Correctness", "Completeness", "Alignment", "Hallucination"]

def load_judge_model():
    print(f"Loading {MODEL_ID} in 4-bit NF4 with left padding...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()
    return tokenizer, model

def eval_single_answer_4metrics(q, ref, gen, model, tokenizer):
    """Evaluates the 4 metrics for a single answer in one batch of 4."""
    prompts = [
        JUDGE_PROMPTS[m].format(question=q, reference=ref, answer=gen)
        for m in METRIC_ORDER
    ]
    full_prompts = [
        f"<|im_start|>system\nStrict Evaluator.<|im_end|>\n<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"
        for p in prompts
    ]
    inputs = tokenizer(full_prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            temperature=0.01,
            do_sample=False
        )
    scores = {}
    for i, m in enumerate(METRIC_ORDER):
        gen_tokens = outputs[i][inputs.input_ids.shape[1]:]
        res = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        match = re.search(r"(\d+\.?\d*)", res)
        score = float(match.group(1)) if match else 1.0
        scores[m] = (score, res, bool(match))
    return scores

def main():
    parser = argparse.ArgumentParser(description="P1.2 Re-judge All 6,615 Answers")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of answers (for testing)")
    parser.add_argument("--skip_determinism", action="store_true", default=False, help="Skip determinism check")
    args = parser.parse_args()

    print("=" * 80)
    print("P1.2: RE-JUDGE ALL 6,615 ANSWERS ON RAW SHIPPED TEXT")
    print("=" * 80)

    # Candidates for master sheet
    master_candidates = [
        "data/evaluation/extras/master_qa_pairs_all_10_metrics.csv",
        "documentation/RISK-RAG/data/evaluation/extras/master_qa_pairs_all_10_metrics.csv",
        "<WORKSPACE>"
    ]
    master_path = next((p for p in master_candidates if os.path.exists(p)), None)
    if not master_path:
        print("Error: master_qa_pairs_all_10_metrics.csv not found.")
        sys.exit(1)

    print(f"Loading master sheet: {master_path}")
    df = pd.read_csv(master_path)
    print(f"Loaded {len(df)} total rows.")

    if "Question_Number" not in df.columns:
        df["Question_Number"] = (df.index % 147) + 1

    cond_map = {"Baseline": "closed_book", "Fewshot": "few_shot", "Zeroshot": "zero_shot"}
    if "Condition" not in df.columns:
        df["Condition"] = df["Shot_Type"].map(cond_map)

    tokenizer, model = load_judge_model()

    # Step 1: 300-call determinism check (75 answers x 4 metrics = 300 calls, run twice)
    if not args.skip_determinism:
        print("\n--- Running 300-call determinism check (75 answers x 4 metrics = 300 calls, run twice) ---")
        rng = random.Random(2026)
        sample_indices = sorted(rng.sample(range(len(df)), 75))
        det_records = []
        
        for rep in [1, 2]:
            print(f"Determinism Run {rep}/2...")
            for s_idx in tqdm(sample_indices, desc=f"Run {rep}"):
                row = df.iloc[s_idx]
                q = str(row["Question"])
                ref = str(row["Golden_Answer"])
                gen = str(row["Generated_Answer"])
                is_empty = (not gen.strip()) or (gen == "nan") or (gen == "Error during generation")
                
                if is_empty:
                    for m in METRIC_ORDER:
                        det_records.append({
                            "rep": rep, "idx": s_idx, "model": row["Model"], "condition": row["Condition"],
                            "qn": row["Question_Number"], "metric": m, "score": 1.0, "raw": "EMPTY", "parseable": False
                        })
                else:
                    scores = eval_single_answer_4metrics(q, ref, gen, model, tokenizer)
                    for m in METRIC_ORDER:
                        sc, raw, pars = scores[m]
                        det_records.append({
                            "rep": rep, "idx": s_idx, "model": row["Model"], "condition": row["Condition"],
                            "qn": row["Question_Number"], "metric": m, "score": sc, "raw": raw, "parseable": pars
                        })
                    
        det_df = pd.DataFrame(det_records)
        run1 = det_df[det_df["rep"] == 1].set_index(["idx", "metric"])
        run2 = det_df[det_df["rep"] == 2].set_index(["idx", "metric"])
        matches = (run1["score"] == run2["score"]).sum()
        total_calls = len(run1)
        print(f"Determinism Result: {matches}/{total_calls} calls identical ({matches/total_calls*100:.2f}%)")
        
        os.makedirs("documentation/pull/round33/tables", exist_ok=True)
        det_out_path = "documentation/pull/round33/tables/judge_determinism_check_300calls.csv"
        comp_det = run1[["score", "raw"]].rename(columns={"score": "score_run1", "raw": "raw_run1"}).join(
            run2[["score", "raw"]].rename(columns={"score": "score_run2", "raw": "raw_run2"})
        ).reset_index()
        comp_det.to_csv(det_out_path, index=False)
        print(f"Saved determinism comparison to: {det_out_path}")

    # Step 2: Main evaluation on all answers
    target_rows = df.head(args.limit) if args.limit else df
    print(f"\n--- Running evaluation on {len(target_rows)} answers ({len(target_rows)*4} judge calls) ---")
    
    checkpoint_path = "documentation/pull/round33/tables/judge_all_6615_checkpoint.csv"
    completed_rows = {}
    if os.path.exists(checkpoint_path):
        chk_df = pd.read_csv(checkpoint_path)
        for _, r in chk_df.iterrows():
            key = (r["Model"], r["Condition"], int(r["Question_Number"]))
            completed_rows[key] = r.to_dict()
        print(f"Resuming from checkpoint with {len(completed_rows)} existing evaluated answers.")

    results = []
    unparseable_count = 0
    start_time = time.time()

    for idx, row in tqdm(target_rows.iterrows(), total=len(target_rows), desc="Judging Answers"):
        m = row["Model"]
        cond = row["Condition"]
        qn = int(row["Question_Number"])
        key = (m, cond, qn)

        if key in completed_rows:
            results.append(completed_rows[key])
            continue

        q = str(row["Question"])
        ref = str(row["Golden_Answer"])
        gen = str(row["Generated_Answer"])
        src = row.get("source", "original")

        rec = {
            "Model": m,
            "Condition": cond,
            "Question_Number": qn,
            "source": src,
            "Reported_Correctness": row.get("Correctness", np.nan),
            "Reported_Completeness": row.get("Completeness", np.nan),
            "Reported_Alignment": row.get("Alignment", np.nan),
            "Reported_Hallucination": row.get("Hallucination", np.nan)
        }

        is_empty = (not gen.strip()) or (gen == "nan") or (gen == "Error during generation")
        if is_empty:
            for metric in METRIC_ORDER:
                rec[metric] = 1.0
                rec[f"{metric}_raw"] = "EMPTY_ANSWER"
                rec[f"{metric}_parseable"] = False
        else:
            scores = eval_single_answer_4metrics(q, ref, gen, model, tokenizer)
            for metric in METRIC_ORDER:
                score, raw, parseable = scores[metric]
                rec[metric] = score
                rec[f"{metric}_raw"] = raw
                rec[f"{metric}_parseable"] = parseable
                if not parseable:
                    unparseable_count += 1

        results.append(rec)

        # Checkpoint every 50 answers
        if len(results) % 50 == 0:
            pd.DataFrame(results).to_csv(checkpoint_path, index=False)

    total_time = time.time() - start_time
    print(f"\nEvaluation complete in {total_time:.2f}s ({total_time/60:.2f} min).")
    print(f"Total unparseable outputs encountered: {unparseable_count}")

    final_df = pd.DataFrame(results)
    out_path = "documentation/pull/round33/tables/judge_all_6615_rawtext.csv"
    final_df.to_csv(out_path, index=False)
    print(f"Saved full results to: {out_path}")

    # Summary table: agreement and signed differences by source x condition x metric
    summary_rows = []
    for (src, cond), sub in final_df.groupby(["source", "Condition"]):
        for m in METRIC_ORDER:
            rep_col = f"Reported_{m}"
            if rep_col in sub.columns:
                valid = sub.dropna(subset=[m, rep_col])
                exact_match = (valid[m] == valid[rep_col]).mean() * 100
                mean_diff = (valid[m] - valid[rep_col]).mean()
                mean_abs_diff = (valid[m] - valid[rep_col]).abs().mean()
                summary_rows.append({
                    "source": src,
                    "condition": cond,
                    "metric": m,
                    "count": len(valid),
                    "exact_match_pct": round(exact_match, 2),
                    "mean_signed_diff": round(mean_diff, 4),
                    "mean_abs_diff": round(mean_abs_diff, 4)
                })
                
    summary_df = pd.DataFrame(summary_rows)
    summary_out_path = "documentation/pull/round33/tables/judge_reproduction_by_source_condition.csv"
    summary_df.to_csv(summary_out_path, index=False)
    print(f"Saved reproduction summary to: {summary_out_path}")
    print("\n" + summary_df.to_string(index=False))

if __name__ == "__main__":
    main()
