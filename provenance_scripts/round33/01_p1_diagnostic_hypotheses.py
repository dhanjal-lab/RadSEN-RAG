#!/usr/bin/env python3
"""
P1.1 Diagnostic Hypotheses Runner (Round 33 GPU Execution)
Evaluates hypotheses H0 through H7 on the original-set answers from Round 32 Tier 1
against reported scores using Qwen2.5-7B-Instruct 4-bit NF4 unchanged per Rule 8.
"""

import os
import re
import sys
import time
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Set Hugging Face cache from environment or default
HF_HOME = os.environ.get("HF_HOME", "<WORKSPACE>")
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

# Historical clean_text function from analysis/results_plottnig.py & 01_generate_boxplots.py
def clean_text_historical(text):
    if pd.isna(text):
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

def strip_citations_only(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r'\(?Source\s*\d+\)?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[Source\s*\d+\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'PMID:\s*\d+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def truncate_first_evidence(text):
    if pd.isna(text):
        return ""
    text = str(text)
    for marker in ["**Evidence**", "Evidence:", "References:", "Sources:", "Citations:"]:
        if marker in text:
            text = text.split(marker)[0]
    return text.strip()

def strip_headers(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r'^###\s*Answer:\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'^Answer:\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'^###\s*Summary:\s*', '', text, flags=re.IGNORECASE)
    return text.strip()

# Original Judge Prompts from legacy/run_evaluation_closedbook_v2.py (lines 53-89)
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

def load_judge_model():
    print(f"Loading {MODEL_ID} in 4-bit NF4...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()
    return tokenizer, model

def get_judge_score_original(prompt, model, tokenizer):
    """Verbatim get_judge_score from legacy/run_evaluation_closedbook_v2.py (lines 191-203)."""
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
    score = float(match.group(1)) if match else 1.0
    return score, res, bool(match)

def main():
    print("=" * 80)
    print("P1.1: DIAGNOSTIC HYPOTHESES EVALUATION (Round 33 GPU Execution)")
    print("=" * 80)
    
    # Locate paths
    tier1_candidates = [
        "documentation/pull/round32/tables/judge_hf_original_tier1.csv",
        "<WORKSPACE>"
    ]
    raw585_candidates = [
        "documentation/pull/round30/tables/judge_reproducibility_585_raw_outputs.csv",
        "<WORKSPACE>"
    ]
    
    tier1_path = next((p for p in tier1_candidates if os.path.exists(p)), None)
    raw585_path = next((p for p in raw585_candidates if os.path.exists(p)), None)
    
    if not tier1_path or not raw585_path:
        print(f"Error: Missing tier1 ({tier1_path}) or raw585 ({raw585_path}) file.")
        sys.exit(1)
        
    print(f"Loading Tier 1 from: {tier1_path}")
    tier1_df = pd.read_csv(tier1_path)
    print(f"Loading Raw 585 from: {raw585_path}")
    raw585_df = pd.read_csv(raw585_path)
    
    # Unique answers in Tier 1
    tier1_answers = tier1_df.drop_duplicates(subset=["Model", "Condition", "Question_Number"]).copy()
    print(f"Total Tier 1 unique answers: {len(tier1_answers)}")
    
    # Merge with raw585 to get Question, Golden_Answer, Generated_Answer
    merged = pd.merge(
        tier1_answers[["Model", "Condition", "Question_Number", "source"]],
        raw585_df[["Model", "Condition", "Question_Number", "Question", "Golden_Answer", "Generated_Answer", "Correctness", "Completeness", "Hallucination"]],
        on=["Model", "Condition", "Question_Number"],
        how="inner"
    )
    print(f"Merged answers available: {len(merged)}")
    
    # Target subset: the 60 original zero- and few-shot answers
    target_df = merged[(merged["source"] == "original") & (merged["Condition"].isin(["few_shot", "zero_shot"]))].copy().reset_index(drop=True)
    print(f"Target original zero- and few-shot answers to evaluate: {len(target_df)}")
    
    # Load model
    tokenizer, model = load_judge_model()
    
    # Define hypotheses
    hypotheses = {
        "H0_raw": lambda g, r: (g, r),
        "H1_gen_clean": lambda g, r: (clean_text_historical(g), r),
        "H2_both_clean": lambda g, r: (clean_text_historical(g), clean_text_historical(r)),
        "H3_citations_only": lambda g, r: (strip_citations_only(g), r),
        "H4_truncated": lambda g, r: (truncate_first_evidence(g), r),
        "H5_golden_clean_only": lambda g, r: (g, clean_text_historical(r)),
        "H6_strip_headers": lambda g, r: (strip_headers(g), r),
        "H7_clean_and_strip_headers": lambda g, r: (strip_headers(clean_text_historical(g)), clean_text_historical(r))
    }
    
    summary_results = []
    per_call_records = []
    
    for h_name, transform_fn in hypotheses.items():
        print(f"\n--- Running Hypothesis: {h_name} on {len(target_df)} answers (180 calls) ---")
        t0 = time.time()
        corr_matches = 0
        comp_matches = 0
        hall_matches = 0
        total = 0
        
        for idx, row in tqdm(target_df.iterrows(), total=len(target_df), desc=h_name):
            m = row["Model"]
            cond = row["Condition"]
            qn = row["Question_Number"]
            q = str(row["Question"])
            ref_orig = str(row["Golden_Answer"])
            gen_orig = str(row["Generated_Answer"])
            
            gen, ref = transform_fn(gen_orig, ref_orig)
            
            rep_corr = float(row["Correctness"])
            rep_comp = float(row["Completeness"])
            rep_hall = float(row["Hallucination"])
            
            # Correctness
            p_corr = JUDGE_PROMPTS["Correctness"].format(question=q, reference=ref, answer=gen)
            s_corr, raw_corr, parse_corr = get_judge_score_original(p_corr, model, tokenizer)
            
            # Completeness
            p_comp = JUDGE_PROMPTS["Completeness"].format(question=q, reference=ref, answer=gen)
            s_comp, raw_comp, parse_comp = get_judge_score_original(p_comp, model, tokenizer)
            
            # Hallucination
            p_hall = JUDGE_PROMPTS["Hallucination"].format(question=q, reference=ref, answer=gen)
            s_hall, raw_hall, parse_hall = get_judge_score_original(p_hall, model, tokenizer)
            
            match_c = (s_corr == rep_corr)
            match_p = (s_comp == rep_comp)
            match_h = (s_hall == rep_hall)
            
            if match_c: corr_matches += 1
            if match_p: comp_matches += 1
            if match_h: hall_matches += 1
            total += 1
            
            per_call_records.append({
                "hypothesis": h_name,
                "model": m,
                "condition": cond,
                "question_number": qn,
                "rep_corr": rep_corr, "eval_corr": s_corr, "match_corr": match_c, "raw_corr": raw_corr,
                "rep_comp": rep_comp, "eval_comp": s_comp, "match_comp": match_p, "raw_comp": raw_comp,
                "rep_hall": rep_hall, "eval_hall": s_hall, "match_hall": match_h, "raw_hall": raw_hall
            })
            
        elapsed = time.time() - t0
        corr_pct = (corr_matches / total) * 100
        comp_pct = (comp_matches / total) * 100
        hall_pct = (hall_matches / total) * 100
        mean_pct = (corr_pct + comp_pct + hall_pct) / 3
        
        summary_results.append({
            "Hypothesis": h_name,
            "Total_Answers": total,
            "Total_Calls": total * 3,
            "Correctness_Exact_Pct": round(corr_pct, 2),
            "Completeness_Exact_Pct": round(comp_pct, 2),
            "Hallucination_Exact_Pct": round(hall_pct, 2),
            "Overall_Exact_Match_Pct": round(mean_pct, 2),
            "Runtime_Sec": round(elapsed, 2)
        })
        print(f"Summary {h_name}: Corr={corr_pct:.1f}%, Comp={comp_pct:.1f}%, Hall={hall_pct:.1f}% -> Overall={mean_pct:.1f}% ({elapsed:.1f}s)")
        
    summary_df = pd.DataFrame(summary_results)
    per_call_df = pd.DataFrame(per_call_records)
    
    os.makedirs("documentation/pull/round33/tables", exist_ok=True)
    summary_path = "documentation/pull/round33/tables/p1_1_hypothesis_testing_summary.csv"
    per_call_path = "documentation/pull/round33/tables/p1_1_hypothesis_testing_per_call.csv"
    
    summary_df.to_csv(summary_path, index=False)
    per_call_df.to_csv(per_call_path, index=False)
    print(f"\nSaved summary to: {summary_path}")
    print(f"Saved per-call to: {per_call_path}")
    print("\n" + summary_df.to_string(index=False))

if __name__ == "__main__":
    main()
