#!/usr/bin/env python3
"""
RadSEN-RAG: Stage 5 Evaluation - Round 25 Evaluation Harness for 10 Regenerated Sets
==================================================================================
Implements Section 4 of documentation/server_doubts25.md:
1. Evaluates all 1,470 new answers across the 10 regenerated sets:
   - 7 reported metrics: Correctness, Completeness, Hallucination, BERTScore, METEOR, ROUGE-L, BLEU
   - Alignment (scale 1.0 to 10.0)
   - Faithfulness and Relevance (scale 0.0 to 1.0)
2. Uses original evaluator functions:
   - Reference-based and NLP: run_evaluation_closedbook_v2.py (Qwen2.5-7B 4-bit, temp=0.01, do_sample=False)
   - Faithfulness & Relevance: Round 24 evaluator (Qwen2.5-7B 4-bit, seed=2026, do_sample=False, no refusal override)
   - Full context = texts of chunk_ids_included from all_chunks.parquet
3. Saves individual scored files in documentation/pull/round25/evaluation/
"""

import os
import sys
import re
import gc
import json
import time
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from bert_score import score as bert_score_eval

# Environment settings
os.environ["HF_HOME"] = "~/.cache/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"

WORKSPACE_DIR = "<WORKSPACE>"
GEN_DIR = os.path.join(WORKSPACE_DIR, "documentation/pull/round25/generation")
EVAL_OUT_DIR = os.path.join(WORKSPACE_DIR, "documentation/pull/round25/evaluation")
CHUNKS_FILE = os.path.join(WORKSPACE_DIR, "analysis/01_data/processed/chunks/all_chunks.parquet")
PROMPTS_DIR = os.path.join(WORKSPACE_DIR, "release/RISK-RAG/prompts")
os.makedirs(EVAL_OUT_DIR, exist_ok=True)

JUDGE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# Canonical Reference-Based Prompts (run_evaluation_closedbook_v2.py)
REF_JUDGE_PROMPTS = {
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

# Canonical Context-Based Prompts (14_ragas_metrics_local.py / Round 24)
with open(os.path.join(PROMPTS_DIR, "judge_faithfulness.txt"), "r", encoding="utf-8") as f:
    PROMPT_FAITHFULNESS_TEMPLATE = f.read()

with open(os.path.join(PROMPTS_DIR, "judge_relevance.txt"), "r", encoding="utf-8") as f:
    PROMPT_RELEVANCE_TEMPLATE = f.read()

TARGET_SETS = [
    ("stanford-crfm_BioMedLM", "zero_shot"),
    ("stanford-crfm_BioMedLM", "few_shot"),
    ("microsoft_BioGPT-Large", "zero_shot"),
    ("microsoft_BioGPT-Large", "few_shot"),
    ("microsoft_BioGPT-Large-PubMedQA", "zero_shot"),
    ("microsoft_BioGPT-Large-PubMedQA", "few_shot"),
    ("deepseek-ai_deepseek-llm-7b-chat", "zero_shot"),
    ("deepseek-ai_deepseek-llm-7b-chat", "few_shot"),
    ("ContactDoctor_Bio-Medical-Llama-3-8B", "zero_shot"),
    ("ContactDoctor_Bio-Medical-Llama-3-8B", "few_shot"),
]

def load_judge_model(device="cuda:0"):
    print(f"\n[Judge Loader] Loading tokenizer for {JUDGE_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"[Judge Loader] Loading 4-bit model on {device}...")
    t0 = time.time()
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4"
    )
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL,
        quantization_config=bnb_config,
        device_map={"": 0} if "cuda" in device else None,
        local_files_only=True
    )
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    print(f"[Judge Loader] Loaded in {time.time()-t0:.2f}s.")
    return model, tokenizer

def evaluate_nlp_metrics(df):
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    smooth = SmoothingFunction().method1

    refs = df['Golden_Answer'].fillna("").astype(str).tolist()
    preds = df['Generated_Answer'].fillna("").astype(str).tolist()

    rouge_scores = []
    bleu_scores = []
    meteor_scores = []

    print("Computing lexical metrics (ROUGE-L, BLEU, METEOR)...")
    for ref, pred in zip(refs, preds):
        s = scorer.score(ref, pred)
        rouge_scores.append(float(s['rougeL'].fmeasure))

        ref_tokens = nltk.word_tokenize(ref)
        pred_tokens = nltk.word_tokenize(pred)
        bleu_scores.append(float(sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smooth)))
        meteor_scores.append(float(meteor_score([ref_tokens], pred_tokens)))

    print("Computing semantic metric (BERTScore)...")
    P, R, F1 = bert_score_eval(preds, refs, lang="en", verbose=False, device='cuda', batch_size=32)
    bert_scores = [float(x) for x in F1.cpu().numpy()]

    df['ROUGE_L'] = rouge_scores
    df['BLEU'] = bleu_scores
    df['METEOR'] = meteor_scores
    df['BERT_Score'] = bert_scores
    return df

def get_ref_judge_score(prompt_text, model, tokenizer):
    full_prompt = f"<|im_start|>system\nStrict Evaluator.<|im_end|>\n<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    res = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    match = re.search(r"(\d+\.?\d*)", res)
    return float(match.group(1)) if match else 1.0

def get_context_judge_score(prompt_text, model, tokenizer):
    full_prompt = f"<|im_start|>system\nYou are a clinical judge evaluating medical texts accurately and objectively.<|im_end|>\n<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    res = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    match = re.search(r"(\d+(\.\d+)?)", res)
    if match:
        val = float(match.group(1))
        return min(max(val, 0.0), 1.0)
    return np.nan

def evaluate_set(model_key, condition, judge_model, tokenizer, chunks_dict):
    in_csv = os.path.join(GEN_DIR, f"answers_{model_key}_{condition}.csv")
    out_csv = os.path.join(EVAL_OUT_DIR, f"scored_answers_{model_key}_{condition}.csv")

    if not os.path.exists(in_csv):
        print(f"Error: {in_csv} not found!")
        return None

    df = pd.read_csv(in_csv)
    print(f"\n========================================================")
    print(f"EVALUATING: {model_key} [{condition}] ({len(df)} rows)")
    print(f"========================================================")

    # 1. NLP Metrics
    df = evaluate_nlp_metrics(df)

    # 2. Reference-Based LLM Metrics (Correctness, Completeness, Alignment, Hallucination)
    print("Scoring Reference-Based Metrics (Correctness, Completeness, Alignment, Hallucination)...")
    for metric_name in ["Correctness", "Completeness", "Alignment", "Hallucination"]:
        template = REF_JUDGE_PROMPTS[metric_name]
        scores = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc=metric_name):
            prompt = template.format(
                question=str(row["Question"]),
                reference=str(row["Golden_Answer"]),
                answer=str(row["Generated_Answer"])
            )
            score = get_ref_judge_score(prompt, judge_model, tokenizer)
            score = min(max(score, 1.0), 10.0)
            scores.append(score)
        df[metric_name] = scores

    # 3. Context-Based LLM Metrics (Faithfulness_r24, Relevance_r24)
    print("Scoring Context-Based Metrics (Faithfulness_r24, Relevance_r24)...")
    faith_scores = []
    rel_scores = []

    torch.manual_seed(2026)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2026)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Context Judge"):
        q = str(row["Question"])
        ans = str(row["Generated_Answer"])
        cids = [c for c in str(row.get("chunk_ids_included", "")).split(";") if c.strip()]
        context_text = "\n\n".join([chunks_dict.get(c, "") for c in cids if c in chunks_dict])

        # Faithfulness
        prompt_f = PROMPT_FAITHFULNESS_TEMPLATE.format(context=context_text, answer=ans)
        f_val = get_context_judge_score(prompt_f, judge_model, tokenizer)
        faith_scores.append(f_val)

        # Relevance
        prompt_r = PROMPT_RELEVANCE_TEMPLATE.format(question=q, answer=ans)
        r_val = get_context_judge_score(prompt_r, judge_model, tokenizer)
        rel_scores.append(r_val)

    df["Faithfulness_r24"] = faith_scores
    df["Relevance_r24"] = rel_scores
    df["context_source"] = "production_retrieve_r25"
    df["source"] = "regenerated_r25"

    df.to_csv(out_csv, index=False)
    print(f"Saved evaluated set: {out_csv}")
    print(f"  Means: Correctness={df['Correctness'].mean():.2f}, Alignment={df['Alignment'].mean():.2f}, "
          f"Faithfulness={df['Faithfulness_r24'].mean():.4f}, Relevance={df['Relevance_r24'].mean():.4f}, "
          f"ROUGE-L={df['ROUGE_L'].mean():.4f}, BERT={df['BERT_Score'].mean():.4f}")
    return df

def main():
    print("=" * 80)
    print("ROUND 25: EVALUATION OF ALL 10 REGENERATED RETRIEVAL SETS")
    print("=" * 80)

    # Load chunk corpus dictionary for context lookup
    print(f"Loading chunks dictionary from {CHUNKS_FILE}...")
    df_chunks = pd.read_parquet(CHUNKS_FILE)
    chunks_dict = dict(zip(df_chunks["chunk_id"], df_chunks["text"]))
    print(f"Loaded {len(chunks_dict)} chunks.")

    # Load Judge model
    judge_model, tokenizer = load_judge_model(device="cuda:0")

    for model_key, condition in TARGET_SETS:
        evaluate_set(model_key, condition, judge_model, tokenizer, chunks_dict)

    print("\n" + "=" * 80)
    print("ALL 10 SETS SUCCESSFULLY EVALUATED!")
    print("=" * 80)

if __name__ == "__main__":
    main()
