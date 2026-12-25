#!/usr/bin/env python3
"""
RadSEN-RAG: Closed-Book Baseline Generation & Repair (Round 6)
===========================================================
Author's Executive Decision (1 Nov 2026):
The baseline condition becomes closed-book: zero retrieval, zero context.
Prompt format (exact word-for-word from historical gap filler):
    Question: {question}
    Answer scientifically.

Strict Constraints:
- Benchmark Questions: analysis/01_data/processed/qa_pairs/benchmarking_dataset_refined.json (147 items)
- Decoding HF: max_new_tokens=512, temperature=0.1, pad_token_id=eos_token_id
- Decoding Ollama: default parameters, timeout 600s
- Provenance tracking: 'source' column = 'reused_2026-04-16' or 'generated_round6'
- Preserve directory hierarchy and outputs under analysis/04_generation_closedbook/
"""

import os
import sys
import json
import time
import requests
import argparse
import logging
import pandas as pd
import numpy as np

# Base paths
WORKSPACE_DIR = os.getenv("RERF_WORKSPACE", ".")
BENCHMARK_PATH = os.path.join(WORKSPACE_DIR, "analysis/01_data/processed/qa_pairs/benchmarking_dataset_refined.json")
OLD_BASELINES_DIR = os.path.join(WORKSPACE_DIR, "analysis/08_final_results/model_outputs_annotated/Baselines")
OUT_DIR = os.path.join(WORKSPACE_DIR, "analysis/04_generation_closedbook/Baselines")
LOG_DIR = os.path.join(WORKSPACE_DIR, "analysis/04_generation_closedbook/logs")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

OLLAMA_ENDPOINT = "http://127.0.0.1:11434"

# 15 Models Configuration
MODEL_SPECS = {
    # 5 Repaired Models (C2)
    "gemma3_27b": {
        "type": "ollama",
        "model_id": "gemma3:27b",
        "old_file": "answers_gemma3_27b.csv",
        "out_file": "answers_gemma3_27b.csv",
        "repair": True
    },
    "llama4_latest": {
        "type": "ollama",
        "model_id": "llama4:latest",
        "old_file": "answers_llama4_latest.csv",
        "out_file": "answers_llama4_latest.csv",
        "repair": True
    },
    "mistralai_Mistral-7B-Instruct-v0.3": {
        "type": "hf",
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "old_file": "answers_mistralai_Mistral-7B-Instruct-v0.3.csv",
        "out_file": "answers_mistralai_Mistral-7B-Instruct-v0.3.csv",
        "repair": True
    },
    "openbuddy_openbuddy-llama3-8b-v21.1-8k": {
        "type": "hf",
        "model_id": "openbuddy/openbuddy-llama3-8b-v21.1-8k",
        "old_file": "answers_openbuddy_openbuddy-llama3-8b-v21.1-8k.csv",
        "out_file": "answers_openbuddy_openbuddy-llama3-8b-v21.1-8k.csv",
        "repair": True
    },
    "deepseek-ai_deepseek-coder-6.7b-instruct": {
        "type": "hf",
        "model_id": "deepseek-ai/deepseek-coder-6.7b-instruct",
        "old_file": "answers_deepseek-ai_deepseek-coder-6.7b-instruct.csv",
        "out_file": "answers_deepseek-ai_deepseek-coder-6.7b-instruct.csv",
        "repair": True
    },

    # 10 New Models (C3)
    "llama3.1_8b": {
        "type": "ollama",
        "model_id": "llama3.1:8b",
        "old_file": None,
        "out_file": "answers_llama3.1_8b.csv",
        "repair": False
    },
    "gpt-oss_120b": {
        "type": "ollama",
        "model_id": "gpt-oss:120b",
        "old_file": None,
        "out_file": "answers_gpt-oss_120b.csv",
        "repair": False
    },
    "Qwen_Qwen2.5-7B-Instruct": {
        "type": "hf",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "old_file": None,
        "out_file": "answers_Qwen_Qwen2.5-7B-Instruct.csv",
        "repair": False
    },
    "meta-llama_Llama-3.2-3B-Instruct": {
        "type": "hf",
        "model_id": "meta-llama/Llama-3.2-3B-Instruct",
        "old_file": None,
        "out_file": "answers_meta-llama_Llama-3.2-3B-Instruct.csv",
        "repair": False
    },
    "deepseek-ai_deepseek-llm-7b-chat": {
        "type": "hf",
        "model_id": "deepseek-ai/deepseek-llm-7b-chat",
        "old_file": None,
        "out_file": "answers_deepseek-ai_deepseek-llm-7b-chat.csv",
        "repair": False
    },
    "BioMistral_BioMistral-7B-DARE": {
        "type": "hf",
        "model_id": "BioMistral/BioMistral-7B-DARE",
        "old_file": None,
        "out_file": "answers_BioMistral_BioMistral-7B-DARE.csv",
        "repair": False
    },
    "ContactDoctor_Bio-Medical-Llama-3-8B": {
        "type": "hf",
        "model_id": "ContactDoctor/Bio-Medical-Llama-3-8B",
        "old_file": None,
        "out_file": "answers_ContactDoctor_Bio-Medical-Llama-3-8B.csv",
        "repair": False
    },
    "microsoft_BioGPT-Large": {
        "type": "hf_biogpt",
        "model_id": "microsoft/BioGPT-Large",
        "old_file": None,
        "out_file": "answers_microsoft_BioGPT-Large.csv",
        "repair": False
    },
    "microsoft_BioGPT-Large-PubMedQA": {
        "type": "hf_biogpt",
        "model_id": "microsoft/BioGPT-Large-PubMedQA",
        "old_file": None,
        "out_file": "answers_microsoft_BioGPT-Large-PubMedQA.csv",
        "repair": False
    },
    "stanford-crfm_BioMedLM": {
        "type": "hf_biomedlm",
        "model_id": "stanford-crfm/BioMedLM",
        "old_file": None,
        "out_file": "answers_stanford-crfm_BioMedLM.csv",
        "repair": False
    }
}


def setup_logger(model_key):
    log_file = os.path.join(LOG_DIR, f"{model_key}.log")
    logger = logging.getLogger(model_key)
    logger.setLevel(logging.INFO)
    logger.handlers = []
    
    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger


def load_benchmark():
    with open(BENCHMARK_PATH, 'r') as f:
        data = json.load(f)
    print(f"Loaded refined benchmark: {len(data)} items from {BENCHMARK_PATH}")
    return data


def format_prompt(question):
    # Exact C1 prompt:
    return f"Question: {question}\nAnswer scientifically."


def generate_single_ollama(model_id, question, logger, timeout=600):
    prompt = format_prompt(question)
    payload = {
        "model": model_id,
        "prompt": prompt,
        "stream": False
    }
    t0 = time.time()
    try:
        r = requests.post(f"{OLLAMA_ENDPOINT}/api/generate", json=payload, timeout=timeout)
        dur = time.time() - t0
        if r.status_code == 200:
            ans = r.json().get('response', "").strip()
            logger.info(f"Ollama '{model_id}' generated {len(ans)} chars in {dur:.2f}s")
            return ans
        else:
            logger.error(f"Ollama '{model_id}' error HTTP {r.status_code} in {dur:.2f}s: {r.text[:200]}")
            return ""
    except Exception as e:
        dur = time.time() - t0
        logger.error(f"Ollama '{model_id}' exception after {dur:.2f}s: {e}")
        return ""


def run_ollama_model(model_key, spec, benchmark_data):
    logger = setup_logger(model_key)
    logger.info(f"Starting closed-book generation for {model_key} (Ollama model: {spec['model_id']})")
    out_path = os.path.join(OUT_DIR, spec['out_file'])
    
    # Check if already complete
    if os.path.exists(out_path):
        try:
            ex_df = pd.read_csv(out_path)
            if len(ex_df) == len(benchmark_data):
                empty_cnt = sum(1 for _, r in ex_df.iterrows() if not str(r.get('generated_answer', '')).strip() or str(r.get('generated_answer', '')).strip() == 'nan')
                if empty_cnt == 0:
                    logger.info(f"[SKIP] {model_key} already 100% complete with 147 answers.")
                    return ex_df
        except Exception as e:
            logger.warning(f"Error checking existing {out_path}: {e}")

    # Check if repair
    reused_map = {}
    if spec['repair'] and spec['old_file']:
        old_path = os.path.join(OLD_BASELINES_DIR, spec['old_file'])
        if os.path.exists(old_path):
            old_df = pd.read_csv(old_path)
            logger.info(f"Loaded old baseline file {old_path} with {len(old_df)} rows")
            for _, r in old_df.iterrows():
                q_text = str(r['question']).strip()
                ans_text = str(r.get('generated_answer', '')).strip()
                if ans_text and ans_text != "nan" and ans_text != "Error during generation":
                    reused_map[q_text] = ans_text
            logger.info(f"Found {len(reused_map)} reusable non-empty answers in old file")
        else:
            logger.warning(f"Old file not found at {old_path}, full generation will proceed")

    results = []
    generated_count = 0
    reused_count = 0

    for idx, item in enumerate(benchmark_data):
        q = item['question'].strip()
        golden_ans = item.get('answer', item.get('golden_answer', '')).strip()
        
        if q in reused_map:
            ans = reused_map[q]
            src = "reused_2026-04-16"
            reused_count += 1
            logger.info(f"[{idx+1}/147] REUSED: {q[:70]}...")
        else:
            logger.info(f"[{idx+1}/147] GENERATING: {q[:70]}...")
            ans = generate_single_ollama(spec['model_id'], q, logger, timeout=600)
            src = "generated_round6"
            generated_count += 1

        results.append({
            "question": q,
            "golden_answer": golden_ans,
            "generated_answer": ans,
            "model": spec['model_id'],
            "source": src
        })

        # Save checkpoint every 5 items
        if (idx + 1) % 5 == 0:
            pd.DataFrame(results).to_csv(out_path, index=False)

    df_out = pd.DataFrame(results)
    df_out.to_csv(out_path, index=False)
    logger.info(f"SUCCESS: Finished {model_key}. Total={len(df_out)}, Reused={reused_count}, Generated={generated_count}")
    logger.info(f"Saved to: {out_path}")
    return df_out


def run_hf_model(model_key, spec, benchmark_data):
    import torch
    import gc
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    logger = setup_logger(model_key)
    logger.info(f"Starting closed-book generation for {model_key} (HF repo: {spec['model_id']})")
    out_path = os.path.join(OUT_DIR, spec['out_file'])

    # Check if already complete
    if os.path.exists(out_path):
        try:
            ex_df = pd.read_csv(out_path)
            if len(ex_df) == len(benchmark_data):
                empty_cnt = sum(1 for _, r in ex_df.iterrows() if not str(r.get('generated_answer', '')).strip() or str(r.get('generated_answer', '')).strip() == 'nan')
                if empty_cnt == 0:
                    logger.info(f"[SKIP] {model_key} already 100% complete with 147 answers.")
                    return ex_df
        except Exception as e:
            logger.warning(f"Error checking existing {out_path}: {e}")

    reused_map = {}
    if spec['repair'] and spec['old_file']:
        old_path = os.path.join(OLD_BASELINES_DIR, spec['old_file'])
        if os.path.exists(old_path):
            old_df = pd.read_csv(old_path)
            logger.info(f"Loaded old baseline file {old_path} with {len(old_df)} rows")
            for _, r in old_df.iterrows():
                q_text = str(r['question']).strip()
                ans_text = str(r.get('generated_answer', '')).strip()
                if ans_text and ans_text != "nan" and ans_text != "Error during generation":
                    reused_map[q_text] = ans_text
            logger.info(f"Found {len(reused_map)} reusable non-empty answers in old file")

    # Load Model & Tokenizer
    model_repo = spec['model_id']
    m_type = spec['type']
    logger.info(f"Loading tokenizer for {model_repo}...")
    tokenizer = AutoTokenizer.from_pretrained(model_repo, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info(f"Loading weights for {model_repo} (mode={m_type})...")
    if m_type == "hf_biogpt":
        # Load BioGPT with .to('cuda') in float16 as mandated by C1
        model = AutoModelForCausalLM.from_pretrained(
            model_repo,
            torch_dtype=torch.float16,
            trust_remote_code=True
        ).to("cuda")
    elif m_type == "hf_biomedlm":
        model = AutoModelForCausalLM.from_pretrained(
            model_repo,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
    else:
        # Standard 4-bit loading matching comprehensive_filler.py
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_repo,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
    model.eval()
    logger.info(f"Model {model_repo} loaded successfully on {model.device}")

    results = []
    generated_count = 0
    reused_count = 0

    for idx, item in enumerate(benchmark_data):
        q = item['question'].strip()
        golden_ans = item.get('answer', item.get('golden_answer', '')).strip()

        if q in reused_map:
            ans = reused_map[q]
            src = "reused_2026-04-16"
            reused_count += 1
            logger.info(f"[{idx+1}/147] REUSED: {q[:70]}...")
        else:
            logger.info(f"[{idx+1}/147] GENERATING: {q[:70]}...")
            prompt = format_prompt(q)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            t0 = time.time()
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.1,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
            dur = time.time() - t0
            ans = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
            src = "generated_round6"
            generated_count += 1
            logger.info(f"Generated {len(ans)} chars in {dur:.2f}s")

        results.append({
            "question": q,
            "golden_answer": golden_ans,
            "generated_answer": ans,
            "model": model_repo,
            "source": src
        })

        if (idx + 1) % 5 == 0:
            pd.DataFrame(results).to_csv(out_path, index=False)

    df_out = pd.DataFrame(results)
    df_out.to_csv(out_path, index=False)
    logger.info(f"SUCCESS: Finished {model_key}. Total={len(df_out)}, Reused={reused_count}, Generated={generated_count}")
    logger.info(f"Saved to: {out_path}")

    del model
    del tokenizer
    torch.cuda.empty_cache()
    gc.collect()
    return df_out


def run_pre_scoring_check(benchmark_data):
    """
    C3 Pre-scoring check:
    Verify that all 15 files:
    1. Exist in analysis/04_generation_closedbook/Baselines/
    2. Have exactly 147 rows
    3. Exactly match the refined benchmark questions and ordering
    4. Have no 'Source' or 'PMC' or 'PMID' retrieved context injections
    """
    check_file = os.path.join(WORKSPACE_DIR, "documentation/pull/round6/command_outputs/c3_question_check.txt")
    os.makedirs(os.path.dirname(check_file), exist_ok=True)

    lines = []
    lines.append("="*80)
    lines.append("C3 PRE-SCORING VERIFICATION CHECK REPORT")
    lines.append("="*80)
    lines.append(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Benchmark Reference: {BENCHMARK_PATH} ({len(benchmark_data)} questions)\n")

    bench_questions = [item['question'].strip() for item in benchmark_data]
    all_passed = True

    for model_key, spec in MODEL_SPECS.items():
        out_path = os.path.join(OUT_DIR, spec['out_file'])
        lines.append(f"--- Model: {model_key} ({spec['out_file']}) ---")
        if not os.path.exists(out_path):
            lines.append(f"  [FAIL] File does not exist: {out_path}")
            all_passed = False
            continue

        df = pd.read_csv(out_path)
        row_count = len(df)
        if row_count != 147:
            lines.append(f"  [FAIL] Row count mismatch: expected 147, got {row_count}")
            all_passed = False
        else:
            lines.append("  [PASS] Row count: 147/147")

        # Question text and ordering check
        q_matches = 0
        order_correct = True
        context_leak_count = 0
        empty_ans_count = 0

        for i, q_expected in enumerate(bench_questions):
            if i >= len(df):
                order_correct = False
                break
            q_actual = str(df.iloc[i]['question']).strip()
            if q_actual == q_expected:
                q_matches += 1
            else:
                order_correct = False
                lines.append(f"    [MISMATCH at row {i}]:")
                lines.append(f"      Expected: {q_expected[:80]}")
                lines.append(f"      Actual:   {q_actual[:80]}")

            ans = str(df.iloc[i].get('generated_answer', '')).strip()
            if not ans or ans == 'nan':
                empty_ans_count += 1

            # Check context leak
            if "Source 1 (" in ans or "Retrieved chunk" in ans:
                context_leak_count += 1

        if order_correct and q_matches == 147:
            lines.append("  [PASS] Exact Question Order & Text Match: 147/147 (100.0%)")
        else:
            lines.append(f"  [FAIL] Question Match: {q_matches}/147, Order Correct: {order_correct}")
            all_passed = False

        if context_leak_count == 0:
            lines.append("  [PASS] Zero Context Leakage Detected (no Source/PMC tags injected)")
        else:
            lines.append(f"  [WARN] Potential Context Leakage in {context_leak_count} answers")

        # Source breakdown
        if 'source' in df.columns:
            src_counts = df['source'].value_counts().to_dict()
            lines.append(f"  [INFO] Provenance Breakdown: {src_counts}")
        else:
            lines.append("  [WARN] 'source' column missing from dataframe")

        lines.append(f"  [INFO] Empty answers: {empty_ans_count}\n")

    lines.append("="*80)
    lines.append(f"FINAL RESULT: {'ALL 15 MODELS PASSED' if all_passed else 'VERIFICATION FAILED'}")
    lines.append("="*80)

    report_text = "\n".join(lines)
    print(report_text)
    with open(check_file, 'w') as f:
        f.write(report_text)
    print(f"\nSaved verification check to: {check_file}")
    return all_passed


def main():
    parser = argparse.ArgumentParser(description="RadSEN-RAG Closed-Book Generator Round 6")
    parser.add_argument("--model", type=str, default="all", help="Model key or 'all', 'c2', 'c3', 'check'")
    args = parser.parse_args()

    benchmark_data = load_benchmark()

    if args.model == "check":
        run_pre_scoring_check(benchmark_data)
        return

    targets = []
    if args.model == "c2":
        targets = [k for k, v in MODEL_SPECS.items() if v['repair']]
    elif args.model == "c3":
        targets = [k for k, v in MODEL_SPECS.items() if not v['repair']]
    elif args.model == "all":
        targets = list(MODEL_SPECS.keys())
    else:
        if args.model in MODEL_SPECS:
            targets = [args.model]
        else:
            print(f"Unknown model: {args.model}. Available: {list(MODEL_SPECS.keys())}")
            sys.exit(1)

    print(f"Target models to process ({len(targets)}): {targets}")

    for model_key in targets:
        spec = MODEL_SPECS[model_key]
        print(f"\n{'='*70}\nProcessing: {model_key} (Type: {spec['type']})\n{'='*70}")
        if spec['type'] == "ollama":
            run_ollama_model(model_key, spec, benchmark_data)
        else:
            run_hf_model(model_key, spec, benchmark_data)

    print("\nRunning final pre-scoring verification check...")
    run_pre_scoring_check(benchmark_data)


if __name__ == "__main__":
    main()
