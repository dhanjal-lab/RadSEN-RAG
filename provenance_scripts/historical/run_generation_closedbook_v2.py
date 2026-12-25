#!/usr/bin/env python3
"""
RadSEN-RAG: Closed-Book Baseline Generation Round 7 (v2)
=====================================================
Ensures closed-book baselines differ from RAG *only* in the removal of context.

Specifications (R1 & R2 from documentation/server_doubts7.md):
1. HF Instruct models:
   - BioMistral-7B: <s>[INST] Question: {question}\nAnswer scientifically. [/INST]
   - Qwen2.5-7B, Llama-3.2-3B, DeepSeek-LLM-7B, Mistral-7B, OpenBuddy-8B, DeepSeek-Coder-6.7B, ContactDoctor-8B:
     Apply native chat template via tokenizer.apply_chat_template(..., add_generation_prompt=True)
   - Decoding: temperature=0.1, max_new_tokens=512, do_sample=True, 4-bit quantization
2. Ollama models:
   - Gemma3-27B (temp 0.1), Llama4:latest (temp 0.1), Llama-3.1-8B (temp 0.2), GPT-OSS-120B (temp 0.1)
   - Pass options: {"temperature": <temp>, "num_ctx": 8192, "num_predict": 512}
   - User text: Question: {question}\nAnswer scientifically.
3. Completion models:
   - BioGPT-Large, BioGPT-PubMedQA, BioMedLM: No template exists. Preserved from Round 6.
4. Output: analysis/04_generation_closedbook_v2/Baselines/
5. Logs: analysis/04_generation_closedbook_v2/logs/
"""

import os
import sys
import json
import time
import logging
import gc
import shutil
import requests
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm

# Environment settings
os.environ["HF_HUB_OFFLINE"] = "1"
# HF_HOME configured via environment variable if desired

WORKSPACE_DIR = "."
QA_FILE = os.path.join(WORKSPACE_DIR, "analysis/01_data/processed/qa_pairs/benchmarking_dataset_refined.json")
OUT_DIR = os.path.join(WORKSPACE_DIR, "analysis/04_generation_closedbook_v2/Baselines")
LOG_DIR = os.path.join(WORKSPACE_DIR, "analysis/04_generation_closedbook_v2/logs")
ROUND6_DIR = os.path.join(WORKSPACE_DIR, "analysis/04_generation_closedbook/Baselines")
OLLAMA_ENDPOINT = "http://localhost:11434"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

USER_PROMPT_TEMPLATE = "Question: {question}\nAnswer scientifically."

# Master model registry
MODELS_REGISTRY = {
    # 1. R1: BioMistral-7B
    "BioMistral_BioMistral-7B-DARE": {
        "engine": "hf",
        "model_id": "BioMistral/BioMistral-7B-DARE",
        "template_type": "biomistral_inst",
        "temperature": 0.1,
        "max_new_tokens": 512,
        "out_file": "answers_BioMistral_BioMistral-7B-DARE.csv"
    },
    # 2. Qwen2.5-7B
    "Qwen_Qwen2.5-7B-Instruct": {
        "engine": "hf",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "template_type": "apply_chat_template",
        "temperature": 0.1,
        "max_new_tokens": 512,
        "out_file": "answers_Qwen_Qwen2.5-7B-Instruct.csv"
    },
    # 3. Llama-3.2-3B
    "meta-llama_Llama-3.2-3B-Instruct": {
        "engine": "hf",
        "model_id": "meta-llama/Llama-3.2-3B-Instruct",
        "template_type": "apply_chat_template",
        "temperature": 0.1,
        "max_new_tokens": 512,
        "out_file": "answers_meta-llama_Llama-3.2-3B-Instruct.csv"
    },
    # 4. DeepSeek-LLM-7B
    "deepseek-ai_deepseek-llm-7b-chat": {
        "engine": "hf",
        "model_id": "deepseek-ai/deepseek-llm-7b-chat",
        "template_type": "apply_chat_template",
        "temperature": 0.1,
        "max_new_tokens": 512,
        "out_file": "answers_deepseek-ai_deepseek-llm-7b-chat.csv"
    },
    # 5. Mistral-7B-Instruct-v0.3
    "mistralai_Mistral-7B-Instruct-v0.3": {
        "engine": "hf",
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "template_type": "apply_chat_template",
        "temperature": 0.1,
        "max_new_tokens": 512,
        "out_file": "answers_mistralai_Mistral-7B-Instruct-v0.3.csv"
    },
    # 6. OpenBuddy-8B
    "openbuddy_openbuddy-llama3-8b-v21.1-8k": {
        "engine": "hf",
        "model_id": "openbuddy/openbuddy-llama3-8b-v21.1-8k",
        "template_type": "apply_chat_template",
        "temperature": 0.1,
        "max_new_tokens": 512,
        "out_file": "answers_openbuddy_openbuddy-llama3-8b-v21.1-8k.csv"
    },
    # 7. DeepSeek-Coder-6.7B
    "deepseek-ai_deepseek-coder-6.7b-instruct": {
        "engine": "hf",
        "model_id": "deepseek-ai/deepseek-coder-6.7b-instruct",
        "template_type": "apply_chat_template",
        "temperature": 0.1,
        "max_new_tokens": 512,
        "out_file": "answers_deepseek-ai_deepseek-coder-6.7b-instruct.csv"
    },
    # 8. ContactDoctor-8B
    "ContactDoctor_Bio-Medical-Llama-3-8B": {
        "engine": "hf",
        "model_id": "ContactDoctor/Bio-Medical-Llama-3-8B",
        "template_type": "apply_chat_template",
        "temperature": 0.1,
        "max_new_tokens": 512,
        "out_file": "answers_ContactDoctor_Bio-Medical-Llama-3-8B.csv"
    },
    # 9. Gemma3-27B (Ollama)
    "gemma3_27b": {
        "engine": "ollama",
        "model_id": "gemma3:27b",
        "template_type": "ollama_native",
        "temperature": 0.1,
        "max_new_tokens": 512,
        "out_file": "answers_gemma3_27b.csv"
    },
    # 10. Llama4:latest (Ollama)
    "llama4_latest": {
        "engine": "ollama",
        "model_id": "llama4:latest",
        "template_type": "ollama_native",
        "temperature": 0.1,
        "max_new_tokens": 512,
        "out_file": "answers_llama4_latest.csv"
    },
    # 11. Llama-3.1-8B (Ollama)
    "llama3.1_8b": {
        "engine": "ollama",
        "model_id": "llama3.1:8b",
        "template_type": "ollama_native",
        "temperature": 0.2,
        "max_new_tokens": 512,
        "out_file": "answers_llama3.1_8b.csv"
    },
    # 12. GPT-OSS-120B (Ollama)
    "gpt-oss_120b": {
        "engine": "ollama",
        "model_id": "gpt-oss:120b",
        "template_type": "ollama_native",
        "temperature": 0.1,
        "max_new_tokens": 512,
        "out_file": "answers_gpt-oss_120b.csv"
    },
    # 13. BioGPT-Large (Completion)
    "microsoft_BioGPT-Large": {
        "engine": "completion_copy",
        "model_id": "microsoft/BioGPT-Large",
        "template_type": "none_raw",
        "temperature": 0.2,
        "max_new_tokens": 400,
        "out_file": "answers_microsoft_BioGPT-Large.csv"
    },
    # 14. BioGPT-Large-PubMedQA (Completion)
    "microsoft_BioGPT-Large-PubMedQA": {
        "engine": "completion_copy",
        "model_id": "microsoft/BioGPT-Large-PubMedQA",
        "template_type": "none_raw",
        "temperature": 0.2,
        "max_new_tokens": 400,
        "out_file": "answers_microsoft_BioGPT-Large-PubMedQA.csv"
    },
    # 15. BioMedLM (Completion)
    "stanford-crfm_BioMedLM": {
        "engine": "completion_copy",
        "model_id": "stanford-crfm/BioMedLM",
        "template_type": "none_raw",
        "temperature": 0.2,
        "max_new_tokens": 400,
        "out_file": "answers_stanford-crfm_BioMedLM.csv"
    }
}


class FlushingFileHandler(logging.FileHandler):
    def emit(self, record):
        super().emit(record)
        self.flush()

def setup_logger(model_key):
    log_path = os.path.join(LOG_DIR, f"{model_key}.log")
    logger = logging.getLogger(model_key)
    logger.setLevel(logging.INFO)
    logger.handlers = []

    fh = FlushingFileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter(f"[{model_key}] %(message)s"))
    logger.addHandler(ch)
    return logger


def print_code_verified_table():
    print("\n" + "=" * 115)
    print("CODE-VERIFIED CLOSED-BOOK CONFIGURATION TABLE (ROUND 7 - V2)")
    print("=" * 115)
    header = f"{'Model':<40} | {'Engine':<10} | {'Template String / Wrapper':<40} | {'Temp':<5} | {'MaxTok'}"
    print(header)
    print("-" * 115)
    for k, v in MODELS_REGISTRY.items():
        if v["template_type"] == "biomistral_inst":
            tmpl = "<s>[INST] Question: {q}\\n... [/INST]"
        elif v["template_type"] == "apply_chat_template":
            tmpl = "tokenizer.apply_chat_template(user_msg)"
        elif v["template_type"] == "ollama_native":
            tmpl = "Ollama Native Template (via API)"
        else:
            tmpl = "None (Raw text carryover from R6)"
        print(f"{k:<40} | {v['engine']:<10} | {tmpl:<40} | {v['temperature']:<5} | {v['max_new_tokens']}")
    print("=" * 115 + "\n")


def generate_single_ollama(model_id, user_text, temperature, max_new_tokens, logger, timeout=600):
    payload = {
        "model": model_id,
        "prompt": user_text,
        "stream": False,
        "options": {
            "temperature": float(temperature),
            "num_ctx": 8192,
            "num_predict": int(max_new_tokens)
        }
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

    if os.path.exists(out_path):
        try:
            ex_df = pd.read_csv(out_path)
            if len(ex_df) == len(benchmark_data):
                empty_cnt = sum(1 for _, r in ex_df.iterrows() if not str(r.get('generated_answer', '')).strip() or str(r.get('generated_answer', '')).strip() == 'nan')
                if empty_cnt == 0:
                    logger.info(f"[SKIP] {model_key} already 100% complete with {len(benchmark_data)} non-empty answers.")
                    return
        except Exception as e:
            logger.warning(f"Error checking existing {out_path}: {e}")

    results = []
    for idx, item in enumerate(tqdm(benchmark_data, desc=f"Generating {model_key}")):
        q = item["question"]
        gold = item["answer"]
        user_text = USER_PROMPT_TEMPLATE.format(question=q)

        logger.info(f"[{idx+1}/{len(benchmark_data)}] GENERATING: {q[:70]}...")
        ans = generate_single_ollama(
            spec["model_id"],
            user_text,
            spec["temperature"],
            spec["max_new_tokens"],
            logger
        )

        results.append({
            "question": q,
            "golden_answer": gold,
            "generated_answer": ans,
            "model": spec["model_id"]
        })

    df = pd.DataFrame(results)
    df.to_csv(out_path, index=False)
    logger.info(f"SUCCESS: Saved {len(df)} answers to {out_path}")


def run_hf_model(model_key, spec, benchmark_data):
    logger = setup_logger(model_key)
    logger.info(f"Starting closed-book generation for {model_key} (HF Model: {spec['model_id']})")
    out_path = os.path.join(OUT_DIR, spec['out_file'])

    if os.path.exists(out_path):
        try:
            ex_df = pd.read_csv(out_path)
            if len(ex_df) == len(benchmark_data):
                empty_cnt = sum(1 for _, r in ex_df.iterrows() if not str(r.get('generated_answer', '')).strip() or str(r.get('generated_answer', '')).strip() == 'nan')
                if empty_cnt == 0:
                    logger.info(f"[SKIP] {model_key} already 100% complete with {len(benchmark_data)} non-empty answers.")
                    return
        except Exception as e:
            logger.warning(f"Error checking existing {out_path}: {e}")

    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Loading model in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4"
    )
    model = AutoModelForCausalLM.from_pretrained(
        spec["model_id"],
        quantization_config=bnb_config,
        device_map={"": 0},
        local_files_only=True,
        trust_remote_code=True
    )
    model.eval()

    results = []
    for idx, item in enumerate(tqdm(benchmark_data, desc=f"Generating {model_key}")):
        q = item["question"]
        gold = item["answer"]
        user_text = USER_PROMPT_TEMPLATE.format(question=q)

        # Apply specific chat template
        if spec["template_type"] == "biomistral_inst":
            prompt = f"<s>[INST] {user_text} [/INST]"
        else:
            messages = [{"role": "user", "content": user_text}]
            if tokenizer.chat_template:
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                prompt = f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"

        logger.info(f"[{idx+1}/{len(benchmark_data)}] GENERATING: {q[:70]}...")
        t0 = time.time()
        try:
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=spec["max_new_tokens"],
                    temperature=spec["temperature"],
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
            ans = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            dur = time.time() - t0
            logger.info(f"Generated {len(ans)} chars in {dur:.2f}s")
        except Exception as e:
            dur = time.time() - t0
            logger.error(f"Error generating question {idx+1} after {dur:.2f}s: {e}")
            ans = ""

        results.append({
            "question": q,
            "golden_answer": gold,
            "generated_answer": ans,
            "model": spec["model_id"]
        })

    df = pd.DataFrame(results)
    df.to_csv(out_path, index=False)
    logger.info(f"SUCCESS: Saved {len(df)} answers to {out_path}")

    del model; del tokenizer
    torch.cuda.empty_cache(); gc.collect()
    logger.info(f"Unloaded {model_key} from GPU.")


def main():
    print_code_verified_table()

    with open(QA_FILE, "r", encoding="utf-8") as f:
        qa_data = json.load(f)[:147]
    print(f"Loaded {len(qa_data)} questions from {QA_FILE}.\n")

    # Step 1: Copy completion models
    for model_key, spec in MODELS_REGISTRY.items():
        if spec["engine"] == "completion_copy":
            src = os.path.join(ROUND6_DIR, spec["out_file"])
            dst = os.path.join(OUT_DIR, spec["out_file"])
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
                print(f"[COPY] Preserved completion baseline: {spec['out_file']}")

    # Step 2: Run HF Instruct models
    for model_key, spec in MODELS_REGISTRY.items():
        if spec["engine"] == "hf":
            print(f"\n>>> Running HF model: {model_key} <<<")
            run_hf_model(model_key, spec, qa_data)

    # Step 3: Run Ollama models
    for model_key, spec in MODELS_REGISTRY.items():
        if spec["engine"] == "ollama":
            print(f"\n>>> Running Ollama model: {model_key} <<<")
            run_ollama_model(model_key, spec, qa_data)

    print("\nALL CLOSED-BOOK GENERATIONS COMPLETE!")


if __name__ == "__main__":
    main()
