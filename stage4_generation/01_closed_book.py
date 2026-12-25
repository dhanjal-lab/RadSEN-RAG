#!/usr/bin/env python3
"""
Stage 4: Generation - Step 01: Closed-Book Inference
Generates answers to benchmark questions without retrieved context (pure parametric memory).
Supports Hugging Face Transformers and Ollama APIs.
"""

import os
import sys
import argparse
import json
import yaml
import requests
import pandas as pd
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description="Generate closed-book baseline answers.")
    parser.add_argument("--config", type=str, default="configs/models.yaml", help="Path to models.yaml")
    parser.add_argument("--paths", type=str, default="configs/paths.yaml", help="Path to paths.yaml")
    parser.add_argument("--model", type=str, default="Qwen2.5-7B-Instruct", help="Model key in models.yaml")
    parser.add_argument("--benchmark", type=str, default="data/benchmark/golden_qa.json", help="Benchmark questions JSON")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    parser.add_argument("--max_questions", type=int, default=None, help="Max questions to evaluate (for smoke testing)")
    parser.add_argument("--max_tokens", type=int, default=None, help="Override max tokens per generation")
    parser.add_argument("--endpoint", type=str, default="http://localhost:11434", help="Ollama endpoint URL")
    parser.add_argument("--device", type=str, default=None, help="Force device ('cuda' or 'cpu')")
    return parser.parse_args()

def load_benchmark(json_path, max_q=None):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if max_q:
        data = data[:max_q]
    return data

class HFGenerator:
    def __init__(self, model_id, force_device=None):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        
        # Use offline cache if available to prevent network hanging
        local_only = os.path.exists(os.path.expanduser("~/.cache/huggingface/hub/models--" + model_id.replace("/", "--")))
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Check CUDA free memory
        use_cuda = torch.cuda.is_available() if force_device is None else (force_device == "cuda")
        if use_cuda and torch.cuda.is_available():
            free_vram, _ = torch.cuda.mem_get_info(0)
            if free_vram < 5.0 * 1e9 and force_device is None:
                print(f"Notice: GPU 0 has {free_vram / 1e9:.2f} GB free (< 5 GB). Loading on CPU to prevent CUDA OOM.")
                use_cuda = False

        if use_cuda:
            print(f"Loading {model_id} on GPU with 4-bit NF4 quantization...")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_config,
                device_map="auto",
                local_files_only=local_only
            )
        else:
            print(f"Loading {model_id} on CPU...")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float32,
                device_map="cpu",
                low_cpu_mem_usage=True,
                local_files_only=local_only
            )
        self.model.eval()

    def generate(self, prompt, max_tokens=512, temperature=0.1):
        import torch
        try:
            messages = [{"role": "user", "content": prompt}]
            formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            formatted = f"Question: {prompt}\nAnswer scientifically."

        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id
            )
        resp = self.tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        return resp

def generate_ollama(model_tag, prompt, endpoint="http://localhost:11434", max_tokens=512, temperature=0.1, num_ctx=8192):
    url = f"{endpoint.rstrip('/')}/api/chat"
    payload = {
        "model": model_tag,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": num_ctx
        }
    }
    resp = requests.post(url, json=payload, timeout=300)
    resp.raise_for_status()
    data = resp.json()
    return data.get("message", {}).get("content", "").strip()

def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        models_cfg = yaml.safe_load(f)["models"]

    if args.model not in models_cfg:
        raise ValueError(f"Model '{args.model}' not found in {args.config}")
        
    m_info = models_cfg[args.model]
    engine = m_info.get("engine", "huggingface")
    model_id = m_info.get("identifier", args.model)
    cb_cfg = m_info.get("closed_book", {})
    temp = cb_cfg.get("temperature", 0.1)
    max_tokens = args.max_tokens if args.max_tokens is not None else cb_cfg.get("max_tokens", 512)
    num_ctx = cb_cfg.get("num_ctx", 8192)

    qa_list = load_benchmark(args.benchmark, args.max_questions)
    print(f"Generating closed-book answers for {len(qa_list)} questions using {args.model} ({engine})...")

    hf_generator = HFGenerator(model_id, force_device=args.device) if engine != "ollama" else None

    results = []
    for idx, item in enumerate(tqdm(qa_list)):
        q = item.get("question", "")
        q_id = item.get("id", idx + 1)
        prompt = f"Question: {q}\nAnswer scientifically."
        
        if engine == "ollama":
            ans = generate_ollama(model_id, prompt, endpoint=args.endpoint, max_tokens=max_tokens, temperature=temp, num_ctx=num_ctx)
        else:
            ans = hf_generator.generate(prompt, max_tokens=max_tokens, temperature=temp)
            
        results.append({
            "question_id": q_id,
            "question": q,
            "generated_answer": ans,
            "retrieved_context": None,
            "retrieved_sources": None,
            "condition": "closed_book",
            "model": args.model,
            "settings": f"temp={temp}, max_tokens={max_tokens}"
        })

    out_path = args.output or f"data/generation/closed_book/{args.model}.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"Saved {len(results)} closed-book answers to {out_path}")

if __name__ == "__main__":
    main()
