#!/usr/bin/env python3
"""
Stage 4: Generation - Step 02: Zero-Shot RAG Inference
Generates answers conditioned on top-10 retrieved context passages using the zero-shot prompt template.
Supports Hugging Face Transformers and Ollama REST APIs.
"""

import os
import sys
import argparse
import json
import yaml
import requests
import pandas as pd
from tqdm import tqdm

# The shipped zero-/few-shot answers of these models were generated with the FP4 data type (bitsandbytes default); see PROVENANCE.md.
FP4_RAG_MODELS = {
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "BioMistral/BioMistral-7B-DARE",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "deepseek-ai/deepseek-coder-6.7b-instruct",
    "openbuddy/openbuddy-llama3-8b-v21.1-8k",
}

def parse_args():
    parser = argparse.ArgumentParser(description="Generate zero-shot RAG answers.")
    parser.add_argument("--config", type=str, default="configs/models.yaml", help="Path to models.yaml")
    parser.add_argument("--paths", type=str, default="configs/paths.yaml", help="Path to paths.yaml")
    parser.add_argument("--model", type=str, default="Qwen2.5-7B-Instruct", help="Model key in models.yaml")
    parser.add_argument("--benchmark", type=str, default="data/benchmark/golden_qa.json", help="Benchmark questions JSON")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    parser.add_argument("--context_file", type=str, required=True,
                        help="JSON {question_number: [passage, ...]} with the retrieved passages in rank order. "
                             "This script does NOT retrieve: build the file with stage2 indices + the production retriever "
                             "(see README: Stage 4). The ids actually used for the paper are in data/generation/contexts_used_final.csv")
    parser.add_argument("--max_questions", type=int, default=None, help="Max questions (for testing)")
    parser.add_argument("--endpoint", type=str, default="http://localhost:11434", help="Ollama endpoint URL")
    return parser.parse_args()

def load_benchmark(json_path, max_q=None):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if max_q:
        data = data[:max_q]
    return data

SYSTEM_PROMPT = (
    "You are an expert scientific assistant specializing in immunology and radiation effects. "
    "Use the provided context to answer the user's question accurately and comprehensively. "
    "Cite the sources (e.g., 'Source 1', 'Source 2') in your answer where appropriate. "
    "If the context does not contain enough information to answer the question, state that you don't know."
)

def format_zero_shot_prompt(question, context_passages):
    return f"Context:\n{context_passages}\n\nQuestion: {question}"

class HFGenerator:
    def __init__(self, model_id):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        print(f"Loading Hugging Face model {model_id} in 4-bit...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="fp4" if model_id in FP4_RAG_MODELS else "nf4",
            bnb_4bit_compute_dtype=torch.float16
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto"
        )
        self.model.eval()

    def generate(self, user_prompt, max_tokens=512, temperature=0.1):
        import torch
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
        try:
            formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            formatted = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"

        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id
            )
        return self.tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

def generate_ollama(model_tag, user_prompt, endpoint="http://localhost:11434", max_tokens=512, temperature=0.1, num_ctx=8192):
    url = f"{endpoint.rstrip('/')}/api/chat"
    payload = {
        "model": model_tag,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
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
    CONTEXTS = json.load(open(args.context_file, encoding="utf-8"))
    model_id = m_info.get("identifier", args.model)
    zs_cfg = m_info.get("zero_shot", {})
    temp = zs_cfg.get("temperature", 0.1)
    max_tokens = zs_cfg.get("max_tokens", 512)
    num_ctx = zs_cfg.get("num_ctx", 8192)

    qa_list = load_benchmark(args.benchmark, args.max_questions)
    print(f"Generating zero-shot RAG answers for {len(qa_list)} questions using {args.model} ({engine})...")

    hf_generator = HFGenerator(model_id) if engine != "ollama" else None

    results = []
    for idx, item in enumerate(tqdm(qa_list)):
        q = item.get("question", "")
        q_id = item.get("id", item.get("question_id", idx + 1))
        passages = CONTEXTS.get(str(q_id))
        if not passages:
            raise SystemExit(f"No retrieved passages for question {q_id} in --context_file; refusing to run without evidence.")
        context = "\n\n".join(f"Source {i + 1}: {p}" for i, p in enumerate(passages))
        user_prompt = format_zero_shot_prompt(q, context)
        
        if engine == "ollama":
            ans = generate_ollama(model_id, user_prompt, endpoint=args.endpoint, max_tokens=max_tokens, temperature=temp, num_ctx=num_ctx)
        else:
            ans = hf_generator.generate(user_prompt, max_tokens=max_tokens, temperature=temp)
            
        results.append({
            "question_id": q_id,
            "question": q,
            "generated_answer": ans,
            "retrieved_context": context,
            "retrieved_sources": f"{len(passages)} passages from --context_file",
            "condition": "zero_shot",
            "model": args.model,
            "settings": f"contexts from --context_file, temp={temp}, max_tokens={max_tokens}"
        })

    out_path = args.output or f"data/generation/zero_shot/{args.model}.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"Saved {len(results)} zero-shot RAG answers to {out_path}")

if __name__ == "__main__":
    main()
