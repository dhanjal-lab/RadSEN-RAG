#!/usr/bin/env python3
"""
RadSEN-RAG: Generation Rerun Round 4
Executes the 10 retrieval-based answer sets mandated by server_doubts4.md Section 1.3:
Ground Rules:
1. Don't overwrite anything in analysis/08_results_reference_based/.
2. New answers go to analysis/04_generation_rerun/{Baselines,Fewshot,Zeroshot}/.
3. No closed-book filling; leave failed questions blank and log them.
4. Questions strictly from analysis/01_data/processed/qa_pairs/benchmarking_dataset_refined.json (147).
5. Provenance: save retrieved_chunk_ids and retrieved_pmids per row.
6. Console logs saved to analysis/04_generation_rerun/logs/<task_name>.log.
"""

import os
import sys
import json
import time
import argparse
import logging
import pickle
import re
import gc
import numpy as np
import pandas as pd
import requests
import faiss
import torch
import yaml
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    pipeline
)

# Configuration & Paths
# HF_HOME configured via environment variable if desired
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BASE_DIR = "."
QA_FILE = os.path.join(BASE_DIR, "analysis/01_data/processed/qa_pairs/benchmarking_dataset_refined.json")
CHUNKS_FILE = os.path.join(BASE_DIR, "analysis/01_data/processed/chunks/all_chunks.parquet")
BM25_FILE = os.path.join(BASE_DIR, "analysis/02_retrieval/bm25/bm25_index.pkl")
FAISS_FILE = os.path.join(BASE_DIR, "analysis/02_retrieval/bge_base/faiss_index.bin")

OUT_BASE = os.path.join(BASE_DIR, "analysis/04_generation_rerun")
LOG_DIR = os.path.join(OUT_BASE, "logs")

CLUSTER_OLLAMA = "http://localhost:11434"
LOCAL_OLLAMA = "http://127.0.0.1:11434"

def tokenize_text(text):
    return re.findall(r'\w+', str(text).lower())

class ProductionEnsembleRetriever:
    """
    Standard Production Hybrid Retriever (BGE dense + BM25 sparse)
    Returns full chunk dictionaries including text, chunk_id, pmid, source.
    """
    def __init__(self, device="cuda"):
        print("[Retriever] Initializing Production Ensemble Retriever...")
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        print("[Retriever] Loading chunk metadata from parquet...")
        self.chunks_df = pd.read_parquet(CHUNKS_FILE)
        
        print("[Retriever] Loading BM25 index...")
        with open(BM25_FILE, "rb") as f:
            self.bm25 = pickle.load(f)
            
        print("[Retriever] Loading FAISS index...")
        self.faiss_index = faiss.read_index(FAISS_FILE)
        
        print("[Retriever] Loading BGE embedding model...")
        bge_name = "BAAI/bge-base-en-v1.5"
        self.tokenizer = AutoTokenizer.from_pretrained(bge_name, local_files_only=True)
        self.model = AutoModel.from_pretrained(bge_name, local_files_only=True).to(self.device)
        self.model.eval()
        print("[Retriever] Ready.")

    def get_query_embedding(self, query):
        text = "Represent this sentence for searching relevant passages: " + query
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            emb = torch.nn.functional.normalize(outputs[0][:, 0], p=2, dim=1)
        return emb.cpu().numpy()

    def normalize_scores(self, scores):
        if len(scores) == 0:
            return np.array([])
        scores = np.array(scores, dtype=np.float32)
        s_min, s_max = np.min(scores), np.max(scores)
        if s_max == s_min:
            return np.zeros_like(scores)
        return (scores - s_min) / (s_max - s_min)

    def retrieve(self, query, top_k=10, alpha=0.6):
        """
        Hybrid retrieval matching 05_benchmark_ollama.py / 02_benchmark_hf_models.py
        """
        tokenized_q = tokenize_text(query)
        bm25_scores = self.bm25.get_scores(tokenized_q)
        top_bm25_indices = np.argsort(bm25_scores)[::-1][:top_k * 2]

        query_emb = self.get_query_embedding(query)
        dense_scores, dense_indices = self.faiss_index.search(query_emb, top_k * 2)
        dense_scores = dense_scores[0]
        dense_indices = dense_indices[0]

        candidate_indices = list(set(dense_indices) | set(top_bm25_indices))
        candidate_indices = [i for i in candidate_indices if i != -1]

        cand_bm25 = np.array([bm25_scores[i] for i in candidate_indices])
        dense_map = dict(zip(dense_indices, dense_scores))
        min_dense = np.min(dense_scores) if len(dense_scores) > 0 else 0.0
        cand_dense = np.array([dense_map.get(i, min_dense) for i in candidate_indices])

        norm_bm25 = self.normalize_scores(cand_bm25)
        norm_dense = self.normalize_scores(cand_dense)
        final_scores = alpha * norm_dense + (1.0 - alpha) * norm_bm25

        sorted_order = np.argsort(final_scores)[::-1][:top_k]
        results = []
        for idx_pos in sorted_order:
            chunk_row_idx = candidate_indices[idx_pos]
            row = self.chunks_df.iloc[chunk_row_idx]
            results.append({
                "chunk_id": str(row["chunk_id"]),
                "pmid": str(row.get("pmid", "")),
                "text": str(row["text"]),
                "source": str(row.get("source", ""))
            })
        return results

def setup_logger(task_name):
    os.makedirs(LOG_DIR, exist_ok=True)
    log_file = os.path.join(LOG_DIR, f"{task_name}.log")
    
    logger = logging.getLogger(task_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger, log_file

def save_csv_results(results, output_path, logger):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(df)} answers to {output_path}")

# =========================================================================
# OLLAMA RUNNERS
# =========================================================================

def run_ollama_baseline(retriever, model_tag, endpoint, out_filename, top_k=10, alpha=0.6):
    """
    Rerun 1 & 2: Gemma3-27B & Llama4 Baselines under Uniform top_k=10 (Recall@10):
    alpha=0.6, top_k=10, temp=0.3, num_ctx=8192
    """
    task_name = f"baseline_{model_tag.replace(':', '_')}"
    logger, _ = setup_logger(task_name)
    logger.info(f"Starting {task_name} on {endpoint} (Uniform Recall@k: alpha={alpha}, top-{top_k}, temp=0.3, num_ctx=8192)")

    out_path = os.path.join(OUT_BASE, "Baselines", out_filename)
    if os.path.exists(out_path):
        try:
            existing_df = pd.read_csv(out_path)
            if len(existing_df) == 147 and existing_df['generated_answer'].astype(str).str.strip().ne('').sum() == 147:
                logger.info(f"Output {out_path} already complete with 147 rows. Skipping!")
                print(f"Output {out_path} already complete with 147 rows. Skipping!")
                return
        except Exception:
            pass
    qa_data = json.load(open(QA_FILE, "r", encoding="utf-8"))

    system_prompt = (
        "You are an expert scientific assistant. Use the provided context to answer the user's question. "
        "Cite sources. If unknown, state that you don't know."
    )

    results = []
    for item in tqdm(qa_data, desc=f"{model_tag} Baseline"):
        q = item["question"]
        gold = item["answer"]
        chunks = retriever.retrieve(q, top_k=top_k, alpha=alpha)
        
        chunk_ids = ";".join([c["chunk_id"] for c in chunks])
        pmids = ";".join([c["pmid"] for c in chunks])

        context_str = ""
        for i, c in enumerate(chunks):
            context_str += f"Source {i+1} ({c['source']}):\n{c['text']}\n\n"

        payload = {
            "model": model_tag,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {q}"}
            ],
            "stream": False,
            "options": {"temperature": 0.3, "num_ctx": 8192}
        }

        ans = ""
        try:
            resp = requests.post(f"{endpoint}/api/chat", json=payload, timeout=600)
            if resp.status_code == 200:
                ans = resp.json().get("message", {}).get("content", "").strip()
            else:
                logger.error(f"Error {resp.status_code} for question: {q[:60]}")
        except Exception as e:
            logger.error(f"Exception for question {q[:60]}: {e}")

        results.append({
            "question": q,
            "golden_answer": gold,
            "generated_answer": ans,
            "model": model_tag,
            "retrieved_chunk_ids": chunk_ids,
            "retrieved_pmids": pmids
        })

    save_csv_results(results, out_path, logger)

def run_llama_zeroshot_ollama(retriever, endpoint):
    """
    Rerun 6: Llama-3.1-8B Zero-shot via 19_refill_llama_fewshot.py settings:
    alpha=0.2, top_k=10, temp=0.1
    """
    task_name = "zeroshot_llama3.1_8b"
    logger, _ = setup_logger(task_name)
    logger.info(f"Starting {task_name} on {endpoint} (alpha=0.2, top-10, temp=0.1)")

    out_path = os.path.join(OUT_BASE, "Zeroshot", "answers_llama3.1_8b.csv")
    qa_data = json.load(open(QA_FILE, "r", encoding="utf-8"))

    results = []
    for item in tqdm(qa_data, desc="Llama-3.1-8B Zero-shot"):
        q = item["question"]
        gold = item["answer"]
        chunks = retriever.retrieve(q, top_k=10, alpha=0.2)
        
        chunk_ids = ";".join([c["chunk_id"] for c in chunks])
        pmids = ";".join([c["pmid"] for c in chunks])

        ctx_str = "\n\n".join([f"Source {i+1}:\n{c['text']}" for i, c in enumerate(chunks)])

        prompt = f"""<|im_start|>system
You are a senior scientific researcher. Use the context provided to answer the question with citations.

Context:
{ctx_str}

Question: {q}<|im_start|>assistant
"""
        payload = {
            "model": "llama3.1:8b",
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 8192}
        }

        ans = ""
        try:
            resp = requests.post(f"{endpoint}/api/generate", json=payload, timeout=180)
            if resp.status_code == 200:
                ans = resp.json().get("response", "").strip()
            else:
                logger.error(f"Error {resp.status_code} for question: {q[:60]}")
        except Exception as e:
            logger.error(f"Exception for question {q[:60]}: {e}")

        results.append({
            "question": q,
            "golden_answer": gold,
            "generated_answer": ans,
            "model": "llama3.1:8b",
            "retrieved_chunk_ids": chunk_ids,
            "retrieved_pmids": pmids
        })

    save_csv_results(results, out_path, logger)

# =========================================================================
# HUGGINGFACE RUNNERS
# =========================================================================

def run_hf_baseline_model(retriever, model_id, out_filename, top_k=10, alpha=0.6):
    """
    Rerun 3, 4, 5: Mistral-7B, OpenBuddy, DeepSeek-Coder Baselines under Path A (Reviewer Table 1.3):
    Matches 02_benchmark_hf_models.py: alpha=0.6, top_k=10, 1000-char truncation, temp=0.3, top_p=0.9, max=512, rep=1.1
    """
    safe_name = model_id.replace("/", "_")
    task_name = f"baseline_{safe_name}"
    logger, _ = setup_logger(task_name)
    logger.info(f"Starting HF Baseline for {model_id} (Path A: alpha={alpha}, top-{top_k}, 1000-char truncation, temp=0.3)")

    out_path = os.path.join(OUT_BASE, "Baselines", out_filename)
    if os.path.exists(out_path):
        try:
            existing_df = pd.read_csv(out_path)
            if len(existing_df) == 147 and existing_df['generated_answer'].astype(str).str.strip().ne('').sum() == 147:
                logger.info(f"Output {out_path} already complete with 147 rows. Skipping!")
                print(f"Output {out_path} already complete with 147 rows. Skipping!")
                return
        except Exception:
            pass
    qa_data = json.load(open(QA_FILE, "r", encoding="utf-8"))

    logger.info(f"Loading {model_id} in float16...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
        local_files_only=True
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        temperature=0.3,
        top_p=0.9,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.eos_token_id
    )

    results = []
    for item in tqdm(qa_data, desc=f"HF Baseline: {safe_name}"):
        q = item["question"]
        gold = item["answer"]
        chunks = retriever.retrieve(q, top_k=top_k, alpha=alpha)
        
        chunk_ids = ";".join([c["chunk_id"] for c in chunks])
        pmids = ";".join([c["pmid"] for c in chunks])

        context_str = ""
        for c in chunks:
            context_str += f"{c['text'][:1000]}\n"

        m_lower = model_id.lower()
        if "llama-3" in m_lower or "openbuddy" in m_lower:
            prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a scientific assistant. Answer the question using the provided context.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nContext:\n{context_str}\n\nQuestion: {q}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        elif "mistral" in m_lower:
            prompt = f"<s>[INST] You are a scientific assistant. Read the context below and answer the question.\n\nContext:\n{context_str}\n\nQuestion: {q} [/INST]"
        else: # DeepSeek-Coder
            prompt = f"You are a scientific assistant. Answer the question using the provided context.\n\n### Context:\n{context_str}\n\n### Question:\n{q}\n\n### Answer:\n"

        ans = ""
        try:
            out = pipe(prompt, return_full_text=False)[0]["generated_text"]
            ans = out.strip()
        except Exception as e:
            logger.error(f"Error generating for question {q[:60]}: {e}")

        results.append({
            "question": q,
            "golden_answer": gold,
            "generated_answer": ans,
            "model": model_id,
            "retrieved_chunk_ids": chunk_ids,
            "retrieved_pmids": pmids
        })

    save_csv_results(results, out_path, logger)
    del pipe; del model; del tokenizer
    torch.cuda.empty_cache(); gc.collect()

def run_contactdoctor_zeroshot(retriever):
    """
    Rerun 7: ContactDoctor-8B Zero-shot via 11_generate_ollama_hf_mixed.py:
    alpha=0.2, top_k=10, temp=0.1, 4-bit quantization
    """
    model_id = "ContactDoctor/Bio-Medical-Llama-3-8B"
    task_name = "zeroshot_ContactDoctor_Bio-Medical-Llama-3-8B"
    logger, _ = setup_logger(task_name)
    logger.info(f"Starting {task_name} (alpha=0.2, top-10, temp=0.1, 4-bit)")

    out_path = os.path.join(OUT_BASE, "Zeroshot", "answers_ContactDoctor_Bio-Medical-Llama-3-8B.csv")
    if os.path.exists(out_path):
        try:
            existing_df = pd.read_csv(out_path)
            if len(existing_df) == 147 and existing_df['generated_answer'].astype(str).str.strip().ne('').sum() == 147:
                logger.info(f"Output {out_path} already complete with 147 rows. Skipping!")
                print(f"Output {out_path} already complete with 147 rows. Skipping!")
                return
        except Exception:
            pass
    qa_data = json.load(open(QA_FILE, "r", encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16),
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True
    )

    system_prompt = (
        "You are an expert scientific assistant specializing in immunology and radiation effects. "
        "Use the provided context to answer the user's question accurately and comprehensively. "
        "Cite the sources (e.g., 'Source 1', 'Source 2') in your answer where appropriate. "
        "If the context does not contain enough information to answer the question, state that you don't know."
    )

    results = []
    for item in tqdm(qa_data, desc="ContactDoctor Zero-shot"):
        q = item["question"]
        gold = item["answer"]
        chunks = retriever.retrieve(q, top_k=10, alpha=0.2)
        
        chunk_ids = ";".join([c["chunk_id"] for c in chunks])
        pmids = ";".join([c["pmid"] for c in chunks])

        ctx_str = "\n\n".join([f"Source {i+1}:\n{c['text']}" for i, c in enumerate(chunks)])
        prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\nContext:\n{ctx_str}\n\nQuestion: {q}<|im_end|>\n<|im_start|>assistant\n"

        ans = ""
        try:
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            max_in = 4096
            if inputs["input_ids"].shape[1] > max_in - 512:
                inputs = {k: v[:, -(max_in - 512):] for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.1, pad_token_id=tokenizer.eos_token_id)
            ans = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        except Exception as e:
            logger.error(f"Error generating for question {q[:60]}: {e}")

        results.append({
            "question": q,
            "golden_answer": gold,
            "generated_answer": ans,
            "model": model_id,
            "retrieved_chunk_ids": chunk_ids,
            "retrieved_pmids": pmids
        })

    save_csv_results(results, out_path, logger)
    del model; del tokenizer
    torch.cuda.empty_cache(); gc.collect()

def run_biogpt_model(retriever, model_id, shot_type, out_subfolder, out_filename):
    """
    Rerun 8, 9, 10: BioGPT-Large & BioGPT-Large-PubMedQA (Few-shot & Zero-shot):
    - Load with .to("cuda"), float16 (NOT device_map="auto")
    - alpha=0.2, top_k=10, temp=0.1
    - Context prepended without truncating context
    """
    safe_name = model_id.replace("/", "_")
    task_name = f"{shot_type}_{safe_name}"
    logger, _ = setup_logger(task_name)
    logger.info(f"Starting BioGPT ({task_name}) with .to('cuda'), float16, alpha=0.2, top-10, context preserved")

    out_path = os.path.join(OUT_BASE, out_subfolder, out_filename)
    if os.path.exists(out_path):
        try:
            existing_df = pd.read_csv(out_path)
            if len(existing_df) == 147 and existing_df['generated_answer'].astype(str).str.strip().ne('').sum() == 147:
                logger.info(f"Output {out_path} already complete with 147 rows. Skipping!")
                print(f"Output {out_path} already complete with 147 rows. Skipping!")
                return
        except Exception:
            pass
    qa_data = json.load(open(QA_FILE, "r", encoding="utf-8"))

    logger.info(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        local_files_only=True
    ).to("cuda")

    few_shot_examples = (
        "Example 1:\n"
        "Question: Are circulating hematopoietic stem and progenitor cell frequencies altered in aged humans?\n"
        "Answer: Aging in humans is associated with a decline in cHSPC counts. Studies show total count drops with age. Source: Source 1.\n\n"
        "Example 2:\n"
        "Question: Are peripheral blood dendritic cell frequencies altered with age in humans?\n"
        "Answer: DC frequencies vary with age. Several studies report changes from early childhood to adulthood. Source: Source 2.\n\n"
    )

    results = []
    for item in tqdm(qa_data, desc=f"BioGPT: {task_name}"):
        q = item["question"]
        gold = item["answer"]
        chunks = retriever.retrieve(q, top_k=10, alpha=0.2)
        
        chunk_ids = ";".join([c["chunk_id"] for c in chunks])
        pmids = ";".join([c["pmid"] for c in chunks])

        # Prepend context without truncating away context!
        # BioGPT max sequence length is 2048. We reserve 350 tokens for generation, giving up to ~1650 tokens for prompt.
        ctx_blocks = []
        for i, c in enumerate(chunks):
            ctx_blocks.append(f"Source {i+1}: {c['text']}")
        ctx_str = "\n\n".join(ctx_blocks)

        if shot_type == "fewshot":
            prompt = (
                f"Context information:\n{ctx_str}\n\n"
                f"{few_shot_examples}"
                f"Question: {q}\n"
                f"Answer:"
            )
        else: # zeroshot
            prompt = (
                f"Context information:\n{ctx_str}\n\n"
                f"Given the context information above and not prior knowledge, answer the question.\n"
                f"Question: {q}\n"
                f"Answer:"
            )

        ans = ""
        try:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=False)
            # If total prompt exceeds 1650 tokens, right-truncate the context text rather than left-truncating the whole prompt
            if inputs["input_ids"].shape[1] > 1650:
                # Tokenize question & template first, then fit as much context as possible
                template_tokens = tokenizer(f"\n\nQuestion: {q}\nAnswer:", return_tensors="pt")["input_ids"].shape[1]
                allowed_ctx_tokens = 1650 - template_tokens - 50
                ctx_token_ids = tokenizer(ctx_str, return_tensors="pt", truncation=True, max_length=allowed_ctx_tokens)["input_ids"]
                truncated_ctx = tokenizer.decode(ctx_token_ids[0], skip_special_tokens=True)
                
                if shot_type == "fewshot":
                    prompt = f"Context information:\n{truncated_ctx}\n\n{few_shot_examples}Question: {q}\nAnswer:"
                else:
                    prompt = f"Context information:\n{truncated_ctx}\n\nGiven the context information above, answer the question.\nQuestion: {q}\nAnswer:"
                inputs = tokenizer(prompt, return_tensors="pt")

            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=350,
                    temperature=0.1,
                    pad_token_id=tokenizer.eos_token_id
                )
            ans = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        except Exception as e:
            logger.error(f"Error generating for question {q[:60]}: {e}")

        results.append({
            "question": q,
            "golden_answer": gold,
            "generated_answer": ans,
            "model": model_id,
            "retrieved_chunk_ids": chunk_ids,
            "retrieved_pmids": pmids
        })

    save_csv_results(results, out_path, logger)
    del model; del tokenizer
    torch.cuda.empty_cache(); gc.collect()

# =========================================================================
# MAIN DISPATCHER
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="RadSEN-RAG Generation Rerun Round 4")
    parser.add_argument("--task", type=str, default="all",
                        choices=["all", "ollama", "hf", "llama3.1_zeroshot", "gemma3_baseline", "llama4_baseline",
                                 "mistral_baseline", "openbuddy_baseline", "deepseek_baseline",
                                 "contactdoctor_zeroshot", "biogpt_large_zeroshot",
                                 "biogpt_pubmedqa_fewshot", "biogpt_pubmedqa_zeroshot"])
    args = parser.parse_args()

    print(f"=== RadSEN-RAG Generation Rerun Launcher (Task: {args.task}) ===")
    retriever = ProductionEnsembleRetriever(device="cuda")

    # 1. Ollama: Llama-3.1-8B Zero-shot (Cluster endpoint)
    if args.task in ["all", "ollama", "llama3.1_zeroshot"]:
        print("\n>>> Task 6: Llama-3.1-8B Zero-shot (Cluster) <<<")
        run_llama_zeroshot_ollama(retriever, CLUSTER_OLLAMA)

    # 2. Ollama: Gemma3-27B Baseline (Local endpoint)
    if args.task in ["all", "ollama", "gemma3_baseline"]:
        print("\n>>> Task 1: Gemma3-27B Baseline (Local) <<<")
        run_ollama_baseline(retriever, "gemma3:27b", LOCAL_OLLAMA, "answers_gemma3_27b.csv")

    # 3. Ollama: Llama4 Baseline (Local endpoint)
    if args.task in ["all", "ollama", "llama4_baseline"]:
        print("\n>>> Task 2: Llama4 Baseline (Local) <<<")
        run_ollama_baseline(retriever, "llama4:latest", LOCAL_OLLAMA, "answers_llama4_latest.csv")

    # 4. HF: Mistral-7B Baseline
    if args.task in ["all", "hf", "mistral_baseline"]:
        print("\n>>> Task 3: Mistral-7B Baseline (HF) <<<")
        run_hf_baseline_model(retriever, "mistralai/Mistral-7B-Instruct-v0.3", "answers_mistralai_Mistral-7B-Instruct-v0.3.csv")

    # 5. HF: OpenBuddy-Llama3-8B Baseline
    if args.task in ["all", "hf", "openbuddy_baseline"]:
        print("\n>>> Task 4: OpenBuddy-Llama3-8B Baseline (HF) <<<")
        run_hf_baseline_model(retriever, "openbuddy/openbuddy-llama3-8b-v21.1-8k", "answers_openbuddy_openbuddy-llama3-8b-v21.1-8k.csv")

    # 6. HF: DeepSeek-Coder-6.7B Baseline
    if args.task in ["all", "hf", "deepseek_baseline"]:
        print("\n>>> Task 5: DeepSeek-Coder-6.7B Baseline (HF) <<<")
        run_hf_baseline_model(retriever, "deepseek-ai/deepseek-coder-6.7b-instruct", "answers_deepseek-ai_deepseek-coder-6.7b-instruct.csv")

    # 7. HF: ContactDoctor-8B Zero-shot
    if args.task in ["all", "hf", "contactdoctor_zeroshot"]:
        print("\n>>> Task 7: ContactDoctor-8B Zero-shot (HF) <<<")
        run_contactdoctor_zeroshot(retriever)

    # 8. HF: BioGPT-Large Zero-shot
    if args.task in ["all", "hf", "biogpt_large_zeroshot"]:
        print("\n>>> Task 8: BioGPT-Large Zero-shot (HF) <<<")
        run_biogpt_model(retriever, "microsoft/BioGPT-Large", "zeroshot", "Zeroshot", "answers_microsoft_BioGPT-Large.csv")

    # 9. HF: BioGPT-Large-PubMedQA Few-shot
    if args.task in ["all", "hf", "biogpt_pubmedqa_fewshot"]:
        print("\n>>> Task 9: BioGPT-Large-PubMedQA Few-shot (HF) <<<")
        run_biogpt_model(retriever, "microsoft/BioGPT-Large-PubMedQA", "fewshot", "Fewshot", "answers_microsoft_BioGPT-Large-PubMedQA.csv")

    # 10. HF: BioGPT-Large-PubMedQA Zero-shot
    if args.task in ["all", "hf", "biogpt_pubmedqa_zeroshot"]:
        print("\n>>> Task 10: BioGPT-Large-PubMedQA Zero-shot (HF) <<<")
        run_biogpt_model(retriever, "microsoft/BioGPT-Large-PubMedQA", "zeroshot", "Zeroshot", "answers_microsoft_BioGPT-Large-PubMedQA.csv")

    print("\n=== All specified generation tasks successfully completed! ===")

if __name__ == "__main__":
    main()
