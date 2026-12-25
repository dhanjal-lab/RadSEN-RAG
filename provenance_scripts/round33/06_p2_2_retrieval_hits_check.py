#!/usr/bin/env python3
"""
P2.2 Verification: Retrieval Hits with Rebuilt Indices
Reruns retrieval for 2000-character alpha=0.2 and alpha=0.6 configurations
using the rebuilt BM25 index and production FAISS index, and compares per-question hit
vectors against data/retrieval/measured_hits/retrieval_hits_per_question.csv.
"""

import os
import sys
import json
import pickle
import re
import time
import numpy as np
import pandas as pd
import faiss
import torch
from transformers import AutoTokenizer, AutoModel

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("MKL_SERVICE_FORCE_INTEL", "1")

BASE_DIR = os.environ.get("RADSENRAG_WORKSPACE", os.getcwd())
OUT_TABLES_DIR = os.path.join(BASE_DIR, "documentation/pull/round33/tables")
os.makedirs(OUT_TABLES_DIR, exist_ok=True)

QA_PATH = os.path.join(BASE_DIR, "data/benchmark/golden_qa.json")
if not os.path.exists(QA_PATH):
    QA_PATH = os.path.join(BASE_DIR, "documentation/RISK-RAG/data/benchmark/golden_qa.json")

PARQUET_2000 = os.path.join(BASE_DIR, "analysis/01_data/processed/chunks/all_chunks.parquet")
if not os.path.exists(PARQUET_2000):
    PARQUET_2000 = os.path.join(BASE_DIR, "data/corpus/all_chunks.parquet")

BM25_2000 = os.path.join(BASE_DIR, "analysis/02_retrieval/bm25/bm25_index.pkl")
FAISS_2000 = os.path.join(BASE_DIR, "analysis/02_retrieval/bge_base/faiss_index.bin")

MEASURED_HITS_PATH = os.path.join(BASE_DIR, "data/retrieval/measured_hits/retrieval_hits_per_question.csv")
if not os.path.exists(MEASURED_HITS_PATH):
    MEASURED_HITS_PATH = os.path.join(BASE_DIR, "documentation/RISK-RAG/data/retrieval/measured_hits/retrieval_hits_per_question.csv")

BGE_MODEL_NAME = "BAAI/bge-base-en-v1.5"
KS = [1, 5, 10, 20, 50, 100]
TARGET_CONFIGS = ["2000c_single_alpha_0.2", "2000c_single_alpha_0.6"]

def tokenize_text(text):
    return re.findall(r"\w+", str(text).lower())

def min_max_norm(arr):
    if len(arr) == 0:
        return np.array([])
    mi = np.min(arr)
    ma = np.max(arr)
    denom = ma - mi
    if denom > 1e-9:
        return (arr - mi) / denom
    return np.zeros_like(arr)

def main():
    print("=" * 80)
    print("P2.2: RETRIEVAL HIT EQUIVALENCE AUDIT (alpha=0.2 and alpha=0.6)")
    print("=" * 80)

    # 1. Load QA benchmark
    print(f"Loading QA benchmark from: {QA_PATH}")
    with open(QA_PATH, "r", encoding="utf-8") as f:
        qa_data = json.load(f)[:147]
    print(f"Loaded {len(qa_data)} questions.")

    questions = [item["question"] for item in qa_data]
    gold_pmids_list = []
    for item in qa_data:
        pmids = set(item.get("relevant_pmids", []))
        if not pmids:
            for cid in item.get("relevant_chunks", []):
                pmids.add(cid.split("_")[0])
        gold_pmids_list.append(pmids)

    # 2. Compute Query Embeddings with BGE
    print(f"Computing query embeddings for 147 questions with {BGE_MODEL_NAME}...")
    tok = AutoTokenizer.from_pretrained(BGE_MODEL_NAME)
    model = AutoModel.from_pretrained(BGE_MODEL_NAME)
    model.eval()

    batch_size = 16
    all_embs = []
    for b_idx in range(0, len(questions), batch_size):
        b_qs = questions[b_idx : b_idx + batch_size]
        prompt_qs = ["Represent this sentence for searching relevant passages: " + q for q in b_qs]
        inputs = tok(prompt_qs, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs)
            embs = torch.nn.functional.normalize(outputs[0][:, 0], p=2, dim=1).cpu().numpy()
            all_embs.append(embs)
    query_embs = np.vstack(all_embs)
    print(f"Precomputed {len(query_embs)} query embeddings (shape: {query_embs.shape}).")

    # 3. Load Corpus and Indices
    print(f"Loading corpus from: {PARQUET_2000}")
    df_2000 = pd.read_parquet(PARQUET_2000, columns=["chunk_id", "pmid"])
    corpus_pmids = df_2000["pmid"].tolist()
    print(f"Loaded {len(corpus_pmids)} chunks.")

    print(f"Loading BM25 index from: {BM25_2000}")
    with open(BM25_2000, "rb") as f:
        bm25_2000 = pickle.load(f)

    print(f"Loading FAISS index from: {FAISS_2000}")
    faiss_2000 = faiss.read_index(FAISS_2000)

    # 4. Precompute BM25 scores and FAISS searches
    print("Computing BM25 scores for all 147 questions...")
    t0 = time.time()
    bm25_scores = [bm25_2000.get_scores(tokenize_text(q)) for q in questions]
    print(f"Computed BM25 scores in {time.time() - t0:.2f}s.")

    print("Running FAISS search for all 147 questions (depth 200)...")
    dense_scores, dense_indices = faiss_2000.search(query_embs, 200)

    # 5. Run retrieval evaluation for alpha=0.2 and alpha=0.6
    print("\nRunning retrieval evaluation...")
    rebuilt_results = {} # config -> {k: list of hits}

    configs_to_run = [
        ("2000c_single_alpha_0.2", 0.2),
        ("2000c_single_alpha_0.6", 0.6)
    ]

    for cfg_name, alpha in configs_to_run:
        hits_by_k = {k: [] for k in KS}
        for q_idx in range(147):
            gold_p = gold_pmids_list[q_idx]
            b_scores = bm25_scores[q_idx]
            d_scores = dense_scores[q_idx]
            d_indices = dense_indices[q_idx]

            for k in KS:
                cand_k = max(2 * k, 40)
                top_b = np.argsort(b_scores)[::-1][:cand_k]
                di = d_indices[:cand_k]
                ds = d_scores[:cand_k]
                cand = list(set(di) | set(top_b))

                c_b = np.array([b_scores[i] for i in cand])
                d_map = dict(zip(di, ds))
                min_d = np.min(ds) if len(ds) > 0 else 0.0
                c_d = np.array([d_map.get(i, min_d) for i in cand])

                n_b = min_max_norm(c_b)
                n_d = min_max_norm(c_d)

                final_scores = alpha * n_d + (1.0 - alpha) * n_b
                ranked_cand_idx = [cand[i] for i in np.argsort(final_scores)[::-1]]

                if k > len(ranked_cand_idx):
                    more_b = np.argsort(b_scores)[::-1][:k * 2]
                    for idx in more_b:
                        if idx not in ranked_cand_idx:
                            ranked_cand_idx.append(idx)
                        if len(ranked_cand_idx) >= k:
                            break
                retrieved_pmids = [corpus_pmids[i] for i in ranked_cand_idx[:k]]

                gold_in_topk = set(retrieved_pmids) & gold_p
                hit = 1 if len(gold_in_topk) > 0 else 0
                hits_by_k[k].append(hit)
        rebuilt_results[cfg_name] = hits_by_k

    # 6. Compare against measured_hits_path
    print(f"\nComparing against measured hits: {MEASURED_HITS_PATH}")
    measured_df = pd.read_csv(MEASURED_HITS_PATH)

    comparison_records = []
    for cfg_name, alpha in configs_to_run:
        cfg_meas = measured_df[measured_df["config"] == cfg_name]
        for k in KS:
            k_meas = cfg_meas[cfg_meas["k"] == k].sort_values("question_number")
            measured_hits = k_meas["hit"].tolist()
            rebuilt_hits = rebuilt_results[cfg_name][k]

            diff_questions = [
                q_num for q_num, (m_h, r_h) in enumerate(zip(measured_hits, rebuilt_hits), start=1)
                if m_h != r_h
            ]
            n_diff = len(diff_questions)
            meas_recall = np.mean(measured_hits)
            rebuilt_recall = np.mean(rebuilt_hits)

            comparison_records.append({
                "config": cfg_name,
                "k": k,
                "measured_recall": round(float(meas_recall), 4),
                "rebuilt_recall": round(float(rebuilt_recall), 4),
                "num_differing_questions": n_diff,
                "differing_questions": str(diff_questions) if n_diff > 0 else "None",
                "exact_hit_vector_match": (n_diff == 0)
            })

    comp_df = pd.DataFrame(comparison_records)
    out_csv = os.path.join(OUT_TABLES_DIR, "retrieval_hits_equivalence_p2_2.csv")
    comp_df.to_csv(out_csv, index=False)
    print(f"\nSaved retrieval hit comparison to: {out_csv}")
    print(comp_df.to_string(index=False))

if __name__ == "__main__":
    main()
