#!/usr/bin/env python3
"""
Round 29 - Section 3: Multi-Query & Cross-Encoder Real Retrieval Runs
===================================================================
1. Multi-Query Retrieval:
   - Queries Ollama (qwen2.5:7b at http://localhost:11434/, seed 2026, temp 0.01)
     for 3 search rewrites + original for all 147 questions from golden_qa.json.
   - Saves: multiquery_147_rewrites.csv
   - Evaluates hybrid retrieval (alpha=0.2) fused with RRF (and score summation)
     at k in {1, 5, 10, 20, 50, 100}.
   - Saves: multiquery_hits_per_question.csv
2. Cross-Encoder Reranking:
   - Takes top-50 candidate pool from single-query alpha=0.2 retriever.
   - Reranks with BAAI/bge-reranker-base on CPU (batch_size=32).
   - Evaluates at k in {1, 5, 10, 20, 50, 100}.
   - Saves: crossencoder_hits_per_question.csv
3. Cross-Encoder vs 500-char Comparison:
   - Compares vectors against 500c BM25, 500c hybrid alpha=0.6, and historical 46/147.
   - Saves: crossencoder_vs_500c_comparison.csv
4. Paired Contrasts with Bootstrap 95% CIs:
   - Seed 2026, 1,000 resamples, N=147.
   - Multi-Query minus alpha=0.2 at k in {10, 20, 100}.
   - Cross-Encoder minus alpha=0.2 at k in {10, 20, 100}.
   - Saves: multiquery_crossencoder_paired_contrasts.csv
"""

import os
import sys
import json
import re
import time
import pickle
import urllib.request
import faiss
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

# Set environment
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

BASE_DIR = os.environ.get("RADSENRAG_WORKSPACE", ".")
OUT_DIR = os.path.join(BASE_DIR, "documentation/pull/round29")
TABLES_DIR = os.path.join(OUT_DIR, "tables")
CMD_OUT_DIR = os.path.join(OUT_DIR, "command_outputs")
CACHE_DIR = os.path.join(OUT_DIR, "cache")
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(CMD_OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

QA_PATH = os.path.join(BASE_DIR, "release/RISK-RAG/data/benchmark/golden_qa.json")
CHUNKS_PATH = os.path.join(BASE_DIR, "analysis/01_data/processed/chunks/all_chunks.parquet")
BM25_PATH = os.path.join(BASE_DIR, "analysis/02_retrieval/bm25/bm25_index.pkl")
FAISS_PATH = os.path.join(BASE_DIR, "analysis/02_retrieval/bge_base/faiss_index.bin")

OLLAMA_URL = "http://localhost:11434/api/generate"
BGE_MODEL_NAME = "BAAI/bge-base-en-v1.5"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"

KS = [1, 5, 10, 20, 50, 100]

def tokenize_text(text):
    return re.findall(r'\w+', text.lower())

def min_max_norm(scores):
    if len(scores) == 0:
        return scores
    s_min = np.min(scores)
    s_max = np.max(scores)
    if s_max > s_min:
        return (scores - s_min) / (s_max - s_min)
    return np.zeros_like(scores)

def query_ollama_rewrites(question, retries=3):
    prompt = f"""### System:
You are an expert research assistant. Generate 3 different search queries to find scientific papers related to the user's question. Each query should be on a new line.

### User:
{question}

### Assistant:
"""
    payload = {
        "model": "qwen2.5:7b",
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.01,
            "seed": 2026
        }
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=data, headers={"Content-Type": "application/json"})
    
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                res_obj = json.loads(resp.read().decode("utf-8"))
                text = res_obj.get("response", "").strip()
                lines = [l.strip() for l in text.split("\n") if l.strip()]
                cleaned = []
                for l in lines:
                    c = re.sub(r'^\s*(\d+[\.\)]\s*|[\*\-\•]\s*)', '', l).strip().strip('"\'')
                    if c:
                        cleaned.append(c)
                rewrites = cleaned[:3]
                while len(rewrites) < 3:
                    rewrites.append(question)
                return rewrites
        except Exception as e:
            if attempt == retries - 1:
                print(f"Warning: Ollama failed for query '{question[:30]}': {e}. Using fallback copies.")
                return [question, question, question]
            time.sleep(1.0)

def main():
    print("=" * 80)
    print("ROUND 29 - SECTION 3: MULTI-QUERY & CROSS-ENCODER REAL RUNS")
    print("=" * 80)

    # 1. Load QA data
    print("\n[Step 1] Loading golden QA benchmark...")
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

    # 2. Multi-Query Expansion via Ollama
    rewrites_cache_path = os.path.join(CACHE_DIR, "multiquery_147_rewrites.pkl")
    rewrites_csv_path = os.path.join(TABLES_DIR, "multiquery_147_rewrites.csv")

    if os.path.exists(rewrites_cache_path):
        print(f"\n[Step 2] Loading cached rewrites from {rewrites_cache_path}...")
        with open(rewrites_cache_path, "rb") as f:
            all_rewrites = pickle.load(f)
    else:
        print("\n[Step 2] Generating 3 rewrites per question via Ollama (qwen2.5:7b, seed 2026, temp 0.01)...")
        t0 = time.time()
        all_rewrites = []
        rewrites_rows = []
        for q_idx, q in enumerate(questions):
            rws = query_ollama_rewrites(q)
            all_rewrites.append(rws)
            rewrites_rows.append({
                "question_number": q_idx + 1,
                "original_query": q,
                "rewrite_1": rws[0],
                "rewrite_2": rws[1],
                "rewrite_3": rws[2]
            })
            if (q_idx + 1) % 25 == 0 or q_idx == len(questions) - 1:
                print(f"  Generated rewrites for {q_idx + 1}/{len(questions)} questions ({time.time() - t0:.1f}s)...")
        
        with open(rewrites_cache_path, "wb") as f:
            pickle.dump(all_rewrites, f)
        
        df_rewrites = pd.DataFrame(rewrites_rows)
        df_rewrites.to_csv(rewrites_csv_path, index=False)
        print(f"Saved rewrites to {rewrites_csv_path} (N={len(df_rewrites)}).")

    # Ensure CSV is saved even if loaded from cache
    if not os.path.exists(rewrites_csv_path):
        rewrites_rows = []
        for q_idx, q in enumerate(questions):
            rws = all_rewrites[q_idx]
            rewrites_rows.append({
                "question_number": q_idx + 1,
                "original_query": q,
                "rewrite_1": rws[0],
                "rewrite_2": rws[1],
                "rewrite_3": rws[2]
            })
        pd.DataFrame(rewrites_rows).to_csv(rewrites_csv_path, index=False)
        print(f"Saved rewrites to {rewrites_csv_path}.")

    # 3. Load 2000c Index and Corpus
    print("\n[Step 3] Loading chunks, BM25, and FAISS indices...")
    chunks_df = pd.read_parquet(CHUNKS_PATH)
    corpus_pmids = chunks_df["pmid"].astype(str).tolist()
    corpus_texts = chunks_df["text"].tolist()
    print(f"  Loaded {len(chunks_df)} chunks.")

    with open(BM25_PATH, "rb") as f:
        bm25_2000 = pickle.load(f)
    print(f"  Loaded BM25 index: corpus_size={bm25_2000.corpus_size}")

    faiss_2000 = faiss.read_index(FAISS_PATH)
    print(f"  Loaded FAISS index: ntotal={faiss_2000.ntotal}")

    # 4. Dense Embeddings for Multi-Query
    print("\n[Step 4] Encoding queries for Multi-Query (1 original + 3 rewrites per question = 588 queries)...")
    flattened_queries = []
    query_map = [] # (q_idx, rewrite_idx)
    for q_idx in range(len(questions)):
        flattened_queries.append(questions[q_idx])
        query_map.append((q_idx, 0))
        for r_idx, r_text in enumerate(all_rewrites[q_idx]):
            flattened_queries.append(r_text)
            query_map.append((q_idx, r_idx + 1))

    bge_tok = AutoTokenizer.from_pretrained(BGE_MODEL_NAME, local_files_only=True)
    bge_mod = AutoModel.from_pretrained(BGE_MODEL_NAME, local_files_only=True).to("cpu")
    bge_mod.eval()

    flat_embs_cache = os.path.join(CACHE_DIR, "multiquery_588_embs.npy")
    if os.path.exists(flat_embs_cache):
        print(f"  Loading cached embeddings from {flat_embs_cache}...")
        flat_embs = np.load(flat_embs_cache)
    else:
        t0 = time.time()
        batch_size = 16
        flat_embs_list = []
        for b_idx in range(0, len(flattened_queries), batch_size):
            b_texts = ["Represent this sentence for searching relevant passages: " + q for q in flattened_queries[b_idx:b_idx+batch_size]]
            inputs = bge_tok(b_texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
            with torch.no_grad():
                out = bge_mod(**inputs)[0][:, 0]
                out = torch.nn.functional.normalize(out, p=2, dim=1)
                flat_embs_list.append(out.cpu().numpy())
        flat_embs = np.vstack(flat_embs_list).astype(np.float32)
        np.save(flat_embs_cache, flat_embs)
        print(f"  Computed 588 embeddings in {time.time() - t0:.2f}s.")

    # 5. Search for each of the 588 queries (FAISS + BM25)
    print("\n[Step 5] Searching FAISS & BM25 for all 588 queries (pool depth 50)...")
    mq_dense_scores, mq_dense_indices = faiss_2000.search(flat_embs, 50)

    # BM25 scores cache
    bm25_588_cache = os.path.join(CACHE_DIR, "multiquery_588_bm25.pkl")
    if os.path.exists(bm25_588_cache):
        with open(bm25_588_cache, "rb") as f:
            mq_bm25_scores = pickle.load(f)
    else:
        t0 = time.time()
        mq_bm25_scores = [bm25_2000.get_scores(tokenize_text(q)) for q in flattened_queries]
        with open(bm25_588_cache, "wb") as f:
            pickle.dump(mq_bm25_scores, f)
        print(f"  Precomputed 588 BM25 scores in {time.time() - t0:.2f}s.")

    # 6. Multi-Query Fusion (alpha=0.2, RRF and SumScore)
    print("\n[Step 6] Fusing Multi-Query results (alpha=0.2, RRF and SumScore)...")
    # For each question, we have 4 queries: indices 4*q_idx + 0, 1, 2, 3
    mq_rrf_hits_by_k = {k: [] for k in KS}
    mq_sum_hits_by_k = {k: [] for k in KS}
    mq_rrf_rows = []
    mq_sum_rows = []

    for q_idx in range(len(questions)):
        gold_p = gold_pmids_list[q_idx]
        
        # Collect candidate chunks across the 4 queries
        rrf_scores = {}
        sum_scores = {}
        
        for v in range(4):
            flat_idx = q_idx * 4 + v
            d_scores = mq_dense_scores[flat_idx]
            d_indices = mq_dense_indices[flat_idx]
            b_scores = mq_bm25_scores[flat_idx]
            
            top_b = np.argsort(b_scores)[::-1][:50]
            cand = list(set(d_indices[:50]) | set(top_b))
            cand = [i for i in cand if i != -1]
            
            c_b = np.array([b_scores[i] for i in cand])
            d_map = dict(zip(d_indices[:50], d_scores[:50]))
            min_d = np.min(d_scores[:50]) if len(d_scores[:50]) > 0 else 0.0
            c_d = np.array([d_map.get(i, min_d) for i in cand])
            
            n_b = min_max_norm(c_b)
            n_d = min_max_norm(c_d)
            hybrid_scores = 0.2 * n_d + 0.8 * n_b
            
            # Rank candidates 1..N for this query
            ranked_order = np.argsort(hybrid_scores)[::-1]
            for rank_0, c_i in enumerate(ranked_order):
                chunk_id = cand[c_i]
                rank_1 = rank_0 + 1
                rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + (1.0 / (60.0 + rank_1))
                sum_scores[chunk_id] = sum_scores.get(chunk_id, 0.0) + hybrid_scores[c_i]

        # Sort combined chunks
        ranked_rrf_chunks = [c for c, _ in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)]
        ranked_sum_chunks = [c for c, _ in sorted(sum_scores.items(), key=lambda x: x[1], reverse=True)]

        for k in KS:
            # RRF
            top_rrf = ranked_rrf_chunks[:k]
            retrieved_pmids_rrf = set(corpus_pmids[c] for c in top_rrf)
            overlap_rrf = retrieved_pmids_rrf.intersection(gold_p)
            hit_rrf = 1 if len(overlap_rrf) > 0 else 0
            mq_rrf_hits_by_k[k].append(hit_rrf)
            mq_rrf_rows.append({
                "config": "2000c_multiquery_rrf_alpha_0.2",
                "question_number": q_idx + 1,
                "k": k,
                "hit": hit_rrf,
                "n_gold_papers_in_topk": len(overlap_rrf)
            })

            # SumScore
            top_sum = ranked_sum_chunks[:k]
            retrieved_pmids_sum = set(corpus_pmids[c] for c in top_sum)
            overlap_sum = retrieved_pmids_sum.intersection(gold_p)
            hit_sum = 1 if len(overlap_sum) > 0 else 0
            mq_sum_hits_by_k[k].append(hit_sum)
            mq_sum_rows.append({
                "config": "2000c_multiquery_sum_alpha_0.2",
                "question_number": q_idx + 1,
                "k": k,
                "hit": hit_sum,
                "n_gold_papers_in_topk": len(overlap_sum)
            })

    # Save Multi-Query hits CSV (RRF)
    df_mq_rrf = pd.DataFrame(mq_rrf_rows)
    mq_hits_csv_path = os.path.join(TABLES_DIR, "multiquery_hits_per_question.csv")
    df_mq_rrf.to_csv(mq_hits_csv_path, index=False)
    print(f"Saved Multi-Query RRF hits to {mq_hits_csv_path}.")

    print("\n--- Multi-Query Real Retrieval Results (N=147) ---")
    for k in KS:
        n_hits_rrf = sum(mq_rrf_hits_by_k[k])
        n_hits_sum = sum(mq_sum_hits_by_k[k])
        print(f"  k={k:3d}: RRF R@{k} = {n_hits_rrf/147:.4f} ({n_hits_rrf}/147) | SumScore R@{k} = {n_hits_sum/147:.4f} ({n_hits_sum}/147)")

    # 7. Cross-Encoder Reranking
    print("\n[Step 7] Running Cross-Encoder (BAAI/bge-reranker-base) on top-50 candidates from alpha=0.2...")
    reranker_tok = AutoTokenizer.from_pretrained(RERANKER_MODEL_NAME, local_files_only=True)
    reranker_mod = AutoModelForSequenceClassification.from_pretrained(RERANKER_MODEL_NAME, local_files_only=True).to("cpu")
    reranker_mod.eval()

    # Pre-obtain top-50 candidates from single-query alpha=0.2
    # Load Round 28 or compute exact top-50 single-query alpha=0.2 candidates
    ce_hits_by_k = {k: [] for k in KS}
    ce_rows = []
    
    t0 = time.time()
    for q_idx in range(len(questions)):
        q = questions[q_idx]
        gold_p = gold_pmids_list[q_idx]
        
        # Single-query query_idx is flat_idx 4*q_idx + 0
        flat_idx = q_idx * 4
        d_scores = mq_dense_scores[flat_idx]
        d_indices = mq_dense_indices[flat_idx]
        b_scores = mq_bm25_scores[flat_idx]
        
        # Retrieve top 50 candidates from single-query alpha=0.2
        cand_k = 50
        top_b = np.argsort(b_scores)[::-1][:cand_k]
        di = d_indices[:cand_k]
        ds = d_scores[:cand_k]
        cand = list(set(di) | set(top_b))
        cand = [i for i in cand if i != -1]
        
        c_b = np.array([b_scores[i] for i in cand])
        d_map = dict(zip(di, ds))
        min_d = np.min(ds) if len(ds) > 0 else 0.0
        c_d = np.array([d_map.get(i, min_d) for i in cand])
        
        n_b = min_max_norm(c_b)
        n_d = min_max_norm(c_d)
        hybrid_scores = 0.2 * n_d + 0.8 * n_b
        ranked_cand_idx = [cand[i] for i in np.argsort(hybrid_scores)[::-1][:50]]
        
        # Cross-Encoder inference for these 50 pairs
        cand_texts = [corpus_texts[idx] for idx in ranked_cand_idx]
        pairs = [[q, doc] for doc in cand_texts]
        
        ce_scores = []
        batch_size = 32
        for b_start in range(0, len(pairs), batch_size):
            b_pairs = pairs[b_start : b_start + batch_size]
            inputs = reranker_tok(b_pairs, padding=True, truncation=True, max_length=512, return_tensors="pt")
            with torch.no_grad():
                out = reranker_mod(**inputs).logits.view(-1).float().cpu().numpy()
                ce_scores.extend(out)
                
        # Sort candidates by Cross-Encoder score descending
        ranked_ce_indices = [ranked_cand_idx[i] for i in np.argsort(ce_scores)[::-1]]
        
        for k in KS:
            top_k_indices = ranked_ce_indices[:k]
            retrieved_pmids = set(corpus_pmids[c] for c in top_k_indices)
            overlap = retrieved_pmids.intersection(gold_p)
            hit = 1 if len(overlap) > 0 else 0
            ce_hits_by_k[k].append(hit)
            ce_rows.append({
                "config": "2000c_crossencoder_bge_alpha_0.2",
                "question_number": q_idx + 1,
                "k": k,
                "hit": hit,
                "n_gold_papers_in_topk": len(overlap)
            })

        if (q_idx + 1) % 25 == 0 or q_idx == len(questions) - 1:
            print(f"  Reranked {q_idx + 1}/{len(questions)} questions ({time.time() - t0:.1f}s)...")

    # Save Cross-Encoder hits CSV
    df_ce = pd.DataFrame(ce_rows)
    ce_hits_csv_path = os.path.join(TABLES_DIR, "crossencoder_hits_per_question.csv")
    df_ce.to_csv(ce_hits_csv_path, index=False)
    print(f"Saved Cross-Encoder hits to {ce_hits_csv_path}.")

    print("\n--- Cross-Encoder Real Retrieval Results (N=147) ---")
    for k in KS:
        n_hits = sum(ce_hits_by_k[k])
        print(f"  k={k:3d}: Cross-Encoder R@{k} = {n_hits/147:.4f} ({n_hits}/147)")

    # 8. Cross-Encoder vs 500-char Comparison
    print("\n[Step 8] Auditing Cross-Encoder vs 500-char Comparison...")
    # Load Round 28 hits
    r28_hits_path = os.path.join(BASE_DIR, "documentation/pull/round28/tables/retrieval_hits_per_question_real.csv")
    df_r28 = pd.read_csv(r28_hits_path)
    
    # Extract Round 28 500c BM25 at k=10
    r28_500c_bm25_k10 = df_r28[(df_r28["config"] == "500c_bm25_only") & (df_r28["k"] == 10)].sort_values("question_number")["hit"].tolist()
    # Extract Round 28 500c hybrid alpha=0.6 at k=10
    r28_500c_hyb_k10 = df_r28[(df_r28["config"] == "500c_hybrid_alpha_0.6") & (df_r28["k"] == 10)].sort_values("question_number")["hit"].tolist()
    # Extract Round 28 2000c alpha=0.2 at k=10
    r28_2000c_a02_k10 = df_r28[(df_r28["config"] == "2000c_single_alpha_0.2") & (df_r28["k"] == 10)].sort_values("question_number")["hit"].tolist()

    ce_k10 = ce_hits_by_k[10]
    mq_k10 = mq_rrf_hits_by_k[10]

    comp_rows = []
    for q_idx in range(len(questions)):
        c_ce = ce_k10[q_idx]
        c_500bm25 = r28_500c_bm25_k10[q_idx]
        c_500hyb = r28_500c_hyb_k10[q_idx]
        c_2000a02 = r28_2000c_a02_k10[q_idx]
        c_mq = mq_k10[q_idx]
        comp_rows.append({
            "question_number": q_idx + 1,
            "cross_encoder_k10": c_ce,
            "r28_500c_bm25_k10": c_500bm25,
            "diff_ce_vs_500bm25": c_ce - c_500bm25,
            "r28_500c_hybrid_k10": c_500hyb,
            "diff_ce_vs_500hyb": c_ce - c_500hyb,
            "r28_2000c_alpha02_k10": c_2000a02,
            "diff_ce_vs_2000a02": c_ce - c_2000a02,
            "multiquery_rrf_k10": c_mq,
            "diff_mq_vs_2000a02": c_mq - c_2000a02
        })
    df_comp = pd.DataFrame(comp_rows)
    comp_csv_path = os.path.join(TABLES_DIR, "crossencoder_vs_500c_comparison.csv")
    df_comp.to_csv(comp_csv_path, index=False)
    print(f"Saved side-by-side comparison to {comp_csv_path}.")

    n_diff_ce_500bm25 = sum(1 for r in comp_rows if r["diff_ce_vs_500bm25"] != 0)
    print(f"Questions differing between Cross-Encoder k=10 ({sum(ce_k10)}/147) and Round 28 500c BM25 ({sum(r28_500c_bm25_k10)}/147): {n_diff_ce_500bm25}")

    # 9. Paired Contrasts with Bootstrap 95% CIs
    print("\n[Step 9] Computing paired contrasts with bootstrap 95% CIs (seed 2026, 1000 resamples)...")
    np.random.seed(2026)
    n_resamples = 1000
    eval_ks = [10, 20, 100]

    contrast_rows = []

    for k in eval_ks:
        base_hits = df_r28[(df_r28["config"] == "2000c_single_alpha_0.2") & (df_r28["k"] == k)].sort_values("question_number")["hit"].to_numpy()
        mq_hits = np.array(mq_rrf_hits_by_k[k])
        ce_hits = np.array(ce_hits_by_k[k])

        # Contrast 1: Multi-Query minus alpha=0.2
        diff_mq = mq_hits - base_hits
        mean_diff_mq = float(np.mean(diff_mq))
        n10_mq = int(np.sum((mq_hits == 1) & (base_hits == 0)))
        n01_mq = int(np.sum((mq_hits == 0) & (base_hits == 1)))
        
        # Bootstrap CI
        boot_diffs_mq = []
        for _ in range(n_resamples):
            indices = np.random.randint(0, len(diff_mq), len(diff_mq))
            boot_diffs_mq.append(np.mean(diff_mq[indices]))
        ci_lower_mq = float(np.percentile(boot_diffs_mq, 2.5))
        ci_upper_mq = float(np.percentile(boot_diffs_mq, 97.5))

        contrast_rows.append({
            "contrast": "Multi-Query (RRF) - Single-Query (alpha=0.2)",
            "k": k,
            "mean_baseline": float(np.mean(base_hits)),
            "mean_treatment": float(np.mean(mq_hits)),
            "mean_difference": mean_diff_mq,
            "ci_lower_95": ci_lower_mq,
            "ci_upper_95": ci_upper_mq,
            "discordant_n10": n10_mq,
            "discordant_n01": n01_mq,
            "n_questions": 147
        })

        # Contrast 2: Cross-Encoder minus alpha=0.2
        diff_ce = ce_hits - base_hits
        mean_diff_ce = float(np.mean(diff_ce))
        n10_ce = int(np.sum((ce_hits == 1) & (base_hits == 0)))
        n01_ce = int(np.sum((ce_hits == 0) & (base_hits == 1)))

        boot_diffs_ce = []
        for _ in range(n_resamples):
            indices = np.random.randint(0, len(diff_ce), len(diff_ce))
            boot_diffs_ce.append(np.mean(diff_ce[indices]))
        ci_lower_ce = float(np.percentile(boot_diffs_ce, 2.5))
        ci_upper_ce = float(np.percentile(boot_diffs_ce, 97.5))

        contrast_rows.append({
            "contrast": "Cross-Encoder (BGE) - Single-Query (alpha=0.2)",
            "k": k,
            "mean_baseline": float(np.mean(base_hits)),
            "mean_treatment": float(np.mean(ce_hits)),
            "mean_difference": mean_diff_ce,
            "ci_lower_95": ci_lower_ce,
            "ci_upper_95": ci_upper_ce,
            "discordant_n10": n10_ce,
            "discordant_n01": n01_ce,
            "n_questions": 147
        })

    df_contrasts = pd.DataFrame(contrast_rows)
    contrasts_csv_path = os.path.join(TABLES_DIR, "multiquery_crossencoder_paired_contrasts.csv")
    df_contrasts.to_csv(contrasts_csv_path, index=False)
    print(f"Saved paired contrasts to {contrasts_csv_path}.")
    print("\n--- Paired Contrasts Table ---")
    print(df_contrasts.to_string(index=False))

    print("\n" + "=" * 80)
    print("SECTION 3 COMPLETED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    main()
