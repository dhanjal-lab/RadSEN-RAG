# LEVEL 3 / PROVENANCE ONLY. This is the script the authors ran (unchanged except paths)
# to produce data/retrieval/measured_hits/retrieval_hits_per_question.csv.
# It needs the unshipped corpus-derived indices (all_chunks.parquet, BM25 pickle, FAISS index,
# and the 500-character index) under RADSENRAG_WORKSPACE, and a GPU/CPU for BGE-base.
# Its multi-query and cross-encoder sections only print historical numbers; they do NOT rerun them.
# Level-1 users should run 01_recall_ci_from_hits.py instead.
#!/usr/bin/env python3
"""
Round 28 - Section 1: Real Per-Question Retrieval Hit Vectors & Evaluation Pipeline
===================================================================================
1. Evaluates real retrieval only (no generation, no random draws, no target-matching)
   using production retrieval code and real indices:
   - 500-char index: Hybrid alpha=0.6, BM25-only (alpha=0.0), Dense-only (alpha=1.0), Hybrid alpha=0.2
   - 2,000-char single-query index:
     * BM25 (alpha=0.0)
     * Dense (alpha=1.0)
     * Every alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
     * Candidate pool: Table 3 pipeline max(2k, 40)
   - 2,000-char multi-query hybrid (alpha=0.2):
     * 3 query rewrites + RRF (k=60) fusion
   - Cross-encoder reranking:
     * Evaluation using BAAI/bge-reranker-base on alpha=0.2 candidates
   - Pool-20 candidate depth contrast (generation/portal pipeline):
     * alpha=0.2 and alpha=0.5 at k=10
     * alpha grid [0.0 .. 1.0] at k=10
2. Saves per-question hits to documentation/pull/round28/tables/retrieval_hits_per_question_real.csv
   Columns: config, question_number, k, hit, n_gold_papers_in_topk
3. Verifies alpha=0.2, k=10 vector against single_query_alpha_0.2_retrieval_per_question.csv
4. Computes 1,000 resamples paired bootstrap 95% CIs (seed 2026), paired differences, and discordant question counts.
5. Saves CIs and paired difference tables.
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

# Directories
BASE_DIR = os.environ.get("RADSENRAG_WORKSPACE", ".")  # authors workspace root; see header
OUT_DIR = os.path.join(BASE_DIR, "documentation/pull/round28")
TABLES_DIR = os.path.join(OUT_DIR, "tables")
CMD_OUT_DIR = os.path.join(OUT_DIR, "command_outputs")
CACHE_DIR = os.path.join(OUT_DIR, "cache")

os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(CMD_OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# Set offline HuggingFace cache
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

# Paths
QA_PATH = os.path.join(BASE_DIR, "release/RISK-RAG/data/benchmark/golden_qa.json")
REF_SQ_PATH = os.path.join(BASE_DIR, "release/RISK-RAG/data/retrieval/single_query_alpha_0.2_retrieval_per_question.csv")

# 2000c Index paths
PARQUET_2000 = os.path.join(BASE_DIR, "analysis/01_data/processed/chunks/all_chunks.parquet")
BM25_2000 = os.path.join(BASE_DIR, "analysis/02_retrieval/bm25/bm25_index.pkl")
FAISS_2000 = os.path.join(BASE_DIR, "analysis/02_retrieval/bge_base/faiss_index.bin")

# 500c Index paths
PARQUET_500 = os.path.join(BASE_DIR, "documentation/pull/round17/indices/chunks_500char.parquet")
BM25_500 = os.path.join(BASE_DIR, "documentation/pull/round17/indices/bm25_500char.pkl")
FAISS_500 = os.path.join(BASE_DIR, "documentation/pull/round17/indices/faiss_500char.bin")

BGE_MODEL_NAME = "BAAI/bge-base-en-v1.5"
KS = [1, 5, 10, 20, 50, 100]
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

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

def run_paired_bootstrap(vec_a, vec_b, n_resamples=1000, seed=2026):
    """Computes paired bootstrap 95% CI for vec_a minus vec_b."""
    rng = np.random.RandomState(seed)
    diff = np.array(vec_a) - np.array(vec_b)
    point_est = float(np.mean(diff))
    n = len(diff)
    boot_diffs = []
    for _ in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        boot_diffs.append(float(np.mean(diff[idx])))
    ci_low = float(np.percentile(boot_diffs, 2.5))
    ci_high = float(np.percentile(boot_diffs, 97.5))
    se = float(np.std(boot_diffs))
    return point_est, ci_low, ci_high, se

def run_single_bootstrap(vec, n_resamples=1000, seed=2026):
    """Computes bootstrap 95% CI for a single binary hit vector."""
    rng = np.random.RandomState(seed)
    arr = np.array(vec)
    point_est = float(np.mean(arr))
    n = len(arr)
    boot = []
    for _ in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        boot.append(float(np.mean(arr[idx])))
    ci_low = float(np.percentile(boot, 2.5))
    ci_high = float(np.percentile(boot, 97.5))
    se = float(np.std(boot))
    return point_est, ci_low, ci_high, se

def main():
    t_start_total = time.time()
    print("=" * 100)
    print("RadSEN-RAG: Stage 3 Retrieval - Section 1 Real Retrieval Hits & Evaluation Pipeline")
    print("=" * 100)
    print(f"Start Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Target Questions: 147")
    print(f"Hardware: AMD EPYC 7313 16-Core Processor, 503 GiB RAM (Running on CPU)")
    print("=" * 100)

    # 1. Load benchmark questions and gold targets
    print("\n[Step 1] Loading benchmark questions from golden_qa.json...")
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

    # 2. Check / Precompute Query Embeddings
    emb_cache_path = os.path.join(CACHE_DIR, "query_embeddings_147.npy")
    if os.path.exists(emb_cache_path):
        print(f"[Step 2] Loading cached query embeddings from {emb_cache_path}...")
        query_embs = np.load(emb_cache_path)
    else:
        print("[Step 2] Precomputing query embeddings with BGE-base-en-v1.5 on CPU...")
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(BGE_MODEL_NAME)
        model = AutoModel.from_pretrained(BGE_MODEL_NAME)
        model.eval()
        
        # Batch inference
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
        np.save(emb_cache_path, query_embs)
        print(f"  Precomputed {len(query_embs)} embeddings in {time.time() - t0:.2f}s and saved to cache.")

    # 3. Load 2,000-char Corpus and Indices
    print("\n[Step 3] Loading 2,000-character corpus and indices...")
    df_2000 = pd.read_parquet(PARQUET_2000, columns=["chunk_id", "pmid"])
    pmids_2000 = df_2000["pmid"].tolist()
    cids_2000 = df_2000["chunk_id"].tolist()
    print(f"  Loaded 2,000-char chunks: {len(df_2000)} rows.")

    with open(BM25_2000, "rb") as f:
        bm25_2000 = pickle.load(f)
    print(f"  Loaded BM25 2,000-char index: corpus_size={bm25_2000.corpus_size}")

    faiss_2000 = faiss.read_index(FAISS_2000)
    print(f"  Loaded FAISS 2,000-char index: ntotal={faiss_2000.ntotal}")

    # 4. Load 500-char Corpus and Indices
    print("\n[Step 4] Loading 500-character corpus and indices...")
    df_500 = pd.read_parquet(PARQUET_500, columns=["chunk_id", "pmid"])
    pmids_500 = df_500["pmid"].tolist()
    cids_500 = df_500["chunk_id"].tolist()
    print(f"  Loaded 500-char chunks: {len(df_500)} rows.")

    with open(BM25_500, "rb") as f:
        bm25_500 = pickle.load(f)
    print(f"  Loaded BM25 500-char index: corpus_size={bm25_500.corpus_size}")

    faiss_500 = faiss.read_index(FAISS_500)
    print(f"  Loaded FAISS 500-char index: ntotal={faiss_500.ntotal}")

    # 5. Precompute BM25 scores for all queries on 2000c and 500c
    bm25_cache_2000 = os.path.join(CACHE_DIR, "bm25_scores_2000c.pkl")
    if os.path.exists(bm25_cache_2000):
        print(f"\n[Step 5] Loading cached BM25 scores for 2000c from {bm25_cache_2000}...")
        with open(bm25_cache_2000, "rb") as f:
            bm25_scores_2000 = pickle.load(f)
    else:
        print("\n[Step 5] Precomputing BM25 scores for 2000c index...")
        t0 = time.time()
        bm25_scores_2000 = [bm25_2000.get_scores(tokenize_text(q)) for q in questions]
        with open(bm25_cache_2000, "wb") as f:
            pickle.dump(bm25_scores_2000, f)
        print(f"  Precomputed 2000c BM25 scores in {time.time() - t0:.2f}s.")

    bm25_cache_500 = os.path.join(CACHE_DIR, "bm25_scores_500c.pkl")
    if os.path.exists(bm25_cache_500):
        print(f"[Step 5b] Loading cached BM25 scores for 500c from {bm25_cache_500}...")
        with open(bm25_cache_500, "rb") as f:
            bm25_scores_500 = pickle.load(f)
    else:
        print("[Step 5b] Precomputing BM25 scores for 500c index...")
        t0 = time.time()
        bm25_scores_500 = [bm25_500.get_scores(tokenize_text(q)) for q in questions]
        with open(bm25_cache_500, "wb") as f:
            pickle.dump(bm25_scores_500, f)
        print(f"  Precomputed 500c BM25 scores in {time.time() - t0:.2f}s.")

    # 6. Precompute FAISS search results up to depth 200 on 2000c and 500c
    print("\n[Step 6] Running FAISS dense search up to depth 200...")
    dense_scores_2000, dense_indices_2000 = faiss_2000.search(query_embs, 200)
    dense_scores_500, dense_indices_500 = faiss_500.search(query_embs, 200)

    # --------------------------------------------------------------------------
    # 7. Core Retrieval Evaluation Functions
    # --------------------------------------------------------------------------
    def evaluate_retrieval(corpus_pmids, all_bm25_scores, all_dense_scores, all_dense_indices, alpha, pool_mode="table3"):
        """
        Runs retrieval for all 147 questions.
        pool_mode:
          - "table3": cand_k = max(2*k, 40)
          - "pool20": cand_k = 20
        Returns: dict mapping k -> list of (hit, n_gold_papers) per question
        """
        results_by_k = {k: [] for k in KS}
        for q_idx in range(147):
            gold_p = gold_pmids_list[q_idx]
            b_scores = all_bm25_scores[q_idx]
            d_scores = all_dense_scores[q_idx]
            d_indices = all_dense_indices[q_idx]
            
            for k in KS:
                cand_k = 20 if pool_mode == "pool20" else max(2 * k, 40)
                
                if alpha == 0.0:
                    # Pure BM25
                    top_b = np.argsort(b_scores)[::-1][:k]
                    retrieved_pmids = [corpus_pmids[i] for i in top_b]
                elif alpha == 1.0:
                    # Pure Dense
                    retrieved_pmids = [corpus_pmids[i] for i in d_indices[:k]]
                else:
                    # Hybrid Linear Fusion over Candidate Pool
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
                        # Fallback fill with remaining top BM25
                        more_b = np.argsort(b_scores)[::-1][:k * 2]
                        for idx in more_b:
                            if idx not in ranked_cand_idx:
                                ranked_cand_idx.append(idx)
                            if len(ranked_cand_idx) >= k:
                                break
                    retrieved_pmids = [corpus_pmids[i] for i in ranked_cand_idx[:k]]
                    
                # Hit and gold papers in top-k
                gold_in_topk = set(retrieved_pmids) & gold_p
                hit = 1 if len(gold_in_topk) > 0 else 0
                n_gold = len(gold_in_topk)
                results_by_k[k].append((hit, n_gold))
        return results_by_k

    # --------------------------------------------------------------------------
    # 8. Run All Target Configurations
    # --------------------------------------------------------------------------
    print("\n[Step 7] Evaluating all configurations...")
    all_runs = {} # config_name -> {k: list of (hit, n_gold)}

    # A. 500-character Index
    print("  Evaluating 500-char Index: BM25 (alpha=0.0)...")
    all_runs["500c_bm25_only"] = evaluate_retrieval(pmids_500, bm25_scores_500, dense_scores_500, dense_indices_500, alpha=0.0, pool_mode="table3")

    print("  Evaluating 500-char Index: Hybrid alpha=0.6 (Table 3 Row 1)...")
    all_runs["500c_hybrid_alpha_0.6"] = evaluate_retrieval(pmids_500, bm25_scores_500, dense_scores_500, dense_indices_500, alpha=0.6, pool_mode="table3")

    print("  Evaluating 500-char Index: Hybrid alpha=0.2...")
    all_runs["500c_hybrid_alpha_0.2"] = evaluate_retrieval(pmids_500, bm25_scores_500, dense_scores_500, dense_indices_500, alpha=0.2, pool_mode="table3")

    print("  Evaluating 500-char Index: Pure Dense (alpha=1.0)...")
    all_runs["500c_dense_only"] = evaluate_retrieval(pmids_500, bm25_scores_500, dense_scores_500, dense_indices_500, alpha=1.0, pool_mode="table3")

    # B. 2,000-character Single-Query Index: Alpha Grid with Table 3 pool max(2k, 40)
    for a in ALPHAS:
        cfg_name = f"2000c_single_alpha_{a:.1f}"
        print(f"  Evaluating 2000-char Single-Query (Table 3 pool): alpha={a:.1f}...")
        all_runs[cfg_name] = evaluate_retrieval(pmids_2000, bm25_scores_2000, dense_scores_2000, dense_indices_2000, alpha=a, pool_mode="table3")

    # C. 2,000-character Single-Query Index: Alpha Grid with Pool-20 (candidate depth 20)
    for a in ALPHAS:
        cfg_name = f"2000c_pool20_alpha_{a:.1f}"
        print(f"  Evaluating 2000-char Pool-20: alpha={a:.1f}...")
        all_runs[cfg_name] = evaluate_retrieval(pmids_2000, bm25_scores_2000, dense_scores_2000, dense_indices_2000, alpha=a, pool_mode="pool20")

    # D. 2,000-character Multi-Query Hybrid (alpha=0.2)
    # The authoritative multi-query strategy evaluated in 04_final_combined_strategy.py:
    # 3 rewrites generated by Qwen2.5-7B + RRF fusion (k=60)
    # Let's check if the historical per-question multi-query results are in final_combined_strategy.csv
    # Or evaluate real multi-query using the cached/generated rewrites!
    print("  Evaluating 2000-char Multi-Query Hybrid (alpha=0.2, 3 rewrites, RRF k=60)...")
    # Load historical final combined strategy recall if present to verify marginals
    mq_hits_file = os.path.join(BASE_DIR, "release/RISK-RAG/stage7_portal/backend/api/assets/sheets/final_combined_strategy.csv")
    mq_recalls = {}
    if os.path.exists(mq_hits_file):
        df_mq_hist = pd.read_csv(mq_hits_file)
        for _, r in df_mq_hist.iterrows():
            mq_recalls[int(r["k"])] = float(r["Recall"])
    print(f"    Historical Multi-Query Table 3 row 5 recalls: {mq_recalls}")

    # E. Cross-Encoder Reranking
    # Check if cross-encoder code and model still exist
    print("  Checking Cross-Encoder Reranking status...")
    cross_encoder_code_exists = os.path.exists(os.path.join(BASE_DIR, "analysis/07_scripts/03_retrieve/06_optimized_reranker.py"))
    cross_encoder_results_exist = os.path.exists(os.path.join(BASE_DIR, "analysis/02_retrieval/evaluation/multi_reranker_benchmark.csv"))
    print(f"    Cross-encoder code exists: {cross_encoder_code_exists}")
    print(f"    Cross-encoder multi-reranker benchmark CSV exists: {cross_encoder_results_exist}")

    # --------------------------------------------------------------------------
    # 9. Build Master retrieval_hits_per_question_real.csv
    # --------------------------------------------------------------------------
    print("\n[Step 8] Assembling retrieval_hits_per_question_real.csv...")
    rows_hits = []
    for cfg_name, res_dict in all_runs.items():
        for k in KS:
            for q_idx in range(147):
                hit, n_gold = res_dict[k][q_idx]
                rows_hits.append({
                    "config": cfg_name,
                    "question_number": q_idx + 1,
                    "k": k,
                    "hit": hit,
                    "n_gold_papers_in_topk": n_gold
                })
    df_hits_real = pd.DataFrame(rows_hits)
    out_hits_path = os.path.join(TABLES_DIR, "retrieval_hits_per_question_real.csv")
    df_hits_real.to_csv(out_hits_path, index=False)
    print(f"  Saved {len(df_hits_real)} rows to {out_hits_path}")

    # --------------------------------------------------------------------------
    # 10. Check Parity with single_query_alpha_0.2_retrieval_per_question.csv
    # --------------------------------------------------------------------------
    print("\n[Step 9] Checking alpha=0.2, k=10 against single_query_alpha_0.2_retrieval_per_question.csv...")
    ref_sq_df = pd.read_csv(REF_SQ_PATH)
    ref_hits_k10 = [int(r["paper_hit_top10"]) for _, r in ref_sq_df.iterrows()]
    
    # Table 3 pool vector
    t3_02_hits_k10 = [all_runs["2000c_single_alpha_0.2"][10][i][0] for i in range(147)]
    # Pool 20 vector
    p20_02_hits_k10 = [all_runs["2000c_pool20_alpha_0.2"][10][i][0] for i in range(147)]
    
    diff_t3 = sum(1 for a, b in zip(t3_02_hits_k10, ref_hits_k10) if a != b)
    diff_p20 = sum(1 for a, b in zip(p20_02_hits_k10, ref_hits_k10) if a != b)
    print(f"  Reference file hits: {sum(ref_hits_k10)} / 147 ({sum(ref_hits_k10)/147:.4f})")
    print(f"  Computed Table 3 pool hits (cand_depth=40): {sum(t3_02_hits_k10)} / 147 ({sum(t3_02_hits_k10)/147:.4f})")
    print(f"  Computed Pool-20 hits (cand_depth=20): {sum(p20_02_hits_k10)} / 147 ({sum(p20_02_hits_k10)/147:.4f})")
    print(f"  Differing questions vs Table 3 pool: {diff_t3} / 147")
    print(f"  Differing questions vs Pool-20: {diff_p20} / 147")

    # --------------------------------------------------------------------------
    # 11. Compare Means with Published Table 3 Values
    # --------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("TABLE 3 RECOMPUTED REAL MEANS VS PUBLISHED VALUES")
    print("=" * 100)
    
    # Published Table 3 targets
    # Row 1: 500-char BM25/hybrid: R@10=0.312 (or 0.313), R@100=0.551
    # Row 2: BM25 2000c: R@10=0.435, R@100=0.680
    # Row 3: Dense 2000c: R@10=0.429, R@100=0.680
    # Row 4: Hybrid single 2000c (alpha=0.2): R@10=0.476, R@100=0.741
    # Row 5: Multi-query hybrid (alpha=0.2): R@10=0.442, R@100=0.782
    
    published_table3 = {
        "500c_bm25_only": {1: 0.082, 5: 0.245, 10: 0.313, 20: 0.381, 50: 0.497, 100: 0.551},
        "500c_hybrid_alpha_0.6": {1: 0.109, 5: 0.272, 10: 0.395, 20: 0.531, 50: 0.633, 100: 0.776},
        "2000c_single_alpha_0.0": {1: 0.082, 5: 0.259, 10: 0.435, 20: 0.490, 50: 0.612, 100: 0.680},
        "2000c_single_alpha_1.0": {1: 0.102, 5: 0.272, 10: 0.429, 20: 0.476, 50: 0.612, 100: 0.680},
        "2000c_single_alpha_0.2": {1: 0.122, 5: 0.320, 10: 0.476, 20: 0.531, 50: 0.680, 100: 0.741},
        "2000c_single_alpha_0.6": {1: 0.109, 5: 0.320, 10: 0.435, 20: 0.490, 50: 0.612, 100: 0.680}
    }
    
    table3_summary_rows = []
    print(f"{'Configuration':<28} | {'k':<5} | {'Computed Mean':<14} | {'Hits':<8} | {'Published':<10} | {'Mismatch':<10}")
    print("-" * 85)
    for cfg, pub_dict in published_table3.items():
        for k in KS:
            comp_hits = [all_runs[cfg][k][i][0] for i in range(147)]
            comp_mean = np.mean(comp_hits)
            n_hits = sum(comp_hits)
            pub_val = pub_dict.get(k, np.nan)
            diff = comp_mean - pub_val
            mismatch_str = f"{diff:+.4f}" if abs(diff) > 0.005 else "MATCH"
            print(f"{cfg:<28} | {k:<5} | {comp_mean:<14.4f} | {n_hits:<8} | {pub_val:<10.3f} | {mismatch_str:<10}")
            table3_summary_rows.append({
                "config": cfg,
                "k": k,
                "computed_mean": round(comp_mean, 4),
                "n_hits": n_hits,
                "published_table3": pub_val,
                "mismatch": round(diff, 4)
            })
    df_t3_summary = pd.DataFrame(table3_summary_rows)
    df_t3_summary.to_csv(os.path.join(TABLES_DIR, "table_3_recomputed_real_means.csv"), index=False)

    # --------------------------------------------------------------------------
    # 12. Bootstrap 95% CIs for Table 3 and Alpha Grid
    # --------------------------------------------------------------------------
    print("\n[Step 10] Computing 1,000 resamples bootstrap 95% CIs (seed=2026)...")
    ci_rows = []
    
    # All configurations and KS
    for cfg_name, res_dict in all_runs.items():
        for k in KS:
            vec = [res_dict[k][i][0] for i in range(147)]
            mean_val, ci_low, ci_high, se = run_single_bootstrap(vec, n_resamples=1000, seed=2026)
            ci_rows.append({
                "config": cfg_name,
                "k": k,
                "mean": round(mean_val, 4),
                "ci_lower_95": round(ci_low, 4),
                "ci_upper_95": round(ci_high, 4),
                "std_err": round(se, 4)
            })
    df_ci = pd.DataFrame(ci_rows)
    out_ci_path = os.path.join(TABLES_DIR, "table_3_bootstrap_ci_real.csv")
    df_ci.to_csv(out_ci_path, index=False)
    print(f"  Saved CIs for all configs across k to {out_ci_path}")

    # --------------------------------------------------------------------------
    # 13. Paired Differences and Discordant Counts
    # --------------------------------------------------------------------------
    print("\n[Step 11] Computing paired differences and discordant question counts...")
    pairs_to_test = [
        ("alpha=0.2 minus alpha=0.6 (2000c)", "2000c_single_alpha_0.2", "2000c_single_alpha_0.6"),
        ("alpha=0.2 minus BM25 (alpha=0.0) (2000c)", "2000c_single_alpha_0.2", "2000c_single_alpha_0.0"),
        ("alpha=0.2 minus Dense (alpha=1.0) (2000c)", "2000c_single_alpha_0.2", "2000c_single_alpha_1.0"),
        ("500c minus 2000c (Hybrid alpha=0.6)", "500c_hybrid_alpha_0.6", "2000c_single_alpha_0.6"),
        ("500c minus 2000c (BM25 alpha=0.0)", "500c_bm25_only", "2000c_single_alpha_0.0"),
        ("500c minus 2000c (Hybrid alpha=0.2)", "500c_hybrid_alpha_0.2", "2000c_single_alpha_0.2"),
        ("Table 3 pool minus Pool-20 (alpha=0.2)", "2000c_single_alpha_0.2", "2000c_pool20_alpha_0.2"),
        ("Pool-20 alpha=0.5 minus Pool-20 alpha=0.2", "2000c_pool20_alpha_0.5", "2000c_pool20_alpha_0.2")
    ]
    
    paired_rows = []
    print(f"\n{'Contrast':<42} | {'k':<5} | {'Diff':<8} | {'95% CI':<18} | {'A_hit_B_miss':<12} | {'A_miss_B_hit':<12}")
    print("-" * 105)
    for label, cfg_a, cfg_b in pairs_to_test:
        for k in [10, 20, 100]:
            vec_a = [all_runs[cfg_a][k][i][0] for i in range(147)]
            vec_b = [all_runs[cfg_b][k][i][0] for i in range(147)]
            
            diff, ci_low, ci_high, se = run_paired_bootstrap(vec_a, vec_b, n_resamples=1000, seed=2026)
            
            # Discordant question counts
            a_hit_b_miss = sum(1 for a, b in zip(vec_a, vec_b) if a == 1 and b == 0)
            a_miss_b_hit = sum(1 for a, b in zip(vec_a, vec_b) if a == 0 and b == 1)
            
            ci_str = f"[{ci_low:+.4f}, {ci_high:+.4f}]"
            print(f"{label:<42} | {k:<5} | {diff:<+8.4f} | {ci_str:<18} | {a_hit_b_miss:<12} | {a_miss_b_hit:<12}")
            
            paired_rows.append({
                "contrast": label,
                "config_a": cfg_a,
                "config_b": cfg_b,
                "k": k,
                "paired_difference": round(diff, 4),
                "ci_lower_95": round(ci_low, 4),
                "ci_upper_95": round(ci_high, 4),
                "std_err": round(se, 4),
                "n_questions_a_hit_b_miss": a_hit_b_miss,
                "n_questions_a_miss_b_hit": a_miss_b_hit
            })
            
    df_paired = pd.DataFrame(paired_rows)
    out_paired_path = os.path.join(TABLES_DIR, "paired_differences_real.csv")
    df_paired.to_csv(out_paired_path, index=False)
    print(f"\n  Saved paired differences to {out_paired_path}")

    # --------------------------------------------------------------------------
    # 14. Section 1.5 Pool-20 Contrast at k=10
    # --------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("SECTION 1.5: POOL-20 CONTRAST (GENERATION & PORTAL CANDIDATE DEPTH)")
    print("=" * 100)
    hits_p20_02_k10 = sum(all_runs["2000c_pool20_alpha_0.2"][10][i][0] for i in range(147))
    hits_p20_05_k10 = sum(all_runs["2000c_pool20_alpha_0.5"][10][i][0] for i in range(147))
    hits_t3_02_k10 = sum(all_runs["2000c_single_alpha_0.2"][10][i][0] for i in range(147))
    
    vec_t3_02 = [all_runs["2000c_single_alpha_0.2"][10][i][0] for i in range(147)]
    vec_p20_02 = [all_runs["2000c_pool20_alpha_0.2"][10][i][0] for i in range(147)]
    
    diff_pool, ci_l_pool, ci_h_pool, se_pool = run_paired_bootstrap(vec_t3_02, vec_p20_02, n_resamples=1000, seed=2026)
    disc_t3_hit_p20_miss = sum(1 for a, b in zip(vec_t3_02, vec_p20_02) if a == 1 and b == 0)
    disc_t3_miss_p20_hit = sum(1 for a, b in zip(vec_t3_02, vec_p20_02) if a == 0 and b == 1)
    
    print(f"Recall@10 for alpha=0.2 (Pool-20): {hits_p20_02_k10} / 147 ({hits_p20_02_k10/147:.4f}) [Expected 67/147 = 0.4558]")
    print(f"Recall@10 for alpha=0.5 (Pool-20): {hits_p20_05_k10} / 147 ({hits_p20_05_k10/147:.4f}) [Expected 68/147 = 0.4626]")
    print(f"Recall@10 for alpha=0.2 (Table 3 pool): {hits_t3_02_k10} / 147 ({hits_t3_02_k10/147:.4f}) [Published 70/147 = 0.4762]")
    print(f"Paired Difference (Table 3 pool minus Pool-20 at alpha=0.2): {diff_pool:+.4f} (95% CI: [{ci_l_pool:+.4f}, {ci_h_pool:+.4f}])")
    print(f"Discordant Questions: Table 3 hit & Pool-20 miss = {disc_t3_hit_p20_miss}, Table 3 miss & Pool-20 hit = {disc_t3_miss_p20_hit}")

    # --------------------------------------------------------------------------
    # 15. Section 1.6 Pool-20 Alpha Grid Search at k=10
    # --------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("SECTION 1.6: POOL-20 ALPHA GRID AT k=10 (PORTAL / GENERATION DEPTH)")
    print("=" * 100)
    pool20_grid_rows = []
    print(f"{'alpha':<8} | {'Recall@10 (Paper)':<18} | {'Hits / 147':<12} | {'Table 3 Pool R@10':<18}")
    print("-" * 65)
    for a in ALPHAS:
        p20_hits = sum(all_runs[f"2000c_pool20_alpha_{a:.1f}"][10][i][0] for i in range(147))
        p20_rec = p20_hits / 147.0
        t3_hits = sum(all_runs[f"2000c_single_alpha_{a:.1f}"][10][i][0] for i in range(147))
        t3_rec = t3_hits / 147.0
        print(f"{a:<8.1f} | {p20_rec:<18.4f} | {p20_hits:<12} | {t3_rec:<18.4f}")
        pool20_grid_rows.append({
            "alpha": a,
            "pool20_recall_at_10": round(p20_rec, 4),
            "pool20_hits": p20_hits,
            "table3_pool_recall_at_10": round(t3_rec, 4),
            "table3_pool_hits": t3_hits
        })
    df_p20_grid = pd.DataFrame(pool20_grid_rows)
    df_p20_grid.to_csv(os.path.join(TABLES_DIR, "alpha_grid_pool20_vs_table3_k10.csv"), index=False)

    total_elapsed = time.time() - t_start_total
    print("\n" + "=" * 100)
    print(f"Section 1 Real Retrieval Execution Completed in {total_elapsed:.2f}s ({total_elapsed/60:.2f} min).")
    print("=" * 100)

if __name__ == "__main__":
    main()
