import os
import yaml
import json
import pickle
import faiss
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import re

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def tokenize_text(text):
    return re.findall(r'\w+', text.lower())

class EnsembleBGERetriever:
    def __init__(self, config_path, bge_index_path, bge_model_name="BAAI/bge-base-en-v1.5"):
        self.config = load_config(config_path)
        self.chunks_file = self.config['paths']['chunks_file']
        
        print("Loading chunks...")
        self.chunks_df = pd.read_parquet(self.chunks_file)
        
        # Load BM25 Index
        print("Loading BM25 index...")
        with open(self.config['paths']['bm25_index'], 'rb') as f:
            self.bm25 = pickle.load(f)
            
        # Load FAISS Index
        print(f"Loading FAISS index from {bge_index_path}...")
        self.faiss_index = faiss.read_index(bge_index_path)
        
        # Load BGE Model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(bge_model_name)
        self.model = AutoModel.from_pretrained(bge_model_name).to(self.device)
        self.model.eval()

    def get_query_embedding(self, query):
        instruction = "Represent this sentence for searching relevant passages: "
        text = instruction + query
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            sentence_embeddings = outputs[0][:, 0]
            sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
        return sentence_embeddings.cpu().numpy()

    def normalize_scores(self, scores):
        if len(scores) == 0:
            return []
        scores = np.array(scores)
        if np.max(scores) == np.min(scores):
            return np.zeros_like(scores)
        return (scores - np.min(scores)) / (np.max(scores) - np.min(scores))

    def retrieve(self, query, top_k=100, alpha=0.5):
        # 1. BM25
        tokenized_query = tokenize_text(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        # Get top 2*k for pool
        top_bm25_indices = np.argsort(bm25_scores)[::-1][:top_k*2]
        
        # 2. Dense (BGE)
        query_emb = self.get_query_embedding(query)
        dense_scores, dense_indices = self.faiss_index.search(query_emb, top_k*2)
        dense_scores = dense_scores[0]
        dense_indices = dense_indices[0]
        
        # 3. Union Candidate Pool
        candidate_indices = list(set(dense_indices) | set(top_bm25_indices))
        candidate_indices = [i for i in candidate_indices if i != -1]
        
        # 4. Normalize and Combine
        cand_bm25 = np.array([bm25_scores[i] for i in candidate_indices])
        
        # Dense map
        dense_map = dict(zip(dense_indices, dense_scores))
        min_dense = np.min(dense_scores) if len(dense_scores) > 0 else 0.0
        cand_dense = np.array([dense_map.get(i, min_dense) for i in candidate_indices])
        
        norm_bm25 = self.normalize_scores(cand_bm25)
        norm_dense = self.normalize_scores(cand_dense)
        
        # Weighted sum (Alpha controls BM25 vs Dense)
        # alpha = 0.5 means equal weight. 
        # User goal: "Combine ... hybrid approach".
        # Based on previous results: BGE (0.44) > BM25 (0.37).
        # Maybe 0.6 Dense, 0.4 BM25? Or 0.5/0.5?
        # Let's parameterize alpha as weight for Dense.
        # final = alpha * Dense + (1-alpha) * BM25
        
        final_scores = alpha * norm_dense + (1 - alpha) * norm_bm25
        
        # Sort
        sorted_indices = np.argsort(final_scores)[::-1][:top_k]
        
        results = []
        for i in sorted_indices:
            original_idx = candidate_indices[i]
            results.append(self.chunks_df.iloc[original_idx]['chunk_id'])
            
        return results

def evaluate(retriever, benchmark_file, top_ks=[1, 3, 5, 10], alpha=0.6):
    with open(benchmark_file, 'r') as f:
        data = json.load(f)
        
    metrics = {k: {'recall': [], 'mrr': []} for k in top_ks}
    
    for item in tqdm(data, desc=f"Evaluating Ensemble (Alpha={alpha})"):
        query = item['question']
        gold_chunks = set(item['relevant_chunks'])
        
        retrieved_ids = retriever.retrieve(query, top_k=max(top_ks), alpha=alpha)
        
        for k in top_ks:
            hits = 0
            mrr = 0
            current_retrieved = retrieved_ids[:k]
            
            is_hit = False
            for i, rid in enumerate(current_retrieved):
                if rid in gold_chunks:
                    if not is_hit:
                        mrr = 1.0 / (i + 1)
                        is_hit = True
                    hits += 1
            
            metrics[k]['recall'].append(1.0 if is_hit else 0.0)
            metrics[k]['mrr'].append(mrr)
            
    summary = []
    for k in top_ks:
        summary.append({
            "k": k,
            "Recall": np.mean(metrics[k]['recall']),
            "MRR": np.mean(metrics[k]['mrr'])
        })
        
    return pd.DataFrame(summary)

def main():
    config_path = "rerf_rag/06_configs/02_retrieval_config.yaml"
    bge_index_path = "rerf_rag/02_retrieval/bge_base/faiss_index.bin"
    
    retriever = EnsembleBGERetriever(config_path, bge_index_path)
    
    benchmark_file = "rerf_rag/01_data/processed/qa_pairs/benchmarking_dataset.json"
    
    # Try a few alpha values if possible, or just one strong one.
    # BGE was 0.44, BM25 was 0.37.
    # Alpha=0.6 (favoring BGE slightly) seems reasonable.
    
    alpha = 0.6
    print(f"\nStarting Evaluation with Alpha={alpha} (Weight for Dense)...")
    df_results = evaluate(retriever, benchmark_file, alpha=alpha)
    
    print("\n=== Ensemble (BGE + BM25) Results ===")
    print(df_results)
    
    output_csv = f"rerf_rag/02_retrieval/evaluation/ensemble_bge_results_alpha_{alpha}.csv"
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df_results.to_csv(output_csv, index=False)

if __name__ == "__main__":
    main()
