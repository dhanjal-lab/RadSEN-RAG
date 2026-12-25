import os
import yaml
import json
import pickle
import faiss
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from tqdm import tqdm
import re

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

class Reranker:
    def __init__(self, model_name="BAAI/bge-reranker-base", device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading Reranker: {model_name} on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def rerank(self, query, docs, batch_size=32):
        if not docs:
            return []
            
        pairs = [[query, doc] for doc in docs]
        scores = []
        
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i+batch_size]
            with torch.no_grad():
                inputs = self.tokenizer(batch, padding=True, truncation=True, return_tensors='pt', max_length=512).to(self.device)
                outputs = self.model(**inputs, return_dict=True)
                # BGE reranker outputs logits[0] as score
                batch_scores = outputs.logits.view(-1).float().cpu().numpy()
                scores.extend(batch_scores)
                
        return scores

class RetrievalSystemWithRerank:
    def __init__(self, config_path, reranker_model="BAAI/bge-reranker-base"):
        self.config = load_config(config_path)
        self.chunks_file = self.config['paths']['chunks_file']
        
        print("Loading chunks...")
        self.chunks_df = pd.read_parquet(self.chunks_file)
        
        # Load Indices (Similar to EnsembleRetriever)
        print("Loading indices...")
        with open(self.config['paths']['bm25_index'], 'rb') as f:
            self.bm25 = pickle.load(f)
            
        self.faiss_index = faiss.read_index(self.config['paths']['pubmedbert_index'])
        
        # Dense Embedding Model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.emb_tokenizer = AutoTokenizer.from_pretrained(self.config['models']['pubmedbert'])
        self.emb_model = AutoModel.from_pretrained(self.config['models']['pubmedbert']).to(self.device)
        self.emb_model.eval()
        
        # Reranker
        self.reranker = Reranker(reranker_model, device=self.device)

    def get_dense_embedding(self, query):
        inputs = self.emb_tokenizer(query, return_tensors='pt', padding=True, truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            outputs = self.emb_model(**inputs)
            token_embeddings = outputs.last_hidden_state
            input_mask_expanded = inputs['attention_mask'].unsqueeze(-1).expand(token_embeddings.size()).float()
            embedding = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
        return embedding.cpu().numpy()

    def first_stage_retrieval(self, query, top_k=100):
        # BM25
        tokenized_query = re.findall(r'\w+', query.lower())
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_bm25_idx = np.argsort(bm25_scores)[::-1][:top_k]
        
        # Dense
        query_emb = self.get_dense_embedding(query)
        _, dense_indices = self.faiss_index.search(query_emb, top_k)
        dense_indices = dense_indices[0]
        
        # Union
        candidate_indices = list(set(top_bm25_idx) | set(dense_indices))
        return candidate_indices

    def retrieve_and_rerank(self, query, top_k_retrieval=100, top_k_rerank=10):
        # 1. Retrieve Candidates
        candidate_indices = self.first_stage_retrieval(query, top_k=top_k_retrieval)
        
        candidates = []
        candidate_docs = []
        
        for idx in candidate_indices:
            if idx == -1: continue
            row = self.chunks_df.iloc[idx]
            candidates.append({
                'chunk_id': row['chunk_id'],
                'text': row['text'],
                'pmid': row['pmid']
            })
            candidate_docs.append(row['text'])
            
        # 2. Rerank
        scores = self.reranker.rerank(query, candidate_docs)
        
        # Assign scores
        for i, score in enumerate(scores):
            candidates[i]['rerank_score'] = float(score)
            
        # Sort
        candidates.sort(key=lambda x: x['rerank_score'], reverse=True)
        
        return candidates[:top_k_rerank]

def evaluate_reranker(system, benchmark_file, top_ks=[1, 3, 5, 10]):
    with open(benchmark_file, 'r') as f:
        data = json.load(f)
        
    metrics = {k: {'recall': [], 'mrr': []} for k in top_ks}
    
    # Reranking is expensive, so retrieval pool matters.
    # We retrieve top 100, then rerank all of them.
    # Evaluation checks if gold chunk is in top_k AFTER reranking.
    
    for item in tqdm(data, desc="Evaluating Reranker"):
        query = item['question']
        gold_chunks = set(item['relevant_chunks'])
        
        # Retrieve top 100 candidates, then rerank
        results = system.retrieve_and_rerank(query, top_k_retrieval=100, top_k_rerank=max(top_ks))
        retrieved_ids = [r['chunk_id'] for r in results]
        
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
    
    # You can change model here
    reranker_model = "BAAI/bge-reranker-base" 
    
    system = RetrievalSystemWithRerank(config_path, reranker_model)
    
    benchmark_file = "rerf_rag/01_data/processed/qa_pairs/benchmarking_dataset.json"
    
    print("\nStarting Reranking Evaluation...")
    df_results = evaluate_reranker(system, benchmark_file)
    
    print("\n=== Reranking Results (BGE-Reranker-Base) ===")
    print(df_results)
    
    output_csv = "rerf_rag/02_retrieval/evaluation/reranking_results.csv"
    df_results.to_csv(output_csv, index=False)

if __name__ == "__main__":
    main()
