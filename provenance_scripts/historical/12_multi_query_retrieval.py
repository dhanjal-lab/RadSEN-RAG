import os
import yaml
import json
import pickle
import faiss
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, pipeline
from tqdm import tqdm
import re

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def tokenize_text(text):
    return re.findall(r'\w+', text.lower())

class MultiQueryRetriever:
    def __init__(self, config_path, bge_index_path, bge_model_name="BAAI/bge-base-en-v1.5", llm_model_name="deepseek-ai/deepseek-llm-7b-chat"):
        self.config = load_config(config_path)
        self.chunks_df = pd.read_parquet(self.config['paths']['chunks_file'])
        with open(self.config['paths']['bm25_index'], 'rb') as f:
            self.bm25 = pickle.load(f)
        self.faiss_index = faiss.read_index(bge_index_path)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(bge_model_name)
        self.model = AutoModel.from_pretrained(bge_model_name).to(self.device)
        self.model.eval()
        
        # LLM for Query Expansion
        print(f"Loading LLM for Query Expansion: {llm_model_name}...")
        self.llm_tokenizer = AutoTokenizer.from_pretrained(llm_model_name, trust_remote_code=True)
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            llm_model_name, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
        )
        self.llm_pipe = pipeline("text-generation", model=self.llm_model, tokenizer=self.llm_tokenizer)

    def generate_queries(self, query):
        prompt = f"### System:\nYou are an expert research assistant. Generate 3 different search queries to find scientific papers related to the user's question. Each query should be on a new line.\n\n### User:\n{query}\n\n### Assistant:\n"
        output = self.llm_pipe(prompt, max_new_tokens=100, do_sample=True, temperature=0.7, return_full_text=False)[0]['generated_text']
        queries = [q.strip() for q in output.strip().split('\n') if q.strip()]
        # Filter out numbers if any (e.g. "1. Query")
        queries = [re.sub(r'^\d+\.\s*', '', q) for q in queries]
        return [query] + queries[:3] # Original + 3 new

    def get_query_embedding(self, query):
        instruction = "Represent this sentence for searching relevant passages: "
        text = instruction + query
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            sentence_embeddings = outputs[0][:, 0]
            sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
        return sentence_embeddings.cpu().numpy()

    def retrieve_single(self, query, top_k=50):
        tokenized_query = tokenize_text(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_bm25_indices = np.argsort(bm25_scores)[::-1][:top_k*2]
        query_emb = self.get_query_embedding(query)
        dense_scores, dense_indices = self.faiss_index.search(query_emb, top_k*2)
        dense_scores = dense_scores[0]
        dense_indices = dense_indices[0]
        
        candidate_indices = list(set(dense_indices) | set(top_bm25_indices))
        candidate_indices = [i for i in candidate_indices if i != -1]
        
        cand_bm25 = np.array([bm25_scores[i] for i in candidate_indices])
        dense_map = dict(zip(dense_indices, dense_scores))
        min_dense = np.min(dense_scores) if len(dense_scores) > 0 else 0.0
        cand_dense = np.array([dense_map.get(i, min_dense) for i in candidate_indices])
        
        # Normalize
        if np.max(cand_bm25) > np.min(cand_bm25):
            norm_bm25 = (cand_bm25 - np.min(cand_bm25)) / (np.max(cand_bm25) - np.min(cand_bm25))
        else:
            norm_bm25 = np.zeros_like(cand_bm25)
            
        if np.max(cand_dense) > np.min(cand_dense):
            norm_dense = (cand_dense - np.min(cand_dense)) / (np.max(cand_dense) - np.min(cand_dense))
        else:
            norm_dense = np.zeros_like(cand_dense)
            
        final_scores = 0.5 * norm_dense + 0.5 * norm_bm25
        return dict(zip(candidate_indices, final_scores))

    def retrieve_multi(self, query, top_k=10):
        queries = self.generate_queries(query)
        print(f"Generated queries: {queries}")
        
        all_results = {}
        for q in queries:
            results = self.retrieve_single(q, top_k=50)
            for idx, score in results.items():
                # Score Aggregation: Max or Sum? Sum usually better for ensemble
                all_results[idx] = all_results.get(idx, 0.0) + score
        
        # Sort and return top_k chunk_ids
        sorted_indices = sorted(all_results.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [self.chunks_df.iloc[idx]['chunk_id'] for idx, score in sorted_indices]

def main():
    os.environ["HF_HOME"] = "~/.cache/huggingface"
    config_path = "rerf_rag/06_configs/02_retrieval_config.yaml"
    bge_index_path = "rerf_rag/02_retrieval/bge_base/faiss_index.bin"
    
    retriever = MultiQueryRetriever(config_path, bge_index_path)
    
    with open("rerf_rag/01_data/processed/qa_pairs/benchmarking_dataset.json", 'r') as f:
        qa_data = json.load(f)
        
    print("\nEvaluating Multi-Query Retrieval...")
    recalls = []
    # Test on a subset first for speed
    test_data = qa_data[:30] 
    
    for item in tqdm(test_data):
        retrieved_ids = retriever.retrieve_multi(item['question'], top_k=10)
        gold_chunks = set(item['relevant_chunks'])
        hit = any(rid in gold_chunks for rid in retrieved_ids)
        recalls.append(1 if hit else 0)
        
    print(f"\nMulti-Query Recall@10 (Subset of 30): {np.mean(recalls):.4f}")

if __name__ == "__main__":
    main()
