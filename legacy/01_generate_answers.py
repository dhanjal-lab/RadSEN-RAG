import os
import yaml
import json
import pickle
import faiss
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
import requests
from tqdm import tqdm
import re
import time

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def tokenize_text(text):
    return re.findall(r'\w+', text.lower())

# --- Retrieval Class (Reused) ---
class EnsembleBGERetriever:
    def __init__(self, config_path, bge_index_path, bge_model_name="BAAI/bge-base-en-v1.5"):
        self.config = load_config(config_path)
        self.chunks_file = self.config['paths']['chunks_file']
        
        print("Loading chunks...")
        self.chunks_df = pd.read_parquet(self.chunks_file)
        
        print("Loading BM25 index...")
        with open(self.config['paths']['bm25_index'], 'rb') as f:
            self.bm25 = pickle.load(f)
            
        print(f"Loading FAISS index from {bge_index_path}...")
        self.faiss_index = faiss.read_index(bge_index_path)
        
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

    def retrieve(self, query, top_k=30, alpha=0.6):
        # 1. BM25
        tokenized_query = tokenize_text(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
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
        
        dense_map = dict(zip(dense_indices, dense_scores))
        min_dense = np.min(dense_scores) if len(dense_scores) > 0 else 0.0
        cand_dense = np.array([dense_map.get(i, min_dense) for i in candidate_indices])
        
        norm_bm25 = self.normalize_scores(cand_bm25)
        norm_dense = self.normalize_scores(cand_dense)
        
        final_scores = alpha * norm_dense + (1 - alpha) * norm_bm25
        
        # Sort
        sorted_indices = np.argsort(final_scores)[::-1][:top_k]
        
        results = []
        for i in sorted_indices:
            original_idx = candidate_indices[i]
            chunk = self.chunks_df.iloc[original_idx]
            results.append({
                'chunk_id': chunk['chunk_id'],
                'text': chunk['text'],
                'source': chunk['source'], # Using filename as source
                'score': float(final_scores[i])
            })
            
        return results

# --- Generation Function ---
def generate_answer(query, context_chunks, model="gpt-oss:120b", endpoint="http://localhost:11434"):
    
    # Construct Context String
    context_str = ""
    for i, chunk in enumerate(context_chunks):
        context_str += f"Source {i+1} ({chunk['source']}):\n{chunk['text']}\n\n"
        
    system_prompt = (
        "You are an expert scientific assistant specializing in immunology and radiation effects. "
        "Use the provided context to answer the user's question accurately and comprehensively. "
        "Cite the sources (e.g., 'Source 1', 'Source 2') in your answer where appropriate. "
        "If the context does not contain enough information to answer the question, state that you don't know."
    )
    
    user_prompt = f"Context:\n{context_str}\n\nQuestion: {query}"
    
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "options": {
            "temperature": 0.3,
            "num_ctx": 8192
        }
    }
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = requests.post(f"{endpoint}/api/chat", json=payload, timeout=300)
            if response.status_code == 200:
                return response.json()['message']['content']
            else:
                print(f"Error {response.status_code} on attempt {attempt+1}")
                time.sleep(2)
        except Exception as e:
            print(f"Exception on attempt {attempt+1}: {e}")
            time.sleep(2)
            
    return "Failed to generate answer after retries."

def main():
    config_path = "rerf_rag/06_configs/02_retrieval_config.yaml"
    bge_index_path = "rerf_rag/02_retrieval/bge_base/faiss_index.bin"
    output_file = "rerf_rag/04_generation/generated_answers_gpt_oss.json"
    
    # Initialize Retriever
    retriever = EnsembleBGERetriever(config_path, bge_index_path)
    
    # Load Questions
    benchmark_file = "rerf_rag/01_data/processed/qa_pairs/benchmarking_dataset.json"
    with open(benchmark_file, 'r') as f:
        qa_data = json.load(f)
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    results = []
    
    print(f"Generating answers for {len(qa_data)} questions using gpt-oss:120b...")
    
    for item in tqdm(qa_data):
        query = item['question']
        
        # Retrieve Context (Top 30)
        context_chunks = retriever.retrieve(query, top_k=30, alpha=0.6)
        
        # Generate Answer
        generated_answer = generate_answer(query, context_chunks, model="gpt-oss:120b")
        
        result_entry = {
            "question": query,
            "golden_answer": item['answer'],
            "generated_answer": generated_answer,
            "retrieved_context": [c['text'] for c in context_chunks],
            "retrieved_sources": [c['source'] for c in context_chunks]
        }
        results.append(result_entry)
        
        # Save incrementally
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
            
    print(f"Generation complete. Saved to {output_file}")

if __name__ == "__main__":
    main()
