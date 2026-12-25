import os
import json
import pandas as pd
import requests
from tqdm import tqdm
import yaml
import pickle
import faiss
import re
import numpy as np

# Configs
OLLAMA_ENDPOINT = os.getenv("OLLAMA_ENDPOINT", "http://localhost:11434")
MASTER_QA_DATA = "rerf/analysis/01_data/processed/qa_pairs/benchmarking_dataset_refined.json"
RETRIEVAL_CONFIG = "rerf/analysis/06_configs/02_retrieval_config.yaml"
FAISS_INDEX = "rerf/analysis/02_retrieval/bge_base/faiss_index.bin"

class EnsembleBGERetriever:
    def __init__(self, config_path, bge_index_path):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.chunks_df = pd.read_parquet(self.config['paths']['chunks_file'])
        with open(self.config['paths']['bm25_index'], 'rb') as f:
            self.bm25 = pickle.load(f)
        self.faiss_index = faiss.read_index(bge_index_path)
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.device = torch.device("cuda")
        self.tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
        self.model = AutoModel.from_pretrained("BAAI/bge-base-en-v1.5").to(self.device)
        self.model.eval()

    def retrieve(self, query, top_k=10, alpha=0.2):
        bm25_scores = self.bm25.get_scores(re.findall(r'\w+', query.lower()))
        import torch
        inputs = self.tokenizer("Represent this sentence for searching relevant passages: " + query, return_tensors='pt', padding=True, truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            emb = torch.nn.functional.normalize(outputs[0][:, 0], p=2, dim=1).cpu().numpy()
        
        _, dense_indices = self.faiss_index.search(emb, top_k*2)
        dense_indices = dense_indices[0]
        candidate_indices = list(set(dense_indices) | set(np.argsort(bm25_scores)[::-1][:top_k*2]))
        candidate_indices = [i for i in candidate_indices if i != -1]
        norm_bm25 = (np.array([bm25_scores[i] for i in candidate_indices])) / (np.max(bm25_scores) + 1e-6)
        dense_map = dict(zip(dense_indices, range(len(dense_indices))))
        norm_dense = np.array([1.0 - (dense_map.get(i, 20)/20.0) for i in candidate_indices])
        final_scores = alpha * norm_dense + (1 - alpha) * norm_bm25
        sorted_indices = np.argsort(final_scores)[::-1][:top_k]
        return [self.chunks_df.iloc[candidate_indices[i]]['text'] for i in sorted_indices]

def generate_ollama(model_name, prompt):
    payload = {"model": model_name, "prompt": prompt, "stream": False, "options": {"temperature": 0.1}}
    try:
        response = requests.post(f"{OLLAMA_ENDPOINT}/api/generate", json=payload, timeout=120)
        return response.json().get('response', "").strip()
    except Exception as e:
        return f"Error: {e}"

def main():
    print(f"Connecting to Ollama: {OLLAMA_ENDPOINT}")
    retriever = EnsembleBGERetriever(RETRIEVAL_CONFIG, FAISS_INDEX)
    with open(MASTER_QA_DATA, 'r') as f:
        qa_data = json.load(f)[:147]

    model_id = "llama3.1:8b"
    results = []
    
    for item in tqdm(qa_data, desc="Refilling Llama 3.1 Fewshot"):
        ctx = retriever.retrieve(item['question'])
        ctx_str = "\n\n".join([f"Source {i+1}:\n{c}" for i, c in enumerate(ctx)])
        
        prompt = f"""<|im_start|>system
You are a senior scientific researcher. Use the context provided to answer the question with citations.
### Examples:
Question: Are circulating hematopoietic stem and progenitor cell frequencies altered in aged humans?
Answer: Aging in humans is associated with a decline in circulating HSPCs... Source: Source 1.

Context:
{ctx_str}

Question: {item['question']}<|im_start|>assistant
"""
        ans = generate_ollama(model_id, prompt)
        results.append({"question": item['question'], "golden_answer": item['answer'], "generated_answer": ans, "model": "llama3.1_8b_fewshot"})
    
    output_path = "rerf/analysis/04_generation/Fewshot/answers_llama3.1_8b.csv"
    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"Llama 3.1 Fewshot refilled at {output_path}")

if __name__ == "__main__":
    main()
