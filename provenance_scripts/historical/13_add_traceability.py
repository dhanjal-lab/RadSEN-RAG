import json
import os
import pandas as pd
import numpy as np
import glob
import torch
import pickle
import faiss
import yaml
from tqdm import tqdm
import re

class EnsembleBGERetriever:
    def __init__(self, config_path, bge_index_path):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.chunks_df = pd.read_parquet(self.config['paths']['chunks_file'])
        with open(self.config['paths']['bm25_index'], 'rb') as f:
            self.bm25 = pickle.load(f)
        self.faiss_index = faiss.read_index(bge_index_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        from transformers import AutoTokenizer, AutoModel
        self.tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
        self.model = AutoModel.from_pretrained("BAAI/bge-base-en-v1.5").to(self.device)
        self.model.eval()

    def get_query_embedding(self, query):
        text = "Represent this sentence for searching relevant passages: " + query
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            sentence_embeddings = outputs[0][:, 0]
            sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
        return sentence_embeddings.cpu().numpy()

    def retrieve_info(self, query, top_k=10, alpha=0.2):
        bm25_scores = self.bm25.get_scores(re.findall(r'\w+', query.lower()))
        query_emb = self.get_query_embedding(query)
        dense_scores, dense_indices = self.faiss_index.search(query_emb, top_k*2)
        dense_indices = dense_indices[0]
        candidate_indices = list(set(dense_indices) | set(np.argsort(bm25_scores)[::-1][:top_k*2]))
        candidate_indices = [i for i in candidate_indices if i != -1]
        
        # Simple normalization
        max_bm25 = np.max(bm25_scores) if np.max(bm25_scores) > 0 else 1.0
        norm_bm25 = np.array([bm25_scores[i] for i in candidate_indices]) / max_bm25
        
        dense_map = dict(zip(dense_indices, dense_scores[0]))
        max_dense = np.max(dense_scores[0]) if np.max(dense_scores[0]) > 0 else 1.0
        norm_dense = np.array([dense_map.get(i, 0) for i in candidate_indices]) / max_dense
        
        final_scores = alpha * norm_dense + (1 - alpha) * norm_bm25
        sorted_indices = np.argsort(final_scores)[::-1][:top_k]
        
        chunk_ids = []
        pmids = []
        for i in sorted_indices:
            idx = candidate_indices[i]
            chunk_ids.append(self.chunks_df.iloc[idx]['chunk_id'])
            pmids.append(self.chunks_df.iloc[idx]['pmid'])
            
        return "|".join(chunk_ids), "|".join(list(set(pmids)))

def main():
    print("Loading Retriever for Traceability...")
    retriever = EnsembleBGERetriever("rerf_rag/06_configs/02_retrieval_config.yaml", "rerf_rag/02_retrieval/bge_base/faiss_index.bin")

    base_dir = "rerf_rag/08_final_results/model_outputs_annotated"
    files = glob.glob(os.path.join(base_dir, "**/*.csv"), recursive=True)
    
    print(f"Adding Traceability to {len(files)} files...")
    
    for fpath in files:
        print(f"Processing: {os.path.basename(fpath)}")
        df = pd.read_csv(fpath)
        
        chunk_col = []
        pmid_col = []
        
        # Use progress bar for rows
        for _, row in tqdm(df.iterrows(), total=len(df), leave=False):
            q = str(row['question'])
            c_ids, p_ids = retriever.retrieve_info(q)
            chunk_col.append(c_ids)
            pmid_col.append(p_ids)
            
        df['Retrieved_Chunk_IDs'] = chunk_col
        df['Retrieved_PMIDs'] = pmid_col
        
        # Save back to the same file
        df.to_csv(fpath, index=False)

if __name__ == "__main__":
    main()
