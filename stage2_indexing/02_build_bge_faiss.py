#!/usr/bin/env python3
"""
Stage 2: Indexing - Step 02: BGE Dense Embedding & FAISS Index Construction
Encodes text chunks using BAAI/bge-base-en-v1.5 and builds normalized Inner-Product FAISS index.
"""

import os
import sys
import argparse
import pickle
import yaml
import numpy as np
import pandas as pd
import torch
import faiss
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description="Build BGE FAISS dense vector index.")
    parser.add_argument("--config", type=str, default="configs/retrieval.yaml", help="Path to retrieval.yaml")
    parser.add_argument("--paths", type=str, default="configs/paths.yaml", help="Path to paths.yaml")
    parser.add_argument("--input_chunks", type=str, default="data/corpus/all_chunks.parquet", help="Path to chunks parquet")
    parser.add_argument("--output_index", type=str, default="indices/faiss_index.bin", help="Output path for FAISS index")
    parser.add_argument("--output_mapping", type=str, default="indices/chunk_mapping.pkl", help="Output path for chunk ID mapping")
    parser.add_argument("--batch_size", type=int, default=64, help="Embedding batch size")
    return parser.parse_args()

def main():
    args = parse_args()
    model_name = "BAAI/bge-base-en-v1.5"
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            dense_cfg = cfg.get("dense_model", {})
            model_name = dense_cfg.get("name", model_name)

    print(f"Loading chunks from {args.input_chunks}...")
    if args.input_chunks.endswith(".parquet"):
        df = pd.read_parquet(args.input_chunks)
    else:
        df = pd.read_csv(args.input_chunks)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model {model_name} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    texts = df["text"].tolist()
    embeddings = []
    
    print(f"Encoding {len(texts)} chunks (batch_size={args.batch_size})...")
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), args.batch_size), desc="Encoding"):
            batch = texts[i : i + args.batch_size]
            encoded = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            out = model(**encoded)
            # CLS pooling
            cls_rep = out[0][:, 0]
            # Normalize for cosine similarity via inner product
            norm_rep = torch.nn.functional.normalize(cls_rep, p=2, dim=1)
            embeddings.append(norm_rep.cpu().numpy().astype(np.float32))

    emb_matrix = np.vstack(embeddings)
    dim = emb_matrix.shape[1]
    print(f"Constructing FAISS IndexFlatIP (dim={dim}, vectors={emb_matrix.shape[0]})...")
    index = faiss.IndexFlatIP(dim)
    index.add(emb_matrix)

    os.makedirs(os.path.dirname(args.output_index), exist_ok=True)
    faiss.write_index(index, args.output_index)
    
    mapping = {
        "chunk_ids": df["chunk_id"].tolist(),
        "model_name": model_name,
        "dim": dim,
        "metric": "inner_product"
    }
    with open(args.output_mapping, "wb") as f:
        pickle.dump(mapping, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Saved FAISS index to {args.output_index} and mapping to {args.output_mapping}")

if __name__ == "__main__":
    main()
