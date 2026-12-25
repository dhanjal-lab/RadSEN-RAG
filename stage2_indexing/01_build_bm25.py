#!/usr/bin/env python3
"""
Stage 2: Indexing - Step 01: BM25 Sparse Index Construction
Builds Okapi BM25 index over chunked text passages and serializes index + chunk metadata.
"""

import os
import sys
import argparse
import pickle
import re
import yaml
import pandas as pd
from rank_bm25 import BM25Okapi
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description="Build BM25 sparse index.")
    parser.add_argument("--config", type=str, default="configs/retrieval.yaml", help="Path to retrieval.yaml")
    parser.add_argument("--paths", type=str, default="configs/paths.yaml", help="Path to paths.yaml")
    parser.add_argument("--input_chunks", type=str, default="data/corpus/all_chunks.parquet", help="Path to chunks parquet")
    parser.add_argument("--output_index", type=str, default="indices/bm25_index.pkl", help="Output path for BM25 index")
    return parser.parse_args()

def tokenize(text: str):
    return re.findall(r"\w+", text.lower())

def main():
    args = parse_args()
    k1 = 1.5
    b = 0.75
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            sparse_cfg = cfg.get("sparse_model", {})
            k1 = sparse_cfg.get("k1", 1.5)
            b = sparse_cfg.get("b", 0.75)

    print(f"Loading chunks from {args.input_chunks}...")
    if args.input_chunks.endswith(".parquet"):
        df = pd.read_parquet(args.input_chunks)
    else:
        df = pd.read_csv(args.input_chunks)
        
    print(f"Tokenizing {len(df)} passages for BM25 (k1={k1}, b={b})...")
    tokenized_corpus = [tokenize(t) for t in tqdm(df["text"].tolist(), desc="Tokenizing")]
    
    print("Constructing BM25Okapi index...")
    bm25 = BM25Okapi(tokenized_corpus, k1=k1, b=b)
    
    os.makedirs(os.path.dirname(args.output_index), exist_ok=True)
    payload = {
        "bm25": bm25,
        "chunk_ids": df["chunk_id"].tolist(),
        "doc_ids": df["doc_id"].tolist() if "doc_id" in df.columns else None,
        "k1": k1,
        "b": b
    }
    with open(args.output_index, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        
    print(f"Successfully saved BM25 index with {len(df)} entries to {args.output_index}")

if __name__ == "__main__":
    main()
