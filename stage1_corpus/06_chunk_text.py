#!/usr/bin/env python3
"""
Stage 1: Corpus Construction - Step 06: Recursive Text Chunking
Splits cleaned documents into overlapping passages of 2,000 characters with 200 character overlap.
Generates structured chunk records with unique chunk IDs ({doc_id}_{idx:04d}).
"""

import os
import sys
import glob
import argparse
import yaml
import pandas as pd
from typing import List, Dict
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description="Chunk documents into overlapping text passages.")
    parser.add_argument("--config", type=str, default="configs/retrieval.yaml", help="Path to retrieval.yaml")
    parser.add_argument("--input_dir", type=str, default="data/corpus/cleaned_text", help="Directory of cleaned text files")
    parser.add_argument("--output_file", type=str, default="data/corpus/all_chunks.parquet", help="Output file (parquet or csv)")
    return parser.parse_args()

def recursive_char_split(text: str, chunk_size: int = 2000, chunk_overlap: int = 200, min_chunk_len: int = 50) -> List[str]:
    """Splits text using paragraph, sentence, and word boundaries recursively."""
    separators = ["\n\n", "\n", ". ", " ", ""]
    
    def _split(t: str, sep_idx: int) -> List[str]:
        if len(t) <= chunk_size:
            return [t] if len(t.strip()) >= min_chunk_len else []
        if sep_idx >= len(separators):
            # Hard split
            chunks = []
            for i in range(0, len(t), chunk_size - chunk_overlap):
                c = t[i : i + chunk_size].strip()
                if len(c) >= min_chunk_len:
                    chunks.append(c)
            return chunks
        
        sep = separators[sep_idx]
        splits = t.split(sep) if sep else list(t)
        chunks = []
        current = ""
        
        for part in splits:
            candidate = f"{current}{sep}{part}" if current else part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current and len(current.strip()) >= min_chunk_len:
                    chunks.append(current.strip())
                if len(part) > chunk_size:
                    sub_chunks = _split(part, sep_idx + 1)
                    chunks.extend(sub_chunks)
                    current = ""
                else:
                    current = part
        if current and len(current.strip()) >= min_chunk_len:
            chunks.append(current.strip())
            
        # Add overlap
        if chunk_overlap > 0 and len(chunks) > 1:
            overlapped = []
            for i in range(len(chunks)):
                if i == 0:
                    overlapped.append(chunks[i])
                else:
                    prev_tail = chunks[i - 1][-chunk_overlap:]
                    overlapped.append(f"{prev_tail} {chunks[i]}")
            return overlapped
        return chunks

    return _split(text, 0)

def main():
    args = parse_args()
    
    chunk_size = 2000
    chunk_overlap = 200
    min_length = 50
    
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            if "chunking" in cfg:
                chunk_size = cfg["chunking"].get("chunk_size_chars", 2000)
                chunk_overlap = cfg["chunking"].get("chunk_overlap_chars", 200)
                min_length = cfg["chunking"].get("min_chunk_length", 50)
                
    print(f"Chunking configuration: size={chunk_size}, overlap={chunk_overlap}, min_len={min_length}")
    files = glob.glob(os.path.join(args.input_dir, "*.txt"))
    print(f"Processing {len(files)} files from {args.input_dir}...")
    
    records = []
    for fpath in tqdm(files):
        doc_id = os.path.splitext(os.path.basename(fpath))[0]
        try:
            with open(fpath, "r", encoding="utf-8", errors="ignore") as handle:
                text = handle.read()
            chunks = recursive_char_split(text, chunk_size, chunk_overlap, min_length)
            for idx, c in enumerate(chunks):
                chunk_id = f"{doc_id}_{idx:04d}"  # same format as the shipped data (PMC3098048_0000); note the shipped IDs come from the authors' chunker, so rebuilt chunk boundaries and numbering may differ
                records.append({
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "chunk_index": idx,
                    "text": c,
                    "char_length": len(c)
                })
        except Exception as e:
            print(f"Error chunking {fpath}: {e}")
            
    df = pd.DataFrame(records)
    print(f"Generated {len(df)} chunks across {df['doc_id'].nunique() if len(df) else 0} documents.")
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    if args.output_file.endswith(".parquet"):
        df.to_parquet(args.output_file, index=False)
    else:
        df.to_csv(args.output_file, index=False)
        
    print(f"Saved chunks to {args.output_file}")

if __name__ == "__main__":
    main()
