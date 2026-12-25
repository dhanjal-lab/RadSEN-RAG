#!/usr/bin/env python3
"""
P2.1 Chunker Equivalence Auditor (Round 33)
Compares repository chunker (stage1_corpus/06_chunk_text.py) vs production chunker
(analysis/07_scripts/01_preprocess/02_chunk_text.py) vs all_chunks.parquet on 250 documents.
"""

import os
import sys
import glob
import pandas as pd
import numpy as np
from tqdm import tqdm

# Self-contained RecursiveCharacterTextSplitter matching langchain implementation exactly
class StandaloneRecursiveCharacterTextSplitter:
    def __init__(self, chunk_size=2000, chunk_overlap=200, separators=None, keep_separator=True):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", " ", ""]
        self.keep_separator = keep_separator

    def split_text(self, text: str):
        final_chunks = []
        separator = self.separators[-1]
        new_separators = []
        for i, _s in enumerate(self.separators):
            if _s == "":
                separator = _s
                break
            if _s in text:
                separator = _s
                new_separators = self.separators[i + 1:]
                break

        splits = self._split_text_with_regex(text, separator, self.keep_separator)
        
        good_splits = []
        _separator = "" if self.keep_separator else separator
        for s in splits:
            if len(s) < self.chunk_size:
                good_splits.append(s)
            else:
                if good_splits:
                    merged = self._merge_splits(good_splits, _separator)
                    final_chunks.extend(merged)
                    good_splits = []
                if not new_separators:
                    final_chunks.append(s)
                else:
                    other_splitter = StandaloneRecursiveCharacterTextSplitter(
                        chunk_size=self.chunk_size,
                        chunk_overlap=self.chunk_overlap,
                        separators=new_separators,
                        keep_separator=self.keep_separator
                    )
                    other_chunks = other_splitter.split_text(s)
                    final_chunks.extend(other_chunks)
        if good_splits:
            merged = self._merge_splits(good_splits, _separator)
            final_chunks.extend(merged)
        return final_chunks

    def _split_text_with_regex(self, text: str, separator: str, keep_separator: bool):
        if separator:
            if keep_separator:
                splits = text.split(separator)
                res = []
                for i, part in enumerate(splits):
                    if i == 0:
                        if part: res.append(part)
                    else:
                        res.append(separator + part)
                return res
            else:
                return text.split(separator)
        return list(text)

    def _merge_splits(self, splits, separator):
        docs = []
        current_doc = []
        total = 0
        for d in splits:
            _len = len(d)
            if total + _len + (len(separator) if len(current_doc) > 0 else 0) > self.chunk_size:
                if total > 0:
                    doc = "".join(current_doc).strip()
                    if doc:
                        docs.append(doc)
                    while total > self.chunk_overlap or (
                        total + _len + (len(separator) if len(current_doc) > 0 else 0) > self.chunk_size
                        and total > 0
                    ):
                        total -= len(current_doc[0])
                        current_doc = current_doc[1:]
            current_doc.append(d)
            total += _len
        doc = "".join(current_doc).strip()
        if doc:
            docs.append(doc)
        return docs

# Repository chunker function from stage1_corpus/06_chunk_text.py
def recursive_char_split_repo(text: str, chunk_size: int = 2000, chunk_overlap: int = 200, min_chunk_len: int = 50):
    separators = ["\n\n", "\n", ". ", " ", ""]
    def _split(t: str, sep_idx: int):
        if len(t) <= chunk_size:
            return [t] if len(t.strip()) >= min_chunk_len else []
        if sep_idx >= len(separators):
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
                    chunks.extend(_split(part, sep_idx + 1))
                    current = ""
                else:
                    current = part
        if current and len(current.strip()) >= min_chunk_len:
            chunks.append(current.strip())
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

# Production chunker function from analysis/07_scripts/01_preprocess/02_chunk_text.py
def chunk_production(text: str, doc_id: str, chunk_size: int = 2000, chunk_overlap: int = 200):
    splitter = StandaloneRecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
        keep_separator=True
    )
    chunks = splitter.split_text(text)
    return [(f"{doc_id}_{i:04d}", c) for i, c in enumerate(chunks)]

def main():
    print("=" * 80)
    print("P2.1: CHUNKER EQUIVALENCE AUDIT")
    print("=" * 80)

    # Load all_chunks.parquet
    chunks_path = "analysis/01_data/processed/chunks/all_chunks.parquet"
    if not os.path.exists(chunks_path):
        chunks_path = "data/corpus/all_chunks.parquet"
    df_parquet = pd.read_parquet(chunks_path)
    parquet_by_doc = df_parquet.groupby("pmid")
    print(f"Loaded all_chunks.parquet with {len(df_parquet)} chunks across {len(parquet_by_doc)} unique documents.")

    # Load gold papers
    gold_csv = "data/benchmark/gold_papers_189_types.csv"
    if os.path.exists(gold_csv):
        gold_df = pd.read_csv(gold_csv)
        id_col = "Gold_Paper_ID" if "Gold_Paper_ID" in gold_df.columns else ("pmid" if "pmid" in gold_df.columns else gold_df.columns[0])
        gold_docs = set([str(x).strip() for x in gold_df[id_col].dropna().tolist()])
    else:
        gold_docs = set()
    print(f"Loaded {len(gold_docs)} gold documents from benchmark.")

    cleaned_dir = "analysis/01_data/intermediate/cleaned_text"
    if not os.path.exists(cleaned_dir):
        print(f"Error: {cleaned_dir} not found.")
        sys.exit(1)

    all_cleaned_files = sorted(glob.glob(os.path.join(cleaned_dir, "*.txt")))
    print(f"Found {len(all_cleaned_files)} cleaned text files.")

    # Select target docs: all gold documents present + additional to reach 250 docs
    target_files = []
    for f in all_cleaned_files:
        bname = os.path.splitext(os.path.basename(f))[0]
        if bname in gold_docs or bname.replace("PMC", "") in gold_docs or f"PMC{bname}" in gold_docs:
            target_files.append(f)
            
    # Add abstract docs (PMID*.txt) and others to reach 250
    for f in all_cleaned_files:
        if len(target_files) >= 250:
            break
        if f not in target_files:
            target_files.append(f)

    print(f"Auditing chunker equivalence on {len(target_files)} documents...")

    audit_records = []
    repo_total_chunks = 0
    prod_total_chunks = 0
    parquet_total_chunks = 0
    prod_exact_match_chunks = 0
    repo_exact_match_chunks = 0

    for fpath in tqdm(target_files, desc="Auditing Chunks"):
        doc_id = os.path.splitext(os.path.basename(fpath))[0]
        with open(fpath, "r", encoding="utf-8") as f:
            text = f.read()

        # 1. Parquet stored chunks
        if doc_id in parquet_by_doc.groups:
            p_sub = parquet_by_doc.get_group(doc_id).sort_values("chunk_id")
            p_chunks = list(zip(p_sub["chunk_id"].tolist(), p_sub["text"].tolist()))
        else:
            p_chunks = []

        # 2. Production chunker
        prod_chunks = chunk_production(text, doc_id, chunk_size=2000, chunk_overlap=200)

        # 3. Repository chunker
        repo_chunks_text = recursive_char_split_repo(text, chunk_size=2000, chunk_overlap=200, min_chunk_len=50)
        repo_chunks = [(f"{doc_id}#c{i}", c) for i, c in enumerate(repo_chunks_text)]

        n_p = len(p_chunks)
        n_prod = len(prod_chunks)
        n_repo = len(repo_chunks)

        parquet_total_chunks += n_p
        prod_total_chunks += n_prod
        repo_total_chunks += n_repo

        # Text equality with parquet for production
        prod_matches = 0
        if n_p == n_prod:
            for (_, t1), (_, t2) in zip(prod_chunks, p_chunks):
                if t1.strip() == t2.strip():
                    prod_matches += 1
        prod_exact_match_chunks += prod_matches

        # Text equality with parquet for repo
        repo_matches = 0
        if n_p == n_repo:
            for (_, t1), (_, t2) in zip(repo_chunks, p_chunks):
                if t1.strip() == t2.strip():
                    repo_matches += 1
        repo_exact_match_chunks += repo_matches

        is_gold = (doc_id in gold_docs or doc_id.replace("PMC", "") in gold_docs or f"PMC{doc_id}" in gold_docs)
        audit_records.append({
            "doc_id": doc_id,
            "is_gold": is_gold,
            "parquet_chunk_count": n_p,
            "prod_chunk_count": n_prod,
            "repo_chunk_count": n_repo,
            "prod_count_equal": (n_p == n_prod),
            "repo_count_equal": (n_p == n_repo),
            "prod_exact_match_count": prod_matches,
            "repo_exact_match_count": repo_matches,
            "prod_id_format": prod_chunks[0][0] if prod_chunks else "EMPTY",
            "repo_id_format": repo_chunks[0][0] if repo_chunks else "EMPTY",
            "parquet_id_format": p_chunks[0][0] if p_chunks else "EMPTY"
        })

    audit_df = pd.DataFrame(audit_records)
    out_dir = "documentation/pull/round33/tables"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "chunker_equivalence_250docs.csv")
    audit_df.to_csv(out_path, index=False)

    print("\n" + "=" * 80)
    print("CHUNKER EQUIVALENCE AUDIT RESULTS (250 DOCUMENTS)")
    print("=" * 80)
    print(f"Total Parquet chunks:          {parquet_total_chunks}")
    print(f"Total Production chunks:       {prod_total_chunks}")
    print(f"Total Repository chunks:       {repo_total_chunks}")
    print(f"Production exact match chunks: {prod_exact_match_chunks}/{parquet_total_chunks} ({prod_exact_match_chunks/max(1,parquet_total_chunks)*100:.2f}%)")
    print(f"Repository exact match chunks: {repo_exact_match_chunks}/{parquet_total_chunks} ({repo_exact_match_chunks/max(1,parquet_total_chunks)*100:.2f}%)")
    print(f"Production doc count matches:  {audit_df['prod_count_equal'].sum()}/{len(audit_df)} ({audit_df['prod_count_equal'].mean()*100:.2f}%)")
    print(f"Repository doc count matches:  {audit_df['repo_count_equal'].sum()}/{len(audit_df)} ({audit_df['repo_count_equal'].mean()*100:.2f}%)")
    print(f"Production ID format:          {audit_df['prod_id_format'].iloc[0]} (matches Parquet: {audit_df['prod_id_format'].iloc[0] == audit_df['parquet_id_format'].iloc[0]})")
    print(f"Repository ID format:          {audit_df['repo_id_format'].iloc[0]} (matches Parquet: {audit_df['repo_id_format'].iloc[0] == audit_df['parquet_id_format'].iloc[0]})")
    print(f"\nSaved full per-document audit to: {out_path}")

if __name__ == "__main__":
    main()
