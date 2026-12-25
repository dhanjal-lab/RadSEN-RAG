#!/usr/bin/env python3
"""
Stage 1: Corpus Construction - Step 03: PubMed Abstract Fetcher
Fetches structured XML abstracts for the 777 PubMed documents lacking PMC full text.
"""

import os
import sys
import argparse
import time
import requests
import xml.etree.ElementTree as ET
import pandas as pd
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description="Fetch abstracts for indexed PubMed documents.")
    parser.add_argument("--config", type=str, default="configs/paths.yaml", help="Path to paths.yaml")
    parser.add_argument("--input_csv", type=str, default="data/corpus/indexed_documents_5432.csv", help="Input documents CSV")
    parser.add_argument("--output_dir", type=str, default="data/corpus/abstracts_xml", help="Directory to save abstracts")
    parser.add_argument("--batch_size", type=int, default=200, help="E-utilities batch size")
    return parser.parse_args()

def fetch_abstract_batch(pmids, output_dir, email="researcher@example.org"):
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "tool": "radsen_rag_pipeline",
        "email": email
    }
    resp = requests.get(base_url, params=params, timeout=60)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    
    saved = 0
    for article in root.findall(".//PubmedArticle"):
        pmid_elem = article.find(".//MedlineCitation/PMID")
        if pmid_elem is not None and pmid_elem.text:
            pmid = pmid_elem.text
            target_path = os.path.join(output_dir, f"PMID_{pmid}.xml")
            with open(target_path, "wb") as f:
                f.write(ET.tostring(article, encoding="utf-8"))
            saved += 1
    return saved

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.read_csv(args.input_csv)
    abstract_docs = df[df["doc_type"] == "pubmed_abstract"] if "doc_type" in df.columns else df[df["doc_id"].str.startswith("PMID")]
    pmid_list = [str(x).replace("PMID_", "") for x in abstract_docs["doc_id"].tolist()]
    
    print(f"Fetching abstracts for {len(pmid_list)} PMIDs in batches of {args.batch_size}...")
    total_saved = 0
    for i in range(0, len(pmid_list), args.batch_size):
        batch = pmid_list[i : i + args.batch_size]
        saved = fetch_abstract_batch(batch, args.output_dir)
        total_saved += saved
        time.sleep(0.5)
        
    print(f"Successfully saved {total_saved} abstract XMLs to {args.output_dir}.")

if __name__ == "__main__":
    main()
