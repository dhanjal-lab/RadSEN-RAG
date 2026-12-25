#!/usr/bin/env python3
"""
Stage 1: Corpus Construction - Step 02: PMC XML Downloader
Fetches open-access PMC XML articles for indexed PMC documents.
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
    parser = argparse.ArgumentParser(description="Download PMC XML articles for open-access papers.")
    parser.add_argument("--config", type=str, default="configs/paths.yaml", help="Path to paths.yaml")
    parser.add_argument("--input_csv", type=str, default="data/corpus/indexed_documents_5432.csv", help="Input documents CSV")
    parser.add_argument("--output_dir", type=str, default="data/corpus/raw_xml", help="Directory to save downloaded XMLs")
    parser.add_argument("--max_download", type=int, default=None, help="Optional limit on downloads for testing")
    return parser.parse_args()

def get_oa_download_link(pmcid: str) -> str:
    """Queries PMC OA API for direct XML archive URL."""
    url = f"https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id={pmcid}"
    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code == 200:
            root = ET.fromstring(resp.content)
            for link in root.findall(".//link"):
                if link.get("format") == "xml":
                    return link.get("href")
    except Exception as e:
        pass
    return None

def download_xml(pmcid: str, output_dir: str) -> bool:
    target_path = os.path.join(output_dir, f"{pmcid}.xml")
    if os.path.exists(target_path):
        return True
    
    # Direct efetch fallback for single article XML
    efetch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}&retmode=xml"
    try:
        resp = requests.get(efetch_url, timeout=30)
        if resp.status_code == 200 and b"<article" in resp.content:
            with open(target_path, "wb") as f:
                f.write(resp.content)
            return True
    except Exception as e:
        print(f"Failed to download {pmcid}: {e}")
    return False

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.read_csv(args.input_csv)
    pmc_docs = df[df["doc_type"] == "pmc_xml"] if "doc_type" in df.columns else df[df["doc_id"].str.startswith("PMC")]
    
    if args.max_download:
        pmc_docs = pmc_docs.head(args.max_download)
        
    print(f"Downloading PMC XMLs for {len(pmc_docs)} documents into {args.output_dir}...")
    success = 0
    for _, row in tqdm(pmc_docs.iterrows(), total=len(pmc_docs)):
        doc_id = str(row["doc_id"])
        if download_xml(doc_id, args.output_dir):
            success += 1
        time.sleep(0.34) # Respect NCBI 3 requests/sec rate limit
        
    print(f"Downloaded {success}/{len(pmc_docs)} XML files.")

if __name__ == "__main__":
    main()
