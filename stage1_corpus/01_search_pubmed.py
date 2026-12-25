#!/usr/bin/env python3
"""
Stage 1: Corpus Construction - Step 01: PubMed Search
Searches PubMed using NCBI E-utilities (esearch) for radiation biology and RERF literature.
Outputs query records with PMIDs and initial metadata.
"""

import os
import sys
import argparse
import yaml
import requests
import xml.etree.ElementTree as ET
import pandas as pd
from typing import List, Dict

def parse_args():
    parser = argparse.ArgumentParser(description="Search PubMed for radiation biology records.")
    parser.add_argument("--config", type=str, default="configs/paths.yaml", help="Path to paths.yaml")
    parser.add_argument("--query", type=str, default="Radiation Effects Research Foundation OR atomic bomb survivors OR ionizing radiation late effects", help="Search query")
    parser.add_argument("--retmax", type=int, default=10000, help="Max results to retrieve")
    parser.add_argument("--output", type=str, default="data/corpus/pubmed_search_results.csv", help="Output CSV path")
    return parser.parse_args()

def search_pubmed(query: str, retmax: int = 10000, email: str = "researcher@example.org") -> List[str]:
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": retmax,
        "retmode": "xml",
        "tool": "radsen_rag_pipeline",
        "email": email
    }
    print(f"Executing PubMed search: '{query}' (retmax={retmax})...")
    resp = requests.get(base_url, params=params, timeout=60)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    id_list = [id_elem.text for id_elem in root.findall(".//IdList/Id") if id_elem.text]
    print(f"Retrieved {len(id_list)} unique PMIDs.")
    return id_list

def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    pmids = search_pubmed(args.query, retmax=args.retmax)
    df = pd.DataFrame({"pmid": pmids})
    df.to_csv(args.output, index=False)
    print(f"Saved {len(df)} PMIDs to {args.output}")

if __name__ == "__main__":
    main()
