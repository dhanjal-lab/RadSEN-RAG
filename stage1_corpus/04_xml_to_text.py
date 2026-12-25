#!/usr/bin/env python3
"""
Stage 1: Corpus Construction - Step 04: XML to Text Parser
Parses JATS/PMC and PubMed abstract XML files into structured clean text representations.
"""

import os
import sys
import glob
import argparse
import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup, NavigableString
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description="Parse XML documents into plain text.")
    parser.add_argument("--config", type=str, default="configs/paths.yaml", help="Path to paths.yaml")
    parser.add_argument("--xml_dir", type=str, default="data/corpus/raw_xml", help="Input directory of XMLs")
    parser.add_argument("--output_dir", type=str, default="data/corpus/parsed_text", help="Output directory for text")
    return parser.parse_args()

def extract_pmc_text(soup):
    """Extracts title, abstract, and body sections while dropping references and tables."""
    ignore_tags = {"ref-list", "back", "table-wrap", "fig", "supplementary-material", "inline-graphic"}
    for tag in soup.find_all(list(ignore_tags)):
        tag.decompose()
        
    title = soup.find("article-title")
    title_text = title.get_text(separator=" ", strip=True) if title else ""
    
    abstract = soup.find("abstract")
    abstract_text = abstract.get_text(separator=" ", strip=True) if abstract else ""
    
    body = soup.find("body")
    body_text = body.get_text(separator="\n\n", strip=True) if body else ""
    
    sections = []
    if title_text:
        sections.append(f"# {title_text}")
    if abstract_text:
        sections.append(f"## Abstract\n{abstract_text}")
    if body_text:
        sections.append(f"## Main Text\n{body_text}")
        
    return "\n\n".join(sections)

def extract_pubmed_abstract(soup):
    title = soup.find("ArticleTitle")
    title_text = title.get_text(separator=" ", strip=True) if title else ""
    
    abstract_texts = []
    for ab_sec in soup.find_all("AbstractText"):
        label = ab_sec.get("Label", "")
        text = ab_sec.get_text(separator=" ", strip=True)
        if label:
            abstract_texts.append(f"**{label}**: {text}")
        else:
            abstract_texts.append(text)
            
    sections = []
    if title_text:
        sections.append(f"# {title_text}")
    if abstract_texts:
        sections.append("## Abstract\n" + "\n\n".join(abstract_texts))
        
    return "\n\n".join(sections)

def process_file(xml_path, output_dir):
    basename = os.path.splitext(os.path.basename(xml_path))[0]
    out_path = os.path.join(output_dir, f"{basename}.txt")
    if os.path.exists(out_path):
        return True
    try:
        with open(xml_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        soup = BeautifulSoup(content, "xml")
        if "PMID_" in basename:
            text = extract_pubmed_abstract(soup)
        else:
            text = extract_pmc_text(soup)
            
        if text.strip():
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(text)
            return True
    except Exception as e:
        print(f"Error processing {xml_path}: {e}")
    return False

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    xml_files = glob.glob(os.path.join(args.xml_dir, "*.xml"))
    print(f"Found {len(xml_files)} XML files in {args.xml_dir}...")
    
    processed = 0
    for xml_path in tqdm(xml_files):
        if process_file(xml_path, args.output_dir):
            processed += 1
            
    print(f"Successfully converted {processed}/{len(xml_files)} XML documents to text in {args.output_dir}.")

if __name__ == "__main__":
    main()
