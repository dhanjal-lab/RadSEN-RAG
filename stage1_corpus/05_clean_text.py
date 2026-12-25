#!/usr/bin/env python3
"""
Stage 1: Corpus Construction - Step 05: Text Normalization and Cleaning
Cleans raw extracted text: removes artifacts, decodes HTML entities, normalizes Unicode diacritics,
and strips boilerplate publisher notices.
"""

import os
import sys
import glob
import re
import html
import unicodedata
import argparse
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description="Clean and normalize parsed texts.")
    parser.add_argument("--config", type=str, default="configs/paths.yaml", help="Path to paths.yaml")
    parser.add_argument("--input_dir", type=str, default="data/corpus/parsed_text", help="Directory of parsed text files")
    parser.add_argument("--output_dir", type=str, default="data/corpus/cleaned_text", help="Directory for cleaned text")
    return parser.parse_args()

def clean_text(text: str) -> str:
    # Decode HTML entities (&amp; -> &, &lt; -> <, etc.)
    text = html.unescape(text)
    
    # Normalize unicode to NFC standard
    text = unicodedata.normalize("NFC", text)
    
    # Strip common boilerplate header/footer patterns
    boilerplate_patterns = [
        r"This article is distributed under the terms of the Creative Commons.*?license\.",
        r"Copyright\s+©\s+\d{4}.*?All rights reserved\.",
        r"For commercial re-use, please contact.*?",
        r"Electronic supplementary material.*?is available to authorized users\."
    ]
    for pattern in boilerplate_patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE | re.DOTALL)
        
    # Replace multiple continuous blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    
    # Strip leading/trailing whitespaces per line
    lines = [l.strip() for l in text.split("\n")]
    cleaned = "\n".join(lines).strip()
    return cleaned

def process_file(in_path, out_dir):
    basename = os.path.basename(in_path)
    out_path = os.path.join(out_dir, basename)
    try:
        with open(in_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        cleaned = clean_text(text)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(cleaned)
        return True
    except Exception as e:
        print(f"Error cleaning {in_path}: {e}")
        return False

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    files = glob.glob(os.path.join(args.input_dir, "*.txt"))
    print(f"Cleaning {len(files)} text files from {args.input_dir}...")
    
    count = 0
    for f in tqdm(files):
        if process_file(f, args.output_dir):
            count += 1
            
    print(f"Cleaned {count}/{len(files)} files into {args.output_dir}.")

if __name__ == "__main__":
    main()
