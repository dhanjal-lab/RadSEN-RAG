#!/usr/bin/env python3
"""
Stage 6: Analysis - Step 01: Manuscript Tables Generation
Generates and displays the exact tables formatted for the manuscript:
  - Table 2: Corpus Composition & Indexing Breakdown
  - Table 3: Retrieval Effectiveness Across Top-k Depths
  - Table 4: Full Model Leaderboard (45 conditions x 7 reported metrics)
  - Table S2: Experimental Settings & Legacy Pipeline Provenance
  - Table S3: Auxiliary Metrics & Standard Deviations
"""

import os
import sys
import argparse
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="Generate manuscript tables.")
    parser.add_argument("--tables_dir", type=str, default="data/tables_figures", help="Directory of table CSVs")
    parser.add_argument("--markdown", action="store_true", help="Print tables in markdown format")
    return parser.parse_args()

def display_table(title, csv_path, print_md=True):
    print("=" * 80)
    print(title)
    print("=" * 80)
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if print_md:
            print(df.to_markdown(index=False))
        else:
            print(df.to_string(index=False))
        print("\n")
    else:
        print(f"File not found: {csv_path}\n")

def main():
    args = parse_args()
    display_table("Table 1: Model Overview & Technical Specifications", os.path.join(args.tables_dir, "table_1_model_overview.csv"))
    display_table("Table 2: Corpus Composition", os.path.join(args.tables_dir, "table_2_corpus_composition.csv"))
    display_table("Table 3: Retrieval Effectiveness (measured; run stage3_retrieval_eval/01_recall_ci_from_hits.py first)", os.path.join(args.tables_dir, "table_3_measured.csv"))
    display_table("Table 4: Model Leaderboard (Primary Benchmark)", os.path.join(args.tables_dir, "table_4_model_leaderboard.csv"))
    display_table("Table S2: Experimental Inference Settings", os.path.join(args.tables_dir, "table_s2_settings_per_set.csv"))
    display_table("Table S3: Auxiliary Performance Metrics", os.path.join(args.tables_dir, "table_s3_auxiliary_metrics.csv"))

if __name__ == "__main__":
    main()
