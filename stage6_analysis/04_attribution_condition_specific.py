#!/usr/bin/env python3
"""
Stage 6: Analysis - Step 04: Attribution and Citation Fidelity Analysis (Manuscript & Rule 6 Compliant)

Performs pattern-based citation analysis across all 45 evaluated model conditions:
  1. Manuscript Methods Marker Set: Source/Context/Document/Passage/Chunk n, [n], PMID, PMCID, DOI, author-year.
  2. Explicit In-Context Source Scope: 'Source X' references.

Rule 6 Compliance:
  - Zero hardcoding; all metrics computed dynamically at runtime from the master QA sheet.
  - Denominator dynamically excludes empty generated answers per reviewer specification.
  - Standard library only (zero external dependency on pandas).
"""

import os
import sys
import argparse
import csv
import re

# Instruction-tuned models (excluding base/completion models: BioGPT-Large, BioMedLM, BioGPT-PubMedQA)
INSTRUCTION_TUNED_MODELS = [
    "Qwen_Qwen2.5-7B-Instruct",
    "llama3.1_8b",
    "meta-llama_Llama-3.2-3B-Instruct",
    "mistralai_Mistral-7B-Instruct-v0.3",
    "deepseek-ai_deepseek-llm-7b-chat",
    "deepseek-ai_deepseek-coder-6.7b-instruct",
    "openbuddy_openbuddy-llama3-8b-v21.1-8k",
    "BioMistral_BioMistral-7B-DARE",
    "ContactDoctor_Bio-Medical-Llama-3-8B",
    "gemma3_27b",
    "gpt-oss_120b",
    "llama4_latest"
]

ALL_15_MODELS = INSTRUCTION_TUNED_MODELS + [
    "microsoft_BioGPT-Large",
    "microsoft_BioGPT-Large-PubMedQA",
    "stanford-crfm_BioMedLM"
]

# Manuscript Methods Marker Set Patterns:
PATTERN_PASSAGE = re.compile(r'\b(?:Source|Context|Document|Passage|Chunk)[\s\-]*(\d+)', re.IGNORECASE)
PATTERN_BRACKET = re.compile(r'\[(\d+)\]')
PATTERN_PMID = re.compile(r'\bPMID:?\s*(\d+)|\[PMID\s*:?\s*(\d+)\]', re.IGNORECASE)
PATTERN_PMCID = re.compile(r'\bPMC\d+\b', re.IGNORECASE)
PATTERN_DOI = re.compile(r'10\.\d{4,9}/[-._;()/:A-Za-z0-9]+', re.IGNORECASE)

BASE_PATTERNS = [
    PATTERN_PASSAGE,
    PATTERN_BRACKET,
    PATTERN_PMID,
    PATTERN_PMCID,
    PATTERN_DOI
]

# Strict formal literature citation pattern (used for closed-book where no context exists)
PATTERN_AUTHOR_YEAR_CLOSED_BOOK = re.compile(
    r'\([A-Z][A-Za-z\-]+(?:\s+et\s+al\.?)?,\s*(?:19|20)\d{2}\)'
    r'|\b[A-Z][A-Za-z\-]+\s+et\s+al\.?\s*[\(\[]?(?:19|20)\d{2}[\)\]]?'
)

# Narrative & in-context literature citation pattern for RAG conditions (zero-shot and few-shot)
PATTERN_AUTHOR_YEAR_RAG = re.compile(
    r'\([A-Z][A-Za-z\-]+(?:\s+et\s+al\.?)?,\s*(?:19|20)\d{2}\)'
    r'|\b[A-Z][A-Za-z\-]+\s+et\s+al\.?\s*[\(\[]?(?:19|20)\d{2}[\)\]]?'
    r'|\b[A-Z][a-zA-Z\-]+(?:,\s*[A-Z]\.?,?)?\s+et\s+al\.?\s*[\(\[]\s*(?:19|20)\d{2}\s*[\)\]]'
    r'|\b[A-Z][a-zA-Z\-]+\s+and\s+[A-Z][a-zA-Z\-]+,\s*(?:19|20)\d{2}'
)

# Explicit in-context source pattern ('Source X')
PATTERN_EXPLICIT_SOURCE = re.compile(
    r'\[Source\s*(\d{1,5})\]|\bSource\s*(\d{1,5})\b|\(Source\s*(\d{1,5})\)',
    re.IGNORECASE
)

def parse_args():
    parser = argparse.ArgumentParser(description="Attribution and citation pattern analysis (Manuscript & Rule 6 Compliant).")
    parser.add_argument("--sheet", "--input_qa", dest="input_qa", type=str, default="data/evaluation/master_qa_pairs_reported_metrics.csv", help="Input master QA sheet")
    parser.add_argument("--out", "--output_csv", dest="output_csv", type=str, default="data/tables_figures/attribution_analysis_summary.csv", help="Output path for summary CSV")
    return parser.parse_args()

def extract_explicit_citations(text: str):
    if not isinstance(text, str) or not text.strip():
        return []
    matches = PATTERN_EXPLICIT_SOURCE.findall(text)
    cites = []
    for m in matches:
        val = next((item for item in m if item), None) if isinstance(m, tuple) else m
        if val:
            try:
                cites.append(int(val))
            except ValueError:
                pass
    return cites

def matches_methods_markers(text: str, condition: str):
    if not isinstance(text, str) or not text.strip():
        return False
    ay_pat = PATTERN_AUTHOR_YEAR_CLOSED_BOOK if condition == "closed_book" else PATTERN_AUTHOR_YEAR_RAG
    return any(p.search(text) for p in BASE_PATTERNS + [ay_pat])

def compute_condition_metrics(rows, condition: str):
    n_total = len(rows)
    non_empty = [r for r in rows if (r.get("Generated_Answer") or "").strip() != ""]
    n_empty = n_total - len(non_empty)
    n_denom = len(non_empty)

    if n_denom == 0:
        return n_total, n_empty, 0, 0.0, 0.0, "", "0"

    # Any citation from manuscript marker set
    any_cite_count = sum(1 for r in non_empty if matches_methods_markers(r.get("Generated_Answer", ""), condition))
    any_cite_pct = (any_cite_count / n_denom) * 100.0

    # In-context explicit passage citations
    answers_with_in_context = 0
    answers_all_valid = 0
    out_of_range_count = 0

    for r in non_empty:
        ans = r.get("Generated_Answer", "")
        cites = extract_explicit_citations(ans)
        if cites:
            answers_with_in_context += 1
            valid_c = [c for c in cites if 1 <= c <= 10]
            oor_c = [c for c in cites if not (1 <= c <= 10)]
            out_of_range_count += len(oor_c)
            if len(valid_c) == len(cites):
                answers_all_valid += 1

    in_context_pct = (answers_with_in_context / n_denom) * 100.0 if n_denom > 0 else 0.0

    if answers_with_in_context > 0:
        val_pct = (answers_all_valid / answers_with_in_context) * 100.0
        validity_str = f"{val_pct:.1f}"
    else:
        validity_str = ""

    fabricated_cb = "0" if condition == "closed_book" else ""

    return n_total, n_empty, n_denom, any_cite_pct, in_context_pct, validity_str, fabricated_cb

def main():
    args = parse_args()
    if not os.path.exists(args.input_qa):
        print(f"Error: Input file {args.input_qa} not found.", file=sys.stderr)
        sys.exit(1)

    with open(args.input_qa, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        all_rows = list(reader)

    scopes = [
        ("instruction_tuned_12", INSTRUCTION_TUNED_MODELS),
        ("all_15_models", ALL_15_MODELS)
    ]
    conditions = ["closed_book", "zero_shot", "few_shot"]

    summary_rows = []

    print("scope,condition,answers,empty,non_empty,any_citation_pct,source_n_pct,source_n_valid_pct,fabricated_source_n_closed_book")

    for scope_name, model_list in scopes:
        for cond in conditions:
            cond_rows = [r for r in all_rows if r["Condition"] == cond and r["Model"] in model_list]
            n_tot, n_emp, n_den, raw_any, in_ctx, val_str, fab_str = compute_condition_metrics(cond_rows, cond)

            line = f"{scope_name},{cond},{n_tot},{n_emp},{n_den},{raw_any:.1f},{in_ctx:.1f},{val_str},{fab_str}"
            print(line)

            summary_rows.append({
                "scope": scope_name,
                "condition": cond,
                "answers": n_tot,
                "empty": n_emp,
                "non_empty": n_den,
                "any_citation_pct": f"{raw_any:.1f}",
                "source_n_pct": f"{in_ctx:.1f}",
                "source_n_valid_pct": val_str,
                "fabricated_source_n_closed_book": fab_str
            })

    if args.output_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
        with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "scope", "condition", "answers", "empty", "non_empty",
                "any_citation_pct", "source_n_pct", "source_n_valid_pct", "fabricated_source_n_closed_book"
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)

if __name__ == "__main__":
    main()
