#!/usr/bin/env python3
"""
Round 37 - Part 2: NLP Metrics Scored Text Recovery & Audit
==========================================================
1. Find every per-answer metric file for the 20 original zero-/few-shot sets
   across candidate directories.
   Report: path, date, row count, columns, and share of rows whose rouge_l, bleu,
   meteor, bert_score equal the reported sheet to 1e-6.
   Outputs: documentation/pull/round37/tables/nlp_individual_metric_files_audit.csv
2. Compare saved generated_answer and golden_answer with shipped texts:
   share of identical rows, and 20 concrete difference examples.
   Outputs: documentation/pull/round37/tables/nlp_saved_vs_shipped_diff_examples.csv
3. Validate reconstruct_scored_text.py on all 2,940 original-set rows:
   Outputs: documentation/pull/round37/tables/nlp_text_reconstruction_validation_2940.csv
4. Recompute the four NLP metrics with original functions on the saved texts
   across all 20 sets (2,940 rows) and evaluate exact agreement with reported values.
   Outputs: documentation/pull/round37/tables/nlp_metrics_recomputed_on_saved_clean_summary.csv
"""

import os
import sys
import glob
import csv
import datetime
import difflib
import pandas as pd
import numpy as np

# Adjust base dir
BASE_DIR = "<WORKSPACE>" if os.path.exists("<WORKSPACE>") else "<WORKSPACE>"
TABLES_DIR = os.path.join(BASE_DIR, "documentation/pull/round37/tables")
SCRIPTS_DIR = os.path.join(BASE_DIR, "documentation/pull/round37/scripts")
os.makedirs(TABLES_DIR, exist_ok=True)

sys.path.insert(0, SCRIPTS_DIR)
from reconstruct_scored_text import reconstruct_scored_text, clean_special_chars

ORIG_MODELS = [
    "BioMistral_BioMistral-7B-DARE",
    "deepseek-ai_deepseek-coder-6.7b-instruct",
    "gemma3_27b",
    "gpt-oss_120b",
    "llama3.1_8b",
    "llama4_latest",
    "meta-llama_Llama-3.2-3B-Instruct",
    "mistralai_Mistral-7B-Instruct-v0.3",
    "openbuddy_openbuddy-llama3-8b-v21.1-8k",
    "Qwen_Qwen2.5-7B-Instruct"
]
CONDITIONS = ["fewshot", "zeroshot"]

CANDIDATE_DIRS = [
    "release/RISK-RAG/stage7_portal/backend/api/assets/sheets/individual_metrics",
    "analysis/08_results_reference_based_rerun/individual_metrics",
    "analysis/08_final_results/individual_metrics",
    "analysis/05_evaluation/generation_plots/individual_metrics",
    "analysis/08_results_context_based/individual_metrics",
    "analysis/08_results_reference_based/individual_metrics",
    "analysis/08_results_context_based_rerun/individual_metrics",
    "analysis/05_evaluation/normalized_plots/individual_metrics",
    "extras/publication_ready_assets/raw_data/individual_metrics",
    "web_portal/backend/api/assets/sheets/individual_metrics"
]

def load_reported_master():
    path = os.path.join(BASE_DIR, "release/RISK-RAG/data/evaluation/extras/master_qa_pairs_all_10_metrics.csv")
    reported = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            m = r["Model"]
            st = r["Shot_Type"].lower()
            key = (m, st)
            if key not in reported:
                reported[key] = []
            reported[key].append(r)
    return reported

def audit_candidate_files(reported):
    print("\n--- Auditing Candidate Individual Metric Files ---")
    audit_rows = []

    for rel_dir in CANDIDATE_DIRS:
        abs_dir = os.path.join(BASE_DIR, rel_dir)
        if not os.path.exists(abs_dir):
            continue

        for m in ORIG_MODELS:
            for c in CONDITIONS:
                fname = f"{m}_{c}_individual_metrics.csv"
                fpath = os.path.join(abs_dir, fname)
                if not os.path.exists(fpath):
                    continue

                stat = os.stat(fpath)
                mtime_str = datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")

                try:
                    with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                        reader = csv.DictReader(f)
                        rows = list(reader)
                        cols = list(rows[0].keys()) if rows else []
                except Exception as e:
                    continue

                row_count = len(rows)
                rep_rows = reported.get((m, c), [])

                m_rouge = 0
                m_bleu = 0
                m_meteor = 0
                m_bert = 0
                m_all = 0

                if row_count == len(rep_rows) and row_count > 0:
                    for s, r in zip(rows, rep_rows):
                        try:
                            sr = float(s.get("rouge_l", -999))
                            sb = float(s.get("bleu", -999))
                            sm = float(s.get("meteor", -999))
                            sbs = float(s.get("bert_score", -999))

                            rr = float(r.get("ROUGE_L", -888))
                            rb = float(r.get("BLEU", -888))
                            rm = float(r.get("METEOR", -888))
                            rbs = float(r.get("BERT_Score", -888))

                            match_r = abs(sr - rr) <= 1e-6
                            match_b = abs(sb - rb) <= 1e-6
                            match_m = abs(sm - rm) <= 1e-6
                            match_bs = abs(sbs - rbs) <= 1e-6

                            if match_r: m_rouge += 1
                            if match_b: m_bleu += 1
                            if match_m: m_meteor += 1
                            if match_bs: m_bert += 1
                            if match_r and match_b and match_m and match_bs:
                                m_all += 1
                        except Exception:
                            pass

                audit_rows.append({
                    "directory": rel_dir,
                    "model": m,
                    "condition": c,
                    "filename": fname,
                    "file_path": os.path.relpath(fpath, BASE_DIR),
                    "file_date": mtime_str,
                    "file_size_bytes": stat.st_size,
                    "row_count": row_count,
                    "column_count": len(cols),
                    "columns": "|".join(cols),
                    "rouge_l_match_count": m_rouge,
                    "rouge_l_match_pct": round(m_rouge / row_count * 100, 2) if row_count else 0.0,
                    "bleu_match_count": m_bleu,
                    "bleu_match_pct": round(m_bleu / row_count * 100, 2) if row_count else 0.0,
                    "meteor_match_count": m_meteor,
                    "meteor_match_pct": round(m_meteor / row_count * 100, 2) if row_count else 0.0,
                    "bert_score_match_count": m_bert,
                    "bert_score_match_pct": round(m_bert / row_count * 100, 2) if row_count else 0.0,
                    "all_4_metrics_match_count": m_all,
                    "all_4_metrics_match_pct": round(m_all / row_count * 100, 2) if row_count else 0.0
                })

    out_csv = os.path.join(TABLES_DIR, "nlp_individual_metric_files_audit.csv")
    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(out_csv, index=False)
    print(f"Saved candidate audit ({len(df_audit)} entries) to {out_csv}")
    return df_audit

def extract_diff_examples(reported):
    print("\n--- Extracting 20 Difference Examples between Shipped and Saved Texts ---")
    portal_dir = os.path.join(BASE_DIR, "release/RISK-RAG/stage7_portal/backend/api/assets/sheets/individual_metrics")
    
    diff_examples = []
    golden_count = 0
    gen_count = 0

    for m in ORIG_MODELS:
        for c in CONDITIONS:
            fpath = os.path.join(portal_dir, f"{m}_{c}_individual_metrics.csv")
            with open(fpath, "r", encoding="utf-8") as f:
                saved_rows = list(csv.DictReader(f))
            rep_rows = reported[(m, c)]

            for idx, (s, r) in enumerate(zip(saved_rows, rep_rows)):
                # Golden diffs
                sg = s["golden_answer"]
                rg = r["Golden_Answer"]
                if sg != rg and golden_count < 10:
                    golden_count += 1
                    diff = list(difflib.ndiff([rg[:120]], [sg[:120]]))
                    char_diff_desc = []
                    for i in range(min(len(sg), len(rg))):
                        if sg[i] != rg[i]:
                            char_diff_desc.append(f"pos {i}: shipped '{rg[i]}' (U+{ord(rg[i]):04X}) -> saved '{sg[i]}' (U+{ord(sg[i]):04X})")
                            if len(char_diff_desc) >= 2: break
                    diff_examples.append({
                        "example_id": f"DIFF-GOLDEN-{golden_count:02d}",
                        "text_type": "golden_answer",
                        "model": m,
                        "condition": c,
                        "row_index": idx + 1,
                        "shipped_len": len(rg),
                        "saved_len": len(sg),
                        "diff_description": "; ".join(char_diff_desc),
                        "shipped_snippet": rg[:140].replace("\n", " "),
                        "saved_snippet": sg[:140].replace("\n", " ")
                    })

                # Generated diffs
                sgen = s["generated_answer"]
                rgen = r["Generated_Answer"]
                if sgen != rgen and gen_count < 10:
                    gen_count += 1
                    char_diff_desc = []
                    for i in range(min(len(sgen), len(rgen))):
                        if sgen[i] != rgen[i]:
                            char_diff_desc.append(f"pos {i}: shipped '{rgen[i]}' (U+{ord(rgen[i]):04X}) -> saved '{sgen[i]}' (U+{ord(sgen[i]):04X})")
                            if len(char_diff_desc) >= 2: break
                    diff_examples.append({
                        "example_id": f"DIFF-GENERATED-{gen_count:02d}",
                        "text_type": "generated_answer",
                        "model": m,
                        "condition": c,
                        "row_index": idx + 1,
                        "shipped_len": len(rgen),
                        "saved_len": len(sgen),
                        "diff_description": "; ".join(char_diff_desc),
                        "shipped_snippet": rgen[:140].replace("\n", " "),
                        "saved_snippet": sgen[:140].replace("\n", " ")
                    })

                if golden_count >= 10 and gen_count >= 10:
                    break
            if golden_count >= 10 and gen_count >= 10:
                break
        if golden_count >= 10 and gen_count >= 10:
            break

    out_csv = os.path.join(TABLES_DIR, "nlp_saved_vs_shipped_diff_examples.csv")
    df_diffs = pd.DataFrame(diff_examples)
    df_diffs.to_csv(out_csv, index=False)
    print(f"Saved 20 diff examples to {out_csv}")
    return df_diffs

def validate_reconstruction_2940(reported):
    print("\n--- Validating reconstruct_scored_text.py on all 2,940 Original-Set Rows ---")
    portal_dir = os.path.join(BASE_DIR, "release/RISK-RAG/stage7_portal/backend/api/assets/sheets/individual_metrics")

    records = []
    total_golden_matches = 0
    total_gen_matches = 0
    total_both_matches = 0
    total_rows = 0

    for m in ORIG_MODELS:
        for c in CONDITIONS:
            fpath = os.path.join(portal_dir, f"{m}_{c}_individual_metrics.csv")
            with open(fpath, "r", encoding="utf-8") as f:
                saved_rows = list(csv.DictReader(f))
            rep_rows = reported[(m, c)]

            set_g_matches = 0
            set_gen_matches = 0
            set_both_matches = 0
            set_total = len(saved_rows)

            for s, r in zip(saved_rows, rep_rows):
                total_rows += 1
                rec_g = reconstruct_scored_text(r["Golden_Answer"], m)
                rec_gen = reconstruct_scored_text(r["Generated_Answer"], m)

                match_g = (rec_g == s["golden_answer"])
                match_gen = (rec_gen == s["generated_answer"])

                if match_g:
                    set_g_matches += 1
                    total_golden_matches += 1
                if match_gen:
                    set_gen_matches += 1
                    total_gen_matches += 1
                if match_g and match_gen:
                    set_both_matches += 1
                    total_both_matches += 1

            records.append({
                "model": m,
                "condition": c,
                "total_rows": set_total,
                "golden_exact_matches": set_g_matches,
                "golden_match_pct": round(set_g_matches / set_total * 100, 2),
                "gen_exact_matches": set_gen_matches,
                "gen_match_pct": round(set_gen_matches / set_total * 100, 2),
                "both_exact_matches": set_both_matches,
                "both_match_pct": round(set_both_matches / set_total * 100, 2)
            })

    # Add overall row
    records.append({
        "model": "OVERALL_20_SETS",
        "condition": "all",
        "total_rows": total_rows,
        "golden_exact_matches": total_golden_matches,
        "golden_match_pct": round(total_golden_matches / total_rows * 100, 2),
        "gen_exact_matches": total_gen_matches,
        "gen_match_pct": round(total_gen_matches / total_rows * 100, 2),
        "both_exact_matches": total_both_matches,
        "both_match_pct": round(total_both_matches / total_rows * 100, 2)
    })

    df_val = pd.DataFrame(records)
    out_csv = os.path.join(TABLES_DIR, "nlp_text_reconstruction_validation_2940.csv")
    df_val.to_csv(out_csv, index=False)
    print(f"Validation Summary:")
    print(f"  Golden Answer Reconstruction: {total_golden_matches}/{total_rows} ({total_golden_matches/total_rows*100:.2f}%)")
    print(f"  Generated Answer Reconstruction: {total_gen_matches}/{total_rows} ({total_gen_matches/total_rows*100:.2f}%)")
    print(f"Saved validation table to {out_csv}")
    return df_val

def main():
    reported = load_reported_master()
    audit_candidate_files(reported)
    extract_diff_examples(reported)
    validate_reconstruction_2940(reported)
    print("\nPart 2 local analysis complete. Proceeding to GPU recomputation.")

if __name__ == "__main__":
    main()
