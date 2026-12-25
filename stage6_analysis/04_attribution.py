#!/usr/bin/env python3
"""RadSEN-RAG stage 6 / step 04: citation rate and citation validity (the analysis reported in the paper).

Usage:
    python3 stage6_analysis/04_attribution.py \
        --sheet data/evaluation/master_qa_pairs_reported_metrics.csv \
        --out data/tables_figures/attribution_analysis_summary.csv

Definitions (as in Methods):
- Empty answers are excluded from all denominators.
- any_citation: the answer contains any source marker:
  "Source|Context|Document|Passage|Chunk n", "[n]" / "[n, m]" / "[n-m]", "PMID n", "PMCn", a DOI,
  or an author-year citation ("Smith et al., 2015").
- source_ref: the answer cites "Source n". In the RAG prompts the n-th retrieved passage is labelled
  "Source n", so a RAG citation with every n in 1..10 points to a passage that was supplied.
  In closed-book answers no sources exist, so any "Source n" would be fabricated.
- "Instruction-tuned" excludes BioGPT-Large, BioGPT-Large-PubMedQA and BioMedLM (completion models
  that reproduce the prompt, so "Source n" in their output is echoed context, not attribution).
No targets are hard-coded; all numbers are computed from the sheet.
"""
import argparse, collections, csv, re

csv.field_size_limit(10**9)
COMPLETION_MODELS = {"microsoft_BioGPT-Large", "microsoft_BioGPT-Large-PubMedQA", "stanford-crfm_BioMedLM"}
CONDITIONS = ["closed_book", "zero_shot", "few_shot"]
P_SRC = re.compile(r"\bSource\s*#?\s*(\d+)", re.I)
P_ANY = re.compile(
    r"\b(Source|Context|Document|Passage|Chunk)\s*#?\s*\d+"
    r"|\[\d+(?:\s*[,\-–]\s*\d+)*\]"
    r"|PMID\s*:?\s*\d{4,9}"
    r"|\bPMC\d{4,9}"
    r"|\b10\.\d{4,9}/\S+"
    r"|\b[A-Z][A-Za-z\-]+ et al\.?,?\s*\(?(?:19|20)\d\d", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default="data/evaluation/master_qa_pairs_reported_metrics.csv")
    ap.add_argument("--out", default="data/tables_figures/attribution_analysis_summary.csv")
    a = ap.parse_args()

    st = collections.defaultdict(collections.Counter)
    for r in csv.DictReader(open(a.sheet, encoding="utf-8")):
        ans = (r["Generated_Answer"] or "").strip()
        for scope in ("all_15_models", "instruction_tuned_12"):
            if scope == "instruction_tuned_12" and r["Model"] in COMPLETION_MODELS:
                continue
            s = st[(scope, r["Condition"])]
            s["answers"] += 1
            if not ans:
                s["empty"] += 1
                continue
            s["non_empty"] += 1
            s["any_citation"] += bool(P_ANY.search(ans))
            nums = [int(n) for n in P_SRC.findall(ans)]
            if nums:
                s["source_ref"] += 1
                if r["Condition"] != "closed_book" and all(1 <= n <= 10 for n in nums):
                    s["source_ref_valid"] += 1

    pct = lambda x, y: round(100 * x / y, 1) if y else ""
    cols = ["scope", "condition", "answers", "empty", "non_empty", "any_citation_pct", "source_n_pct",
            "source_n_valid_pct", "fabricated_source_n_closed_book"]
    rows = []
    for scope in ("instruction_tuned_12", "all_15_models"):
        for c in CONDITIONS:
            s = st[(scope, c)]
            rows.append([scope, c, s["answers"], s["empty"], s["non_empty"], pct(s["any_citation"], s["non_empty"]),
                         pct(s["source_ref"], s["non_empty"]),
                         pct(s["source_ref_valid"], s["source_ref"]) if c != "closed_book" else "",
                         s["source_ref"] if c == "closed_book" else ""])
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(cols); w.writerows(rows)
    print(",".join(cols))
    for row in rows:
        print(",".join(map(str, row)))


if __name__ == "__main__":
    main()
