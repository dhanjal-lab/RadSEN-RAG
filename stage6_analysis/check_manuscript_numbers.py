#!/usr/bin/env python3
"""Recompute selected numbers of the final manuscript (v19) from the files in this repository and compare.

    python stage6_analysis/05_build_final_tables.py          # builds the final score sheet and tables (once)
    python stage6_analysis/check_manuscript_numbers.py       # from the repository root

Design rules:
  * every computed value comes from a shipped data file;
  * the claim is typed here next to its place in the manuscript, and compared after rounding the computed value to the claimed
    number of decimals (MATCH = equal after rounding);
  * claims that cannot be recomputed from shipped files are listed at the end as NOT CHECKABLE, not as MATCH.
Scoring basis: NF4 judge, NLP rule H, Faithfulness/Relevance on stored contexts (see PROVENANCE.md).  Exit status 1 if any MISMATCH.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("RADSENRAG_ROOT", ".")
P = lambda *a: os.path.join(ROOT, *a)
sheet = pd.read_csv(P("data/evaluation/final/master_qa_pairs_final_6615.csv"))
hits = pd.concat([pd.read_csv(f) for f in [P("data/retrieval/measured_hits/retrieval_hits_per_question.csv"),
                                          P("data/retrieval/measured_hits/multiquery_hits_per_question.csv"),
                                          P("data/retrieval/measured_hits/crossencoder_hits_per_question.csv")]])
idx = pd.read_csv(P("data/corpus/indexed_documents_5432.csv"))
gold = pd.read_csv(P("data/benchmark/golden_qa.csv"))
CORE = ["Correctness", "Completeness", "Hallucination", "BERT_Score", "METEOR", "ROUGE_L"]
rows = []


def claim(name, source, claimed, computed, decimals=None):
    ok = (round(float(computed), decimals) == float(claimed)) if decimals is not None else (computed == claimed)
    rows.append((name, source, claimed, computed if decimals is None else round(float(computed), max(decimals, 4)), "MATCH" if ok else "MISMATCH"))


def composite_df(d):
    m = d.groupby("Model")[CORE].mean()
    return ((m - m.min()) / (m.max() - m.min())).mean(axis=1)


def ci(cond, a, b, n=1000, seed=2026):
    d = sheet[sheet.Condition == cond].set_index("Question_Number").sort_index()
    qs = np.sort(d.index.unique())
    assert len(qs) == 147
    np.random.seed(seed)
    out = []
    for _ in range(n):
        s = d.loc[np.random.choice(qs, 147, replace=True)]
        c = composite_df(s)
        out.append(c[a] - c[b])
    return np.percentile(out, 2.5), np.percentile(out, 97.5)


Q, G, L = "Qwen_Qwen2.5-7B-Instruct", "gemma3_27b", "llama4_latest"
# corpus and benchmark
claim("indexed documents", "Table 2 / Methods", 5432, len(idx))
claim("indexed documents that are among the 7,301 records", "Methods 2.1 (v19)", 4166, int(idx.in_records_7301.sum()))
claim("benchmark questions", "Methods", 147, gold.shape[0])
claim("unique gold papers", "Methods", 189, gold.gold_pmids.astype(str).str.split(r"[;,|]").explode().str.strip().nunique())
# overall score (NF4 judge, rule H NLP)
for cond, vals in {"few_shot": {Q: 0.961, G: 0.923, L: 0.888}, "zero_shot": {Q: 0.945, G: 0.903, L: 0.906}}.items():
    c = composite_df(sheet[sheet.Condition == cond])
    for m, v in vals.items():
        claim(f"overall score {cond} {m}", "Results 3.5 (v19)", v, c[m], 3)
for cond, (g_lo, g_hi, l_lo, l_hi) in {"few_shot": (0.009, 0.067, 0.043, 0.100), "zero_shot": (0.016, 0.071, 0.009, 0.068)}.items():
    lo, hi = ci(cond, Q, G); claim(f"CI {cond} Qwen-Gemma3 lower", "Results 3.5 (v19)", g_lo, lo, 3); claim(f"CI {cond} Qwen-Gemma3 upper", "Results 3.5 (v19)", g_hi, hi, 3)
    lo, hi = ci(cond, Q, L); claim(f"CI {cond} Qwen-Llama4 lower", "Results 3.5 (v19)", l_lo, lo, 3); claim(f"CI {cond} Qwen-Llama4 upper", "Results 3.5 (v19)", l_hi, hi, 3)
# prompting and conditions
corr = sheet.groupby(["Model", "Condition"]).Correctness.mean().unstack()
claim("models where few-shot Correctness > zero-shot", "Results 3.5 (v19)", 4, int((corr.few_shot > corr.zero_shot).sum()))
claim("mean change zero->few Correctness", "Results 3.5 (v19)", -0.18, (corr.few_shot - corr.zero_shot).mean(), 2)
claim("models with closed-book >= both RAG conditions", "Results 3.5 / Limitations (v19)", 9, int(((corr.closed_book >= corr.zero_shot) & (corr.closed_book >= corr.few_shot)).sum()))
claim("Llama4 few-shot Correctness", "Results 3.5 (v19)", 8.70, corr.loc[L, "few_shot"], 2)
claim("Qwen few-shot Correctness", "Results 3.5 (v19)", 8.18, corr.loc[Q, "few_shot"], 2)
claim("Qwen few-shot BERTScore (highest)", "Results 3.5 (v19)", 0.859, sheet[(sheet.Model == Q) & (sheet.Condition == "few_shot")].BERT_Score.mean(), 3)
claim("Qwen few-shot METEOR (highest)", "Results 3.5 (v19)", 0.311, sheet[(sheet.Model == Q) & (sheet.Condition == "few_shot")].METEOR.mean(), 3)
# retrieval (measured hits): Table 3 of v19
h = hits.groupby(["config", "k"]).hit.sum()
t3 = {"500c_hybrid_alpha_0.6": (0.395, 0.776), "2000c_single_alpha_0.0": (0.449, 0.714), "2000c_single_alpha_1.0": (0.408, 0.707),
      "2000c_single_alpha_0.6": (0.435, 0.776), "2000c_single_alpha_0.2": (0.476, 0.769), "2000c_multiquery_rrf_alpha_0.2": (0.469, 0.803)}
for cfg, (r10, r100) in t3.items():
    claim(f"Table 3 {cfg} R@10", "Table 3 (v19, measured)", r10, h[(cfg, 10)] / 147, 3)
    claim(f"Table 3 {cfg} R@100", "Table 3 (v19, measured)", r100, h[(cfg, 100)] / 147, 3)
claim("500c BM25 R@10", "Results 3.2 (v19)", 0.347, h[("500c_bm25_only", 10)] / 147, 3)
claim("500c BM25 R@100", "Results 3.2 (v19)", 0.639, h[("500c_bm25_only", 100)] / 147, 3)
claim("cross-encoder R@10", "Results 3.2 (v19)", 0.483, h[("2000c_crossencoder_bge_alpha_0.2", 10)] / 147, 3)
claim("pool-20 alpha=0.2 R@10", "Methods / Limitations", 0.456, h[("2000c_pool20_alpha_0.2", 10)] / 147, 3)
claim("pool-20 alpha=0.5 R@10", "Methods / Limitations", 0.463, h[("2000c_pool20_alpha_0.5", 10)] / 147, 3)

df = pd.DataFrame(rows, columns=["claim", "manuscript location", "claimed", "computed", "status"])
pd.set_option("display.width", 220, "display.max_colwidth", 60, "display.max_rows", 200)
print(df.to_string(index=False))
n_bad = int((df.status == "MISMATCH").sum())
print(f"\n{len(df) - n_bad} MATCH, {n_bad} MISMATCH")
print("""
NOT CHECKABLE from shipped files (need corpus text, indices, a GPU or server logs): chunk counts of the 500-character index;
latency medians; the retrieval hit vectors themselves (need the indices); judge, NLP and Faithfulness values per answer
(need a GPU; the shipped sheets are the outputs).""")
sys.exit(1 if n_bad else 0)
