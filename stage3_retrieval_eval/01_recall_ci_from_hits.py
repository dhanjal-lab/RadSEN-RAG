#!/usr/bin/env python3
"""Stage 3 (Level 1, CPU, seconds): Table 3, Table S4, Table S5 and Figure-3 data from the
measured per-question hit vectors.

Input : data/retrieval/measured_hits/*_hits_per_question.csv
        columns: config, question_number, k, hit, n_gold_papers_in_topk
        Paper-level hit: at least one retrieved chunk comes from a gold paper (`relevant_pmids`).
        Produced from the real indices by provenance_scripts/ and 10_run_retrieval_all_configs_LEVEL3.py.
Output: data/tables_figures/
          table_3_measured.csv            recall@k (1,5,10,20,50,100) with 95% CI, 8 configurations
          table_s4_alpha_grid_measured.csv  alpha 0.0..1.0, both candidate pools
          table_s5_paired_contrasts.csv   paired differences with CI and discordant counts
          retrieval_recall_ci.csv         every configuration x k

Bootstrap: 1,000 resamples over the 147 questions, seed 2026, one shared resample index per draw
so paired contrasts are paired; percentile 95% CI.

Pipelines (see PROVENANCE.md):
  * 2000c_single_alpha_*, 500c_*     candidate pool max(2k, 40) per retriever, per-query min-max (HEADLINE)
  * 2000c_pool20_alpha_*             production pool of 20 per retriever (what generation and the portal use);
                                     recall saturates beyond k~40 because at most 40 chunks are candidates
  * 2000c_multiquery_rrf_alpha_0.2   3 LLM rewrites + original, hybrid alpha=0.2 per query, RRF (k=60), pool 50
  * 2000c_crossencoder_bge_alpha_0.2 BGE reranker on the top 50 of the alpha=0.2 retriever; R@50/R@100 are
                                     capped by that pool and are not reported
"""
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.environ.get("RADSENRAG_ROOT", ".")
HITS = os.path.join(ROOT, "data/retrieval/measured_hits")
OUT = os.path.join(ROOT, "data/tables_figures")
KS = [1, 5, 10, 20, 50, 100]
N_BOOT, SEED = 1000, 2026

TABLE3 = [  # (label, config)
    ("500-char chunks, BM25", "500c_bm25_only"),
    ("500-char chunks, hybrid (alpha 0.6)", "500c_hybrid_alpha_0.6"),
    ("2000-char chunks, BM25", "2000c_single_alpha_0.0"),
    ("2000-char chunks, dense", "2000c_single_alpha_1.0"),
    ("2000-char chunks, hybrid (alpha 0.6)", "2000c_single_alpha_0.6"),
    ("2000-char chunks, hybrid (alpha 0.2)", "2000c_single_alpha_0.2"),
    ("2000-char, multi-query hybrid (alpha 0.2, RRF)", "2000c_multiquery_rrf_alpha_0.2"),
    ("2000-char, hybrid (alpha 0.2) + cross-encoder rerank of top 50", "2000c_crossencoder_bge_alpha_0.2"),
]
CONTRASTS = [
    ("alpha 0.2 minus alpha 0.6 (2000c)", "2000c_single_alpha_0.2", "2000c_single_alpha_0.6"),
    ("alpha 0.2 minus BM25 (2000c)", "2000c_single_alpha_0.2", "2000c_single_alpha_0.0"),
    ("alpha 0.2 minus dense (2000c)", "2000c_single_alpha_0.2", "2000c_single_alpha_1.0"),
    ("alpha 0.6 minus BM25 (2000c)", "2000c_single_alpha_0.6", "2000c_single_alpha_0.0"),
    ("multi-query RRF minus alpha 0.2 (2000c)", "2000c_multiquery_rrf_alpha_0.2", "2000c_single_alpha_0.2"),
    ("cross-encoder minus alpha 0.2 (2000c)", "2000c_crossencoder_bge_alpha_0.2", "2000c_single_alpha_0.2"),
    ("500c minus 2000c, hybrid alpha 0.6", "500c_hybrid_alpha_0.6", "2000c_single_alpha_0.6"),
    ("500c minus 2000c, BM25", "500c_bm25_only", "2000c_single_alpha_0.0"),
    ("500c minus 2000c, hybrid alpha 0.2", "500c_hybrid_alpha_0.2", "2000c_single_alpha_0.2"),
    ("pool max(2k,40) minus pool 20 (alpha 0.2)", "2000c_single_alpha_0.2", "2000c_pool20_alpha_0.2"),
    ("pool-20 alpha 0.5 minus pool-20 alpha 0.2", "2000c_pool20_alpha_0.5", "2000c_pool20_alpha_0.2"),
]


def main():
    h = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HITS, "*_hits_per_question.csv")))])
    qs = np.sort(h.question_number.unique())
    assert len(qs) == 147, len(qs)
    mat = {}
    for (cfg, k), g in h.groupby(["config", "k"]):
        v = g.set_index("question_number").hit.reindex(qs)
        assert v.notna().all(), (cfg, k)
        mat[(cfg, k)] = v.values.astype(float)
    rng = np.random.RandomState(SEED)
    idx = rng.randint(0, len(qs), size=(N_BOOT, len(qs)))

    rec = []
    for (cfg, k), v in sorted(mat.items()):
        b = v[idx].mean(1)
        rec.append(dict(config=cfg, k=k, hits=int(v.sum()), recall=v.mean(),
                        ci_lo=np.percentile(b, 2.5), ci_hi=np.percentile(b, 97.5)))
    rec = pd.DataFrame(rec)

    pc = []
    for name, a, b_ in CONTRASTS:
        for k in KS:
            if (a, k) not in mat or (b_, k) not in mat:
                continue
            va, vb = mat[(a, k)], mat[(b_, k)]
            d = va[idx].mean(1) - vb[idx].mean(1)
            pc.append(dict(contrast=name, k=k, diff=round(va.mean() - vb.mean(), 4),
                           ci_lo=round(np.percentile(d, 2.5), 4), ci_hi=round(np.percentile(d, 97.5), 4),
                           a_hit_b_miss=int(((va == 1) & (vb == 0)).sum()), a_miss_b_hit=int(((va == 0) & (vb == 1)).sum())))
    pc = pd.DataFrame(pc)

    # Table 3 (wide, with CI strings)
    t3 = []
    for label, cfg in TABLE3:
        row = {"Retrieval strategy": label}
        for k in KS:
            r = rec[(rec.config == cfg) & (rec.k == k)]
            capped = cfg.endswith("crossencoder_bge_alpha_0.2") and k > 20
            row[f"R@{k}"] = "n/a (pool 50)" if capped else f"{r.recall.iloc[0]:.3f} ({r.ci_lo.iloc[0]:.3f}-{r.ci_hi.iloc[0]:.3f})"
        t3.append(row)
    t3 = pd.DataFrame(t3)

    # Table S4: alpha grid, both pools
    s4 = []
    for pool, pref in (("max(2k,40)", "2000c_single_alpha_"), ("20 per retriever", "2000c_pool20_alpha_")):
        for a in [round(0.1 * i, 1) for i in range(11)]:
            row = {"candidate pool": pool, "alpha (dense weight)": a}
            for k in KS:
                row[f"R@{k}"] = round(float(rec[(rec.config == f"{pref}{a}") & (rec.k == k)].recall.iloc[0]), 3)
            s4.append(row)
    s4 = pd.DataFrame(s4)

    os.makedirs(OUT, exist_ok=True)
    rec.round(6).to_csv(os.path.join(OUT, "retrieval_recall_ci.csv"), index=False)
    t3.to_csv(os.path.join(OUT, "table_3_measured.csv"), index=False)
    s4.to_csv(os.path.join(OUT, "table_s4_alpha_grid_measured.csv"), index=False)
    pc.to_csv(os.path.join(OUT, "table_s5_paired_contrasts.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print("Table 3 (measured, paper-level recall@k with 95% bootstrap CI)")
    print(t3.to_string(index=False))
    print("\nPaired contrasts at k = 10, 20, 100")
    print(pc[pc.k.isin([10, 20, 100])].to_string(index=False))
    print(f"\nWrote four CSV files to {OUT}")


if __name__ == "__main__":
    main()
