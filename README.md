# RadSEN-RAG: An Evidence-Grounded Retrieval-Augmented Framework for Knowledge Synthesis in Radiation-Induced Immunosenescence

[![License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data_License-CC_BY_4.0-lightgrey.svg)](DATA_LICENSE.md)
[![Python: 3.10](https://img.shields.io/badge/Python-3.10-green.svg)](requirements.txt)
[![Web Portal: Live](https://img.shields.io/badge/Web_Portal-Live-brightgreen.svg)](https://radsen-rag.dhanjal-lab.iiitd.edu.in/)

Official public code and data repository for **RadSEN-RAG**, a retrieval-augmented generation (RAG) framework and a 147-question benchmark for the literature on radiation-induced immunosenescence (radiation biology, atomic bomb survivor immunology and immune aging).

**Interactive Chatbot & Benchmark Portal:** [https://radsen-rag.dhanjal-lab.iiitd.edu.in/](https://radsen-rag.dhanjal-lab.iiitd.edu.in/)

---

## What this repository contains

RadSEN-RAG is a retrieval-augmented generation (RAG) framework for the literature on radiation-induced immunosenescence, with a 147-question benchmark and a comparison of 15 open-weight language models under three conditions (closed-book, zero-shot RAG and few-shot RAG; 6,615 answers). The repository holds the code for every stage (corpus processing, indexing, retrieval evaluation, generation, evaluation, analysis, web portal), the benchmark, all generated answers with their scores, the prompts, and the scripts that recompute every number, table and figure of the paper from these files.

All results are computed by the scripts, not stored in this README: run `stage6_analysis/check_manuscript_numbers.py` (see `REPRODUCE.md`). **Scoring basis of the final manuscript (v19):** all 6,615 answers were re-scored under one rule (NF4 judge, one NLP text rule, Faithfulness/Relevance on the stored contexts); the final sheet is `data/evaluation/final/master_qa_pairs_final_6615.csv`, built by `stage6_analysis/05_build_final_tables.py`, and the manuscript v18 sheet is kept as `data/evaluation/master_qa_pairs_reported_metrics.csv`. `PROVENANCE.md` traces every v18 number and explains why it changed. **Earlier status note:** manuscript v18's Table 3 could not be reproduced and has been replaced by a measured table (`data/tables_figures/table_3_measured.csv`, Figure 3 regenerated from it); `PROVENANCE.md` explains where the v18 values came from. The reported NLP metrics of the original answer sets also cannot be reproduced exactly from the shipped answer text (see `PROVENANCE.md`); `--nlp_variant recomputed_all` gives the one-rule alternative. A fully uniform re-scoring of all 6,615 answers (judge re-run and raw-text NLP metrics) is in `data/evaluation/uniform/`: the reported judge scores of 20 of the 30 retrieval-augmented sets could not be reproduced from the shipped answers (`PROVENANCE.md`).

---

## 📁 Repository Structure

```
RadSEN-RAG/
├── README.md                           # Main repository documentation
├── LICENSE                             # MIT Code License
├── DATA_LICENSE.md                     # CC BY 4.0 Data License
├── PROVENANCE.md                       # where every file came from, known issues, Table 3 status
├── REPRODUCE.md                        # levels of reproduction and expected outputs
├── CITATION.cff                        # Citation metadata
├── requirements.txt                    # Python dependencies (minimum versions)
├── environment.yml                     # Conda environment definition
├── configs/
│   ├── paths.yaml                      # Fully relative repository paths
│   ├── retrieval.yaml                  # BM25, BGE, and hybrid convex retrieval parameters
│   └── models.yaml                     # Model definitions, decoding parameters, and settings
├── stage1_corpus/                      # Corpus ingestion, XML parsing, text cleaning, chunking
├── stage2_indexing/                    # BM25 and FAISS dense vector index construction
├── stage3_retrieval_eval/              # Recall@k evaluation, alpha grid search, query expansion
├── stage4_generation/                  # Parametric closed-book and RAG answer generation
├── stage5_evaluation/                  # Classical NLP metrics and LLM judge scoring
├── stage6_analysis/                    # Tables, publication figures, bootstrap CI, attribution
├── stage7_portal/                      # Interactive FastAPI backend and search interface (Live: https://radsen-rag.dhanjal-lab.iiitd.edu.in/)
├── prompts/                            # Verbatim runtime prompt templates
├── figures/                            # PNG (300 DPI; Figure 5 at 250 DPI) and vector SVG figures
├── data/                               # Shipped benchmark, corpus metadata, answers, and scores
│   ├── benchmark/                      # Golden QA dataset (147 questions)
│   ├── corpus/                         # 7,301 metadata records & 5,432 indexed documents
│   ├── retrieval/                      # Recall@k raw evaluations and alpha search data
│   ├── generation/                     # 45 published answer CSVs (15 models x 3 conditions)
│   ├── evaluation/                     # Master score sheets (7 reported publication metrics)
│   └── tables_figures/                 # Raw data behind Tables 2-4, S2-S3, and Figs 3-5
├── provenance_scripts/                 # Scripts of the authors' workspace (not runnable as shipped): how the answer sets and scores were produced
├── PROVENANCE.md, REPRODUCE.md, checksums.md5
└── legacy/                             # Historical generation scripts and execution README
```

---

## ⚡ Quick Start

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/<ORG>/RadSEN-RAG.git RadSEN-RAG   # URL to be filled in at release
cd RadSEN-RAG

# Create conda environment
conda env create -f environment.yml
conda activate radsen-rag

# Or install via pip
pip install -r requirements.txt
```

### 2. Recompute the paper's numbers, tables and figures (CPU, a few minutes)
The shipped data (benchmark, answers, scores, per-question retrieval hits) are enough to recompute every result without a GPU. See `REPRODUCE.md` for the details and for what needs a GPU or downloads.

```bash
python stage6_analysis/05_build_final_tables.py              # final score sheet, Tables 4, S3, S6, S7 from the shipped scores
python stage6_analysis/check_manuscript_numbers.py          # numbers of the final manuscript recomputed from shipped files (MATCH / MISMATCH; lists what cannot be checked)
python stage6_analysis/01_tables.py                         # prints the shipped table files (it does not recompute them)
python stage6_analysis/03_overall_score_bootstrap.py --condition few_shot    # overall score and bootstrap CIs
python stage6_analysis/03_overall_score_bootstrap.py --condition zero_shot
python stage6_analysis/03_overall_score_bootstrap.py --condition few_shot --nlp_variant recomputed_all   # NLP metrics recomputed from the shipped text for every answer (also: raw_replaced, excluded)
python stage6_analysis/04_attribution.py                    # citation rates (default arguments)
python stage6_analysis/02_figures.py --out figures          # Figures 1, 3, 4, 5 and S1 (Figure 2 is hand-drawn)
python stage3_retrieval_eval/01_recall_ci_from_hits.py      # Table 3, S4, S5 (recall@k, CIs, paired contrasts) from the MEASURED per-question hits; run before 02_figures.py (Figure 3)
```

---

## 🛠️ Stage-by-Stage Pipeline Guide

### Stage 1: Corpus Processing (`stage1_corpus/`)
- Ingests radiation biology records from PubMed Central and PubMed.
- Converts JATS XML into structured text while discarding reference noise and boilerplate.
- Splits documents into overlapping 2,000-character passages (200-character overlap):
  ```bash
  python stage1_corpus/06_chunk_text.py --config configs/retrieval.yaml
  ```

### Stage 2: Indexing (`stage2_indexing/`)
- Builds Okapi BM25 sparse index ($k_1=1.5, b=0.75$):
  ```bash
  python stage2_indexing/01_build_bm25.py
  ```
- Builds BGE dense vector FAISS index (`IndexFlatIP`):
  ```bash
  python stage2_indexing/02_build_bge_faiss.py
  ```

### Stage 3: Retrieval Evaluation (`stage3_retrieval_eval/`)
- Recall@k (paper-level hit rate: at least one retrieved chunk from a gold paper, averaged over the 147 questions; $k \in \{1, 5, 10, 20, 50, 100\}$) with bootstrap CIs, from the shipped per-question hits (Level 1, CPU):
  ```bash
  python stage3_retrieval_eval/01_recall_ci_from_hits.py
  ```
- The script that produced those hits from the real indices (Level 3, needs the unshipped indices and a GPU): `stage3_retrieval_eval/10_run_retrieval_all_configs_LEVEL3.py` (multi-query and cross-encoder runs: `provenance_scripts/run_multiquery_and_crossencoder_r29.py`).

### Stage 4: Answer Generation (`stage4_generation/`)
- Generates answers driven by `configs/models.yaml`. The RAG scripts do **not** retrieve: they need `--context_file` (JSON `{question_number: [passages in rank order]}`) built from the Stage-2 indices with the production retriever. The chunk IDs actually used for each shipped answer set are in `data/generation/contexts_used_final.csv`; the answers shipped in `data/generation/` are the authoritative result, and the `settings` column inside those CSVs is unreliable (use `data/generation/settings_audit_45_answer_files.csv` and Table S2):
  ```bash
  # Closed-book baseline (no retrieval)
  python stage4_generation/01_closed_book.py --model Qwen2.5-7B-Instruct

  # Zero-shot RAG (top-10 hybrid context)
  python stage4_generation/02_rag_zero_shot.py --model Qwen2.5-7B-Instruct --context_file my_contexts.json

  # Few-shot RAG (2 exemplars + top-10 hybrid context)
  python stage4_generation/03_rag_few_shot.py --model Qwen2.5-7B-Instruct --context_file my_contexts.json
  ```

### Stage 5: Evaluation (`stage5_evaluation/`)
- Computes classical NLP metrics (ROUGE-L, BLEU, METEOR, BERTScore):
  ```bash
  python stage5_evaluation/01_nlp_metrics.py --candidate_csv data/generation/few_shot/Qwen_Qwen2.5-7B-Instruct.csv
  ```
- Executes Qwen2.5-7B-Instruct LLM Judge (Correctness, Completeness, Hallucination):
  ```bash
  python stage5_evaluation/02_llm_judge.py --candidate_csv data/generation/few_shot/Qwen_Qwen2.5-7B-Instruct.csv
  ```
- Consolidates scores into publication master sheets:
  ```bash
  # the final score sheet is rebuilt from the shipped per-answer scores by stage6_analysis/05_build_final_tables.py; the v18 sheets are shipped pre-built in data/evaluation/
  ```

### Stage 6: Analysis & Visualization (`stage6_analysis/`)
- Recomputes the tables, the figures, the overall score with bootstrap CIs, the attribution analysis and a claim-by-claim check of the paper's numbers.

### Stage 7: Web Portal (`stage7_portal/`)
- Launches the interactive literature discovery portal:
  ```bash
  cd stage7_portal/backend/api
  export RADSENRAG_API_TOKEN=test-token     # required (the shipped frontend sends this token); see stage7_portal/README.md
  uvicorn main:app --host 0.0.0.0 --port 8000
  ```

---

## 💻 Hardware Requirements

- **GPU Inference (Generation & Judge):**
  - Minimum: 1x NVIDIA GPU with $\ge 16$ GB VRAM (for 7B models in 4-bit NF4).
  - Recommended: 1x NVIDIA L40S (48 GB) or A100 (80 GB) for native bfloat16/float16 execution across 7B–27B models.
- **CPU / System RAM:**
  - Minimum: 32 GB RAM.
  - Recommended: 64 GB RAM (for corpus-wide FAISS indexing and BM25 tokenization).
- **Storage:**
  - This repository: about 150 MB (the score sheets are 17-18 MB each).
  - The full-text corpus and the FAISS/BM25 indices are **not** distributed; rebuild them with Stages 1-2 (about 15 GB; Stage 1 downloads from PubMed Central, and about 28% of the indexed PMC articles are not in the open-access subset).

---

## Citation

Please cite the paper (see `CITATION.cff`). Authors: Prateek Paul, Rajkumar Singh Kalra and Jaspreet Kaur Dhanjal (IIIT-Delhi and the Radiation Effects Research Foundation).

## Licences

Code: MIT (`LICENSE`). Data and annotations: see `DATA_LICENSE.md`. The corpus text itself is not redistributed: `data/corpus/` lists identifiers and metadata, and `stage1_corpus/` downloads the records from PubMed and PubMed Central (not all of them are open access; see `DATA_LICENSE.md`).
