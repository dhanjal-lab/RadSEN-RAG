# Stage 7: Interactive Chatbot & Benchmark Portal

This stage contains the interactive chatbot and benchmark exploration web portal for **RadSEN-RAG**.

- **Official Live Web Portal:** [https://radsen-rag.dhanjal-lab.iiitd.edu.in/](https://radsen-rag.dhanjal-lab.iiitd.edu.in/)
- **Repository Path:** `stage7_portal/`

---

## 🏗 Architecture Overview

The portal follows a modern decoupled architecture:
1. **Frontend (`frontend/`):** A responsive, data-driven web interface featuring:
   - **Assistant / Chatbot (`explorer.html`):** RAG-powered interactive clinical question-answering with retrieved context chunks, similarity scores, and attribution citations.
   - **Benchmark Visualizer (`benchmarks.html`):** Dynamic comparison of all 15 models across 7 publication metrics in closed-book, zero-shot, and few-shot RAG.
   - **Corpus Explorer (`papers.html`, `datasets.html`):** Full-text search and metadata filtering across the 7,301 radiation biology articles and 5,432 indexed documents.
   - **Retrieval Analysis (`retrieval.html`):** Interactive Recall@k curves and $\alpha$-grid search visualization.
   - **Project Architecture (`workflow.html`):** Visual pipeline diagrams and methodology details.
   - **Institutional Team (`contributors.html`):** Collaboration details between IIIT-Delhi and RERF.

2. **Backend (`backend/`):** A high-performance asynchronous API built with FastAPI:
   - Vector search powered by FAISS (`BAAI/bge-base-en-v1.5`).
   - Sparse lexical retrieval powered by BM25 ($k_1=1.5, b=0.75$).
   - Convex combination fusion ($\alpha=0.2$) with per-query min-max score normalisation over the union candidate pool ($k_{\text{cand}} \le 40$).
   - Reads the score sheets and plots from `backend/api/assets/` (not `data/evaluation/`).

---

## 🚀 Local Deployment

### 1. Environment Variable Configuration
The backend API requires an authentication token set via the `RADSENRAG_API_TOKEN` environment variable. The server does not provide a default fallback token; requests made without or with an unconfigured token will be rejected (HTTP 500 if the server environment lacks the variable, HTTP 401 if a request provides an invalid or missing token).

```bash
# Set your secure API token in your shell or deployment environment (.env)
export RADSENRAG_API_TOKEN="your-secure-token-here"
```
The shipped frontend always sends `Bearer test-token`; for local development with the shipped frontend set `RADSENRAG_API_TOKEN=test-token`.

### 2. Start the Backend API
```bash
cd stage7_portal/backend/api
pip install -r ../requirements.txt
export RADSENRAG_API_TOKEN="your-secure-token-here"
python3 main.py
```
The API serves at `http://127.0.0.1:8000`. Authenticated requests must pass the token via:
- HTTP Header: `Authorization: Bearer your-secure-token-here`
- Or Query Parameter: `?token=your-secure-token-here`

### 3. Launch the Frontend
```bash
cd stage7_portal/frontend
python3 serve_frontend.py --port 8080
```
Open `http://localhost:8080` or visit the production portal at [https://radsen-rag.dhanjal-lab.iiitd.edu.in/](https://radsen-rag.dhanjal-lab.iiitd.edu.in/).


## Status and known limitations (read before deploying)

- **This is a research prototype, not a hardened service.** The shipped frontend files send the fixed header `Authorization: Bearer test-token`, so a backend started with any other `RADSENRAG_API_TOKEN` answers 401 to every call, and one started with `test-token` is effectively unauthenticated. Replace the token handling before exposing it.
- **Hosts and CORS** in `main.py` allow only localhost; the frontend's `API_BASE` is `http://<hostname>:8000`. The live deployment at https://radsen-rag.dhanjal-lab.iiitd.edu.in/ uses its own configuration that is not part of this repository.
- **Files not shipped (the backend will not start without them):** the chunk table `all_chunks.parquet` (`CHUNKS_FILE`), the BM25 pickle (`BM25_INDEX`), the FAISS index (`FAISS_INDEX`) and the model checkpoint (`CHECKPOINT_DIR`, `GENERATION_MODEL`). Build the first three with Stages 1-2. `assets/sheets/` must also contain `master_qa_pairs_reported_metrics.csv`, `master_scores_summary.csv`, `updated_paper_list_with_pmids.csv` and `final_combined_strategy.csv`; `assets/plots/` holds the figures served to the benchmark page. Of these, only the five benchmark plots are in this repository (`stage6_analysis/06_portal_plots.py`); the others are not. The pages call the backend on port 8000 of the host that serves them, with the placeholder token `test-token`; change both for a deployment, and do not rely on a token written in page code to protect data.
- **The portal is not the evaluated pipeline.** It hard-codes α = 0.2 and `max_new_tokens = 1000`, uses a long structured system prompt ("Executive Summary / Detailed Analysis / Conclusion") that is not one of the evaluated prompts in `prompts/` (the evaluated runs used up to 512 new tokens), and serves Qwen2.5-7B-Instruct.
- `serve_frontend.py` ignores `--port` and binds 8080; the backend binds 0.0.0.0 and accepts `?token=` in the query string (it ends up in logs).
- `assets/census/` and `assets/paper_keyword_census/` (about 10 MB) hold keyword-census files used by the corpus pages; they are not described in the paper.
