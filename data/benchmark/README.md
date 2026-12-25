# RadSEN-RAG Golden Benchmark Dataset

This directory contains the authoritative 147 scientific Question-Answering pairs evaluating factual grounding and evidence synthesis on the literature of radiation-induced immunosenescence (radiation biology, atomic bomb survivor immunology and immune aging).

- **Benchmark Version:** 1.0
- **Benchmark Creation Date:** January 2026
- **Release Snapshot Date:** November 2026

---

## 1. Files & Schemas

- **`golden_qa.json`**: Primary benchmark format containing JSON records for all 147 questions.
- **`golden_qa.csv`**: Tabular export with the same content under different column names: `question_id, question, golden_answer, gold_chunks, gold_pmids, provenance` (JSON: `question, answer, provenance, relevant_chunks, relevant_pmids`; the JSON has no id, the question number is the position, starting at 1).

### Benchmark Columns & Metadata Fields
| Field | Type | Description |
| :--- | :--- | :--- |
| `question` | string | Clinical or biological inquiry regarding radiation-induced molecular/cellular alterations (147 total). |
| `answer` | string | Gold-standard reference answer synthesizing literature consensus with cited evidence markers. |
| `provenance` | string / list | List of primary PubMed / PMC URLs and journal citations serving as the evidentiary source. |
| `relevant_chunks` | list of strings | Gold chunk identifiers from the authors' **500-character** chunker (50-character overlap). Only 152 of the 585 identifiers exist in the 2,000-character index used for retrieval; the rest are found as text inside longer chunks (`data/retrieval/measured_hits/gold_chunk_id_mapping.csv`). Chunk-ID-level recall is therefore not meaningful; the evaluation uses the paper-level `relevant_pmids`. |
| `relevant_pmids` | list of strings | Gold source paper identifiers (PMC IDs / PMIDs) containing ground-truth evidence (189 unique papers). |

*Note on Metadata:* The shipped benchmark files (`golden_qa.json`, `golden_qa.csv`) do not contain explicit category/topic labels, creation timestamps, or author/annotator name fields (these were managed upstream in project whitepapers).

---

## 2. Benchmark Corpus Coverage & Grounding Facts

1. **Question and Source Paper Counts:**
   - **Questions:** Exactly 147.
   - **Unique Gold Source Papers:** 189 unique papers (all PMC IDs).
   - **Questions per Gold Paper:** Minimum = 1, Median = 1, Maximum = 6 (`PMC6146930`), Mean = 1.302.
2. **Corpus Indexing Coverage:**
   - Exactly **189 / 189 (100.0%)** gold papers are present in the final 5,432 indexed corpus documents.
   - All 189 gold papers are PMC full-text documents in the index (`gold_papers_189_types.csv`; one of them also has a PubMed abstract record).
   - Exactly **0 questions** have unindexed gold papers.
3. **Change History & Edits:**
   - The 147 reference answers are identical to the original generation output file on the authors' server; no answer was edited after generation. One downstream answer set (Llama4 few-shot) was produced from an accent-folded copy of the benchmark (see `PROVENANCE.md`).

---

## 3. Reference Answer Generation & Verification Pipeline

- **Generation Script:** `generate_answers_abomb.py` on the authors' server (not shipped).
- **Model Engine:** `gpt-oss:120b` executed locally via Ollama (`http://localhost:11434/api/generate`) ; the call set only a random seed (Ollama default temperature and token limit; earlier text here and in `prompts/` that mentions 0.1/0.3 and 1024/512 could not be confirmed from the script).
- **Search Retrieval Grounding:** Google Programmable Search Engine (PSE) API providing **10 search results/snippets** per question query.
- **Multi-Hop Query Synthesis:** a randomly chosen fraction (about 30%) of the questions also used sub-queries; the script is not shipped, so the rule cannot be checked here.
- **Prompt Structure:** As documented in `prompts/reference_answer_drafting.txt`, the prompt instructed `gpt-oss:120b` to provide a rigorous, evidence-based scientific answer citing PMC identifiers and journal references directly from retrieved search snippets.
- **Generation Date:** Generated between December 25, 2025 and January 6, 2026.

## Few-shot exemplars and the benchmark
The two few-shot exemplar questions of the generation prompts (`prompts/rag_few_shot.txt`) are benchmark questions 1 and 3, and their exemplar answers are shortened copies of the reference answers of these questions. Results are therefore also reported without questions 1 and 3 (manuscript Limitations).
